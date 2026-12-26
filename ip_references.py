"""Offline radiating reference optics and the response definitions used by 101."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
import inspect
import json
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np
import xtrack as xt

import response_cache as cache
from commissioning_settings import (IPSettings, commissioning_ip_settings, commissioning_joint_fit,
                                    make_commissioning_settings)
from corr_chromatic_optics import ChromaticOpticsCorrection, ChromaticOpticsSettings
from corr_waist import build_waist_corr_optimizer, measure_waist_response, waist_probe_sources
from corr_orbit import OrbitMeasurement, orbit_feedback_sources, build_orbit_corr_optimizer
from corr_tune import TuneMeasurement, build_tune_corr_optimizer
from orbit_tune_feedback import FeedbackSettings, OrbitTuneFeedback, IPFeedbackSettings, IPOrbitTuneFeedback
from correction import Correction, MultiMomentumCorrection
from correction_optimizer import CorrectionOptimizer
from correction_progress import IP_STAGES, ip_event, optics_event
from measurement import ChromaticOpticsReading, IPOpticsMeasurement, MultiMomentumMeasurement
from machine_preparation import apply_fixed_taper, enable_mean_radiation, prepare_nominal_machine
from optics import (COMMISSIONING_START, OpticsScan, RADIATION_METHOD, STEPS_R_MATRIX, correction_kwargs,
                    ip_twiss, load_twiss, reference_twiss, save_twiss)
from progress_log import save_json
from response_cache import GLOBAL_RESPONSES, lattice_digest

IPS = ['ipa', 'ipd', 'ipg', 'ipj']


@dataclass(eq=False)
class IPReference:
    """Nominal optics and observation locations shared by all lines at the IP stages."""
    twiss: xt.TwissTable
    reference_dir: Path
    off_momentum: dict | None = None

    def __post_init__(self):
        self.reference_dir = Path(self.reference_dir)
        names = list(self.twiss.name)
        self.ip_indices = np.array([names.index(ip) for ip in IPS])
        self.bpm_indices = np.array([i for i, name in enumerate(names) if name.startswith('bpm')])
        if not len(self.bpm_indices):
            raise ValueError('No BPMs found')
        self.bpm_norm = np.sqrt(len(self.bpm_indices))
        self.twiss_kwargs = dict(correction_kwargs(self.twiss.delta[0]), chrom=False)


def nominal_ip_line(reference_dir, settings):
    directory = Path(reference_dir)
    inputs = reference_inputs(directory, settings)
    line = prepare_nominal_machine(directory/'optics/fccee_z_lcc_nominal.json', start=COMMISSIONING_START)
    line.set(OpticsScan(directory/'optics').strengths(1.))
    apply_fixed_taper(line, directory/GLOBAL_RESPONSES, inputs['reference_sha256'])
    return line, IPReference(reference_twiss(line), directory)


def nominal_feedback(line, reference, responses=None):
    if responses is None:
        responses = orbit_response_data(reference.reference_dir)
    return IPOrbitTuneFeedback(line, reference, ip_twiss(line, reference), responses)


def orbit_response_data(reference_dir):
    """Bind both inner corrections to the nominal beta-star cache from 100b."""
    responses = cache.CachedResponses(Path(reference_dir) / GLOBAL_RESPONSES / 'optics_000')
    return {key: responses[key] for key in ('orbit_x', 'orbit_y', 'tunes')}


# These declarations also affect every nominal IP response probe.
FEEDBACK_SOURCES = (FeedbackSettings, OrbitTuneFeedback, IPFeedbackSettings, IPOrbitTuneFeedback,
                    Correction.apply_step, Correction.correction_direction, Correction._fit_options,
                    Correction._direction, CorrectionOptimizer.correction_direction,
                    *orbit_feedback_sources(),
                    orbit_response_data, build_orbit_corr_optimizer, build_tune_corr_optimizer)

RETAINED_STATE_SOURCES = (Correction._capture_settings, Correction.retain, Correction.restore,
                          Correction.retained_knobs.fget, Correction.knob_names.fget,
                          Correction.feedback.fget, Correction.capture_settings,
                          Correction.retain_entrance)


def probe_fingerprint(*sources):
    """Hash the physical readout and nominal probes. Live fits and reports are independent."""
    from corr_coupling import CouplingMeasurement
    from corr_optics import PhaseMeasurement
    from measurement import Acquisition, BetaMeasurement, DispersionMeasurement, Measurement
    common = (IPReference, ip_twiss, correction_kwargs, reference_twiss, nominal_ip_line, parallel_response,
              nominal_feedback, *FEEDBACK_SOURCES, *RETAINED_STATE_SOURCES,
              Acquisition, Measurement, IPOpticsMeasurement, BetaMeasurement, CouplingMeasurement,
              DispersionMeasurement, OrbitMeasurement, PhaseMeasurement, TuneMeasurement)
    return cache.fingerprint([inspect.getsource(f) for f in (*common, *sources)])


def chromatic_probe_fingerprint(*sources):
    from measurement import MultiMomentumAcquisition
    correction = MultiMomentumCorrection
    return probe_fingerprint(MultiMomentumAcquisition, ChromaticOpticsReading, MultiMomentumMeasurement,
                             correction.off, correction.scan, correction.set, correction.acquire,
                             correction.measure, correction.evaluate, correction.retain, *sources)


def reference_inputs(directory, settings):
    """Identify the clean lattice, tracking convention and local momentum grid."""
    digest = lattice_digest(directory/'optics/fccee_z_lcc_nominal.json')
    if digest != json.loads((directory/'reference.json').read_text())['reference_sha256']:
        raise ValueError('Reference lattice changed. Rebuild reference optics and responses.')
    taper = directory/GLOBAL_RESPONSES/'taper.json'
    if not taper.is_file():
        raise FileNotFoundError(f'Missing {taper}. Run 100b_prepare_responses.py first.')
    return dict(reference_sha256=digest, start=COMMISSIONING_START, xtrack_version=xt.__version__,
                taper=lattice_digest(taper), radiation_method=RADIATION_METHOD,
                offsets=list(settings.momentum_offsets), steps_R_matrix=STEPS_R_MATRIX)


def waist_implementation():
    return probe_fingerprint(*waist_probe_sources(), _waist_columns, prepare_waist_matrix)


def skew_implementation():
    from corr_chromatic_dy_and_coupling import skew_probe_sources
    return chromatic_probe_fingerprint(*skew_probe_sources(), measure_response, nominal_chromatic_evaluation,
                                       measure_chromatic_columns, _chromatic_columns)


def chromatic_optics_implementation():
    """Check probe definitions before starting a seed and the actual layout at binding."""
    from corr_chromatic_optics import (ChromaticOpticsMeasurement, build_chromatic_optics_targets,
                                       build_chromatic_optics_vary, build_chromatic_optics_constraints)
    return chromatic_probe_fingerprint(
        ChromaticOpticsCorrection.__init__, ChromaticOpticsMeasurement, probe_chromatic_optics_column,
        _optics_columns,
        build_chromatic_optics_targets, build_chromatic_optics_vary, build_chromatic_optics_constraints)


def ip_directory(directory, settings):
    inputs = reference_inputs(directory, settings)
    inputs.update(ips=IPS, vertical_reference_emittance=settings.vertical_reference_emittance,
                  waist=waist_implementation(), implementation=skew_implementation())
    return directory/'ip_responses'/cache.fingerprint(inputs), inputs


def waist_spec(response):
    """Compare physical row and knob definitions independently of target values."""
    layout = response['layout']
    return dict(stage='waist', knobs=layout['columns'], scales=layout['knob_weights'],
                layout_sha256=cache.fingerprint(layout), **response['metadata'])


def parallel_response(worker, *args, shape, workers, report, progress_files=None):
    """Probe interleaved columns on independent nominal lines, in Vary order."""
    total = shape[1]
    count = min(workers, total)
    if count < 1:
        raise ValueError('Expected at least one worker and response column')
    matrix = np.empty(shape)
    slices = [slice(i, total, count) for i in range(count)]
    with ProcessPoolExecutor(count, mp_context=get_context('spawn')) as pool:
        # Limit BLAS before the child imports NumPy. Restore the parent's environment.
        threads = ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS')
        previous = {key: os.environ.get(key) for key in threads}
        try:
            os.environ.update(dict.fromkeys(threads, '1'))
            jobs = {pool.submit(worker, columns, *args): columns for columns in slices}
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

        pending = set(jobs)
        completed = reported = 0
        while pending:
            done, pending = wait(pending, timeout=3 if progress_files else None,
                                 return_when=FIRST_COMPLETED)
            for job in done:
                columns = jobs[job]
                block = job.result()
                if block.shape != matrix[:, columns].shape or not np.isfinite(block).all():
                    raise ValueError(f'Invalid nominal response columns {columns}')
                matrix[:, columns] = block
                completed += block.shape[1]
            # Long optics probes publish checkpoints before an entire block is ready.
            progress = completed
            if progress_files and pending:
                progress = sum(json.loads(path.read_text())['completed']
                               for path in progress_files if path.exists())
            if progress > reported:
                report(progress)
                reported = progress
    return matrix


def _waist_columns(columns, reference_dir, settings, rows, probes):
    line, reference = nominal_ip_line(reference_dir, settings)
    feedback = nominal_feedback(line, reference)
    opt = build_waist_corr_optimizer(line, reference, feedback, feedback.base,
                                     settings=settings, columns=columns, ideal=True)
    if tuple(t.tag for t in opt.targets) != rows or [(v.name, v.step) for v in opt.vary] != probes[columns]:
        raise ValueError('Waist worker targets or probes differ')
    return measure_waist_response(opt)


def prepare_waist_matrix(optimizer, settings, report):
    if min(settings.response_workers, len(optimizer.vary)) == 1:
        return measure_waist_response(optimizer)
    rows = tuple(t.tag for t in optimizer.targets)
    probes = [(v.name, v.step) for v in optimizer.vary]
    return parallel_response(_waist_columns, optimizer.correction.reference.reference_dir,
                             settings, rows, probes, shape=(len(rows), len(probes)),
                             workers=settings.response_workers, report=report)


def prepare_waist_response(optimizer, *, settings, allow_build, event):
    """Prepare the actual Xdeps response, including the factors used during correction."""
    reference = optimizer.correction.reference
    directory, inputs = ip_directory(reference.reference_dir, settings)
    steps = [v.step for v in optimizer.vary]
    metadata = dict(steps=steps, reference_sha256=inputs['reference_sha256'],
                    taper=optimizer.line.metadata['commissioning']['fixed_taper_sha256'],
                    radiation_method=reference.twiss_kwargs['radiation_method'], delta0=reference.twiss_kwargs['delta0'],
                    reference_tunes=[reference.twiss.qx, reference.twiss.qy, reference.twiss.qs])
    if (directory/'responses.json').is_file():
        response = cache.CachedResponses(directory)['waist']
        if response['metadata'] != metadata:
            raise ValueError('Waist probe settings differ. Run 100c_prepare_ip_responses.py.')
        optimizer.set_response(response)
        event('waist', 'cached', 'Loaded nominal IP waist response', response_source='nominal cache')
    else:
        if not allow_build:
            raise FileNotFoundError('Missing waist response. Run 100c_prepare_ip_responses.py first.')
        def report(completed):
            event('waist', 'calibrating', 'Preparing nominal IP waist response',
                  completed=completed, total=len(steps))
        report(0)
        optimizer.set_response(prepare_waist_matrix(optimizer, settings, report))
        optimizer.response.metadata.update(metadata)
        directory.mkdir(parents=True, exist_ok=True)
        cache.save_optimizer_responses(directory, {'waist': optimizer})
        response = optimizer.response.to_dict(include_svd=True)
        event('waist', 'cached', 'Prepared nominal IP waist response', completed=len(steps), total=len(steps))
    return response, waist_spec(response)


def nominal_chromatic_evaluation(line, reference, feedback, settings):
    from corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingCorrection
    return ChromaticDyAndCouplingCorrection(line, reference, feedback, settings,
                                           commissioning_joint_fit(make_commissioning_settings()), nominal=True)


def measure_response(set_values, evaluate, values, scales, step=.25, report=None):
    """Centered response to dimensionless knob changes; always restore magnets."""
    columns = []
    try:
        for j in range(len(values)):
            offset = np.zeros(len(values))
            offset[j] = step * scales[j]
            set_values(values + offset)
            plus = evaluate()
            set_values(values - offset)
            minus = evaluate()
            columns.append((plus - minus) / (2 * step))
            if report is not None:
                report(j+1)
    finally:
        set_values(values)
    matrix = np.array(columns).T
    if not np.all(np.isfinite(matrix)):
        raise ValueError('Nonfinite response')
    return matrix


def measure_chromatic_columns(ev, columns, report=None):
    """Probe physical Vary steps, returning normalized rows per unit scaled trim."""
    values = np.array(ev.line.get(ev.knobs), float)
    selected = ev.measurement.vary[columns]
    steps = np.array([v.step for v in selected])
    if not np.all(np.isfinite(steps) & (steps > 0)):
        raise ValueError('Expected positive finite skew probe steps')

    def set_values(probe):
        trial = values.copy()
        trial[columns] = probe
        ev.set(trial)

    matrix = measure_response(set_values, ev.evaluate, values[columns], steps, step=1., report=report)
    return matrix * (np.array([v.weight for v in selected]) / steps)


def _chromatic_columns(columns, reference_dir, settings, spec):
    line, reference = nominal_ip_line(reference_dir, settings)
    feedback = nominal_feedback(line, reference)
    ev = nominal_chromatic_evaluation(line, reference, feedback, settings)
    if ev.spec != spec:
        raise ValueError('Chromatic Dy and coupling worker definitions differ')
    return measure_chromatic_columns(ev, columns)


def prepare_chromatic_dy_and_coupling_response(line, reference, feedback, settings, *, allow_build, event):
    ev = nominal_chromatic_evaluation(line, reference, feedback, settings)
    stage = 'chromatic_dy_and_coupling'
    directory = reference.reference_dir/'ip_responses'/cache.fingerprint(ev.spec)
    path = directory/f'{stage}.npz'
    if path.exists():
        response = cache.load_ip_response(path, ev.spec)
    else:
        if not allow_build:
            raise FileNotFoundError(f'Missing {path}. Run 100c_prepare_ip_responses.py first.')
        total = len(ev.knobs)

        def progress(completed):
            event(stage, 'calibrating', 'Preparing nominal IP response', completed=completed, total=total)

        progress(0)
        if min(settings.response_workers, total) == 1:
            matrix = measure_chromatic_columns(ev, slice(None), progress)
        else:
            matrix = parallel_response(_chromatic_columns, reference.reference_dir, settings, ev.spec,
                                       shape=(len(ev.measurement.readings), total),
                                       workers=settings.response_workers, report=progress)
        response = cache.save_ip_response(path, ev.spec, matrix)
        save_json(path.with_suffix('.json'), ev.spec)
    event(stage, 'cached', 'Loaded nominal IP response', response_source='nominal cache')
    reference.off_momentum = {d: ev.entrance.acquisition[d].twiss for d in ev.base_off}
    return response, ev.spec


def save_ip_references(clean, responses, definitions, *, settings):
    """Publish synchronous and off-energy optics and both projected responses."""
    directory, inputs = ip_directory(clean.reference_dir, settings)
    directory.mkdir(parents=True, exist_ok=True)
    save_twiss(directory/'synchronous.npz', clean.twiss, metadata=inputs)
    for index, delta in enumerate(settings.momentum_offsets):
        save_twiss(directory/f'offset_{index}.npz', clean.off_momentum[delta],
                   metadata=dict(inputs, delta=delta))

    # The waist response was saved by prepare_waist_response.
    stage = 'chromatic_dy_and_coupling'
    spec = definitions[stage]
    cache.save_ip_response(directory/f'{stage}.npz', spec, responses[stage]['matrix'])
    save_json(directory/'references.json', dict(inputs=inputs, kw=clean.twiss_kwargs, definitions=definitions))


def load_ip_references(reference_dir, settings):
    """Load the prepared IP data without constructing a lattice or running Twiss."""
    root = Path(reference_dir)
    directory, inputs = ip_directory(root, settings)
    path = directory/'references.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run 100c_prepare_ip_responses.py first.')
    saved = json.loads(path.read_text())
    definitions = saved['definitions']
    if saved['inputs'] != inputs or set(definitions) != set(IP_STAGES):
        raise ValueError('Incompatible IP references. Run 100c_prepare_ip_responses.py.')
    ref = load_twiss(directory/'synchronous.npz', metadata=inputs)
    if saved['kw'] != dict(correction_kwargs(ref.delta[0]), chrom=False):
        raise ValueError('Incompatible 5D correction settings. Run 100c_prepare_ip_responses.py.')
    off = {d: load_twiss(directory/f'offset_{i}.npz', metadata=dict(inputs, delta=d))
           for i, d in enumerate(settings.momentum_offsets)}
    if any(not np.array_equal(table.name, ref.name) for table in off.values()):
        raise ValueError('Prepared off-momentum element order differs from synchronous optics')
    clean = IPReference(ref, root, off)
    responses = {}
    for stage, spec in definitions.items():
        if (spec['stage'] != stage or spec['reference_sha256'] != inputs['reference_sha256']
                or spec['taper'] != inputs['taper'] or spec['delta0'] != float(ref.delta[0])
                or spec['radiation_method'] != inputs['radiation_method']
                or spec['reference_tunes'] != [ref.qx, ref.qy, ref.qs]
                or spec.get('offsets', inputs['offsets']) != inputs['offsets']):
            raise ValueError(f'Inconsistent {stage} reference. Run 100c_prepare_ip_responses.py.')
        if stage == 'waist':
            responses[stage] = cache.CachedResponses(directory)[stage]
            if spec != waist_spec(responses[stage]):
                raise ValueError('Inconsistent waist response. Run 100c_prepare_ip_responses.py.')
        else:
            if spec['implementation_sha256'] != inputs['implementation']:
                raise ValueError('Inconsistent skew response. Run 100c_prepare_ip_responses.py.')
            responses[stage] = cache.load_ip_response(directory/f'{stage}.npz', spec)
    return clean, responses, definitions


def chromatic_optics_directory(directory, settings, ip_settings):
    inputs = reference_inputs(directory, ip_settings)
    inputs['offsets'] = list(settings.momentum_offsets)
    inputs['implementation_sha256'] = chromatic_optics_implementation()
    return directory/'normal_off_momentum_responses'/cache.fingerprint(inputs), inputs


def save_chromatic_optics_references(clean, spec, *, settings, ip_settings):
    directory, inputs = chromatic_optics_directory(clean.reference_dir, settings, ip_settings)
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory/'references.json', dict(inputs=inputs, spec=spec))


def load_chromatic_optics_references(reference_dir, settings, ip_settings, clean):
    """Share the synchronous and 5D tables used for IP correction."""
    settings.validate()
    root = Path(reference_dir)
    directory, inputs = chromatic_optics_directory(root, settings, ip_settings)
    index = directory/'references.json'
    if not index.is_file():
        raise FileNotFoundError(f'Missing {index}. Run 100d_prepare_off_momentum_responses.py first.')
    saved = json.loads(index.read_text())
    spec = saved['spec']
    if saved['inputs'] != inputs or any(spec[key] != inputs[key] for key in
            ('reference_sha256', 'xtrack_version', 'implementation_sha256', 'offsets', 'start',
             'radiation_method', 'taper')):
        raise ValueError('Chromatic optics response inputs differ. Run 100d_prepare_off_momentum_responses.py.')
    if tuple(clean.off_momentum) != tuple(settings.momentum_offsets):
        raise ValueError('Prepared IP and chromatic optics momentum grids differ')
    if clean.twiss_kwargs['delta0'] != spec['delta0']:
        raise ValueError('Normal and IP reference momenta differ')
    path = root/'normal_off_momentum_responses'/cache.fingerprint(spec)/'response.npz'
    return clean, spec, cache.load_ip_response(path, spec), path


def prepare_ip_responses(reference_dir, *, settings=None, allow_build=True, progress_callback=None):
    """Prepare the waist and simultaneous chromatic Dy and coupling responses."""
    event = progress_callback or ip_event
    settings = settings or IPSettings()
    if not settings.momentum_offsets:
        raise ValueError('Chromatic Dy and coupling requires off-momentum response rows')
    line, reference = nominal_ip_line(reference_dir, settings)
    responses, definitions = {}, {}
    orbit_data = orbit_response_data(reference_dir)

    feedback = nominal_feedback(line, reference, orbit_data)
    optimizer = build_waist_corr_optimizer(line, reference, feedback, feedback.base, settings=settings, ideal=True)
    responses['waist'], definitions['waist'] = prepare_waist_response(
        optimizer, settings=settings, allow_build=allow_build, event=event)

    feedback = nominal_feedback(line, reference, orbit_data)
    stage = 'chromatic_dy_and_coupling'
    responses[stage], definitions[stage] = prepare_chromatic_dy_and_coupling_response(
        line, reference, feedback, settings, allow_build=allow_build, event=event)
    return reference, responses, definitions


def skew_response_spec(ev):
    """Fingerprint the declared physical rows, trim scales and actual probe steps."""
    ref, settings, measurement = ev.reference, ev.settings, ev.measurement
    reference = json.loads((ref.reference_dir/'reference.json').read_text())
    scales = [float(v.weight) for v in measurement.vary]
    steps = [float(v.step) for v in measurement.vary]
    if not all(np.isfinite(s) and s > 0 for s in scales + steps):
        raise ValueError('Expected positive finite skew weights and probe steps')
    layout = dict(rows=[row.tag for row in measurement.readings], scales=measurement.scales.tolist(),
                  objectives=len(measurement.objectives), steps=steps)
    coupling = ev.line.metadata['correction_knobs']['coupling']
    magnets = dict(zip(coupling['knobs'], coupling['magnet_groups'], strict=True))
    kw, tw = ref.twiss_kwargs, ref.twiss
    return dict(version=3, inner_feedback='restore baseline BPM orbit and tunes',
        stage='chromatic_dy_and_coupling', reference_sha256=reference['reference_sha256'],
        implementation_sha256=skew_implementation(),
        xtrack_version=xt.__version__, radiation='mean', method='5d',
        radiation_method=kw['radiation_method'], delta0=kw['delta0'],
        taper=ev.line.metadata['commissioning']['fixed_taper_sha256'],
        reference_tunes=[float(tw.qx), float(tw.qy), float(tw.qs)],
        ips=IPS, bpm_names=list(tw.name[ref.bpm_indices]), steps_R_matrix=kw['steps_R_matrix'],
        delta='local synchronous momentum plus fixed offsets',
        offsets=list(settings.momentum_offsets), vertical_reference_emittance=settings.vertical_reference_emittance,
        knobs=ev.knobs, scales=scales, projection_sha256=cache.fingerprint(layout),
        n_objectives=len(measurement.objectives), probe_steps=steps, blocks=measurement.layout,
        magnets=[magnets[k][0] if k in magnets else None for k in ev.knobs])


def prepare_chromatic_optics_responses(reference_dir, *, settings=None, ip_settings=None, allow_build=True):
    """Prepare once, or strictly load the compatible nominal response."""
    settings = settings or ChromaticOpticsSettings()
    settings.validate()
    ip_settings = ip_settings or commissioning_ip_settings()
    reference_dir = Path(reference_dir)
    line, clean = nominal_ip_line(reference_dir, ip_settings)
    evaluation = ChromaticOpticsCorrection(line, clean, nominal_feedback(line, clean),
                                          settings, ip_settings, nominal=True)
    spec = evaluation.spec
    directory = reference_dir/'normal_off_momentum_responses'/cache.fingerprint(spec)
    path = directory/'response.npz'
    if path.exists():
        response = cache.load_ip_response(path, spec)
        optics_event('cached', 'Loaded nominal normal-quadrupole response', cache=str(path), columns=len(evaluation.knobs))
        return clean, spec, response, path
    if not allow_build:
        raise FileNotFoundError(f'Missing compatible chromatic optics cache: {path}. Run 100d_prepare_off_momentum_responses.py first; correction never builds responses.')

    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        matrix = _prepare_optics_matrix(evaluation, directory)
        response = cache.save_ip_response(path, spec, matrix)
    optics_event('cached', 'Normal-quadrupole response ready', cache=str(path), columns=len(evaluation.knobs))
    return clean, spec, response, path


def _prepare_optics_matrix(evaluation, directory):
    """Keep the parent's exact local momentum and a checkpoint for each worker."""
    settings, ip_settings = evaluation.settings, evaluation.ip_settings
    reference = evaluation.reference
    evaluation.line.to_json(directory/'nominal.json.gz')
    save_json(directory/'spec.json', evaluation.spec)
    save_json(directory/'job.json', dict(reference_dir=str(reference.reference_dir.resolve()),
        twiss_kwargs=reference.twiss_kwargs, settings=asdict(settings), ip_settings=asdict(ip_settings)))
    total = len(evaluation.knobs)
    progress_files = []
    for i in range(min(settings.response_workers, total)):
        path = directory/f'worker_{i}.json'
        path.unlink(missing_ok=True)
        path.with_suffix('.npz').unlink(missing_ok=True)
        progress_files.append(path)

    def report(done):
        optics_event('preparing_response', f'Chromatic optics response: {done}/{total}',
                     completed=done, total=total)

    report(0)
    return parallel_response(_optics_columns, directory, settings, ip_settings,
                             shape=(len(evaluation.measurement.readings), total),
                             workers=settings.response_workers, report=report,
                             progress_files=progress_files)


def _optics_columns(columns, directory, settings, ip_settings):
    worker = directory/f'worker_{columns.start}'
    with worker.with_suffix('.log').open('w') as stream, redirect_stdout(stream), redirect_stderr(stream):
        job = json.loads((directory/'job.json').read_text())
        spec = json.loads((directory/'spec.json').read_text())
        line = xt.load(directory/'nominal.json.gz', with_progress=False)
        enable_mean_radiation(line)
        reference = IPReference(reference_twiss(line), Path(job['reference_dir']))
        reference.twiss_kwargs = job['twiss_kwargs']
        evaluation = ChromaticOpticsCorrection(line, reference, nominal_feedback(line, reference),
                                               settings, ip_settings, spec, nominal=True)
        values = np.array(line.get(evaluation.knobs), float)
        indices = range(len(values))[columns]
        matrix = np.empty((len(evaluation.measurement.readings), len(indices)))
        for i, j in enumerate(indices, 1):
            matrix[:, i-1] = probe_chromatic_optics_column(evaluation, values, j)
            np.savez_compressed(worker.with_suffix('.npz'), indices=indices[:i], matrix=matrix[:, :i])
            save_json(worker.with_suffix('.json'), dict(completed=i, last_column=j))
            print(f'Column {j+1}/{len(values)}', flush=True)
        return matrix


def probe_chromatic_optics_column(evaluation, values, index):
    """Centered physical Vary step, per unit scaled knob change."""
    vary = evaluation.vary[index]
    dv = np.zeros(len(values))
    dv[index] = vary.step
    try:
        evaluation.set(values+dv)
        plus = evaluation.evaluate(ideal=True)
        evaluation.set(values-dv)
        minus = evaluation.evaluate(ideal=True)
        return (plus-minus) / (2 * vary.step / vary.weight)
    finally:
        evaluation.set(values)
