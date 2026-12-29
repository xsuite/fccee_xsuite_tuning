"""Offline radiating reference optics and the response definitions used by 101."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
import inspect
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re

import numpy as np
import xtrack as xt

from fccee_tuning.responses import response_cache as cache
from fccee_tuning.commissioning.commissioning_settings import (
    IPSettings, commissioning_skew_settings, make_commissioning_settings)
from fccee_tuning.corrections.corr_chromatic_optics import ChromaticOpticsCorrection
from fccee_tuning.corrections.corr_waist import build_waist_correction, waist_probe_sources
from fccee_tuning.corrections.corr_orbit import (
    OrbitMeasurement, orbit_feedback_sources, build_orbit_corr_optimizer)
from fccee_tuning.corrections.corr_tune import TuneMeasurement, build_tune_corr_optimizer
from fccee_tuning.corrections.orbit_tune_feedback import (
    FeedbackSettings, OrbitTuneFeedback, IPFeedbackSettings, IPOrbitTuneFeedback)
from fccee_tuning.corrections.correction import Correction
from fccee_tuning.corrections.correction_optimizer import CorrectionOptimizer
from fccee_tuning.commissioning.correction_progress import IP_STAGES, ip_event, optics_event
from fccee_tuning.corrections.measurement import (
    ChromaticOpticsReading, IPOpticsMeasurement, MultiMomentumMeasurement)
from fccee_tuning.machine.machine_preparation import (
    apply_fixed_taper, enable_mean_radiation, prepare_nominal_machine)
from fccee_tuning.machine.optics import (
    COMMISSIONING_START, OpticsScan, RADIATION_METHOD, STEPS_R_MATRIX, correction_kwargs, ip_twiss,
    load_twiss, reference_twiss, save_twiss)
from fccee_tuning.progress_log import save_json
from fccee_tuning.responses.response_cache import GLOBAL_RESPONSES, lattice_digest

IPS = ['ipa', 'ipd', 'ipg', 'ipj']


@dataclass(eq=False)
class IPReference:
    """Nominal optics and observation locations shared by all lines at the IP stages."""
    twiss: xt.TwissTable
    reference_dir: Path
    off_momentum_twiss: dict[float, xt.TwissTable] | None = None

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
    return line, IPReference(twiss=reference_twiss(line), reference_dir=directory)


def nominal_feedback(line, reference, responses=None):
    if responses is None:
        responses = orbit_response_data(reference.reference_dir)
    incoming_twiss = ip_twiss(line=line, reference=reference)
    return IPOrbitTuneFeedback(
        line=line, reference=reference, incoming_twiss=incoming_twiss, responses=responses)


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
                          Correction.feedback.fget,
                          Correction.retain_initial)


def _probe_source(obj):
    """Keep the pre-package spelling of local imports in the probe cache key."""
    source = inspect.getsource(obj)
    # Only these imports moved inside existing probes. Keep the module, imported
    # names and all calculation code in the fingerprint.
    return re.sub(
        r'(?m)^([ \t]+from )fccee_tuning\.(?:'
        r'corrections\.(?=corr_(?:tune|coupling|optics|orbit|chromatic_dy_and_coupling) import )'
        r'|responses\.(?=ip_references import ))',
        r'\1', source)


def probe_fingerprint(*sources):
    """Hash the physical readout and nominal probes. Live fits and reports are independent."""
    from fccee_tuning.corrections.corr_coupling import CouplingMeasurement
    from fccee_tuning.corrections.corr_optics import PhaseMeasurement
    from fccee_tuning.corrections.measurement import (
        Acquisition, BetaMeasurement, DispersionMeasurement, Measurement)
    common = (IPReference, ip_twiss, correction_kwargs, reference_twiss, nominal_ip_line, parallel_response,
              nominal_feedback, *FEEDBACK_SOURCES, *RETAINED_STATE_SOURCES,
              Acquisition, Measurement, IPOpticsMeasurement, BetaMeasurement, CouplingMeasurement,
              DispersionMeasurement, OrbitMeasurement, PhaseMeasurement, TuneMeasurement)
    return cache.fingerprint([_probe_source(f) for f in (*common, *sources)])


def chromatic_probe_fingerprint(*sources):
    """Fingerprint the shared measurements and the stage's nominal declarations."""
    m = MultiMomentumMeasurement
    return probe_fingerprint(ChromaticOpticsReading, m.__init__, m.off_momentum_twiss, m.scan,
                             m.read, m.measure, IPSettings.limits, CorrectionOptimizer.response_values,
                             chromatic_response_spec, measure_chromatic_columns, *sources)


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
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import skew_probe_sources
    return chromatic_probe_fingerprint(*skew_probe_sources(), IPSettings.off_c_minus_limit,
                                       nominal_chromatic_evaluation, _chromatic_columns)


def chromatic_optics_implementation():
    """Check probe definitions before starting a seed and the actual layout at binding."""
    return chromatic_probe_fingerprint(
        ChromaticOpticsCorrection.__init__, ChromaticOpticsCorrection.set, _optics_columns)


def ip_directory(directory, settings):
    inputs = reference_inputs(directory, settings)
    inputs.update(ips=IPS, vertical_reference_emittance=settings.vertical_reference_emittance,
                  waist=waist_implementation(), implementation=skew_implementation())
    return directory/'ip_responses'/cache.fingerprint(inputs), inputs


def waist_response_spec(response):
    """Describe the waist response using the optimizer layout and probe metadata."""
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
    line, reference = nominal_ip_line(reference_dir=reference_dir, settings=settings)
    feedback = nominal_feedback(line=line, reference=reference)
    correction = build_waist_correction(
        line=line, reference=reference, feedback=feedback, incoming_twiss=feedback.incoming_twiss,
        settings=settings, columns=columns, nominal=True)
    optimizer = correction.optimizer
    if ([(t.tag, t.labels) for t in optimizer.targets] != rows
            or [(v.name, v.step) for v in optimizer.vary] != probes[columns]):
        raise ValueError('Waist worker targets or probes differ')
    return correction.measure_response()


def prepare_waist_matrix(correction, settings, report):
    optimizer = correction.optimizer
    if min(settings.response_workers, len(optimizer.vary)) == 1:
        return correction.measure_response()
    rows = [(t.tag, t.labels) for t in optimizer.targets]
    probes = [(v.name, v.step) for v in optimizer.vary]
    return parallel_response(_waist_columns, correction.reference.reference_dir,
                             settings, rows, probes, shape=(optimizer.n_objectives, len(probes)),
                             workers=settings.response_workers, report=report)


def prepare_waist_response(correction):
    """Prepare the actual Xdeps response, including the factors used during correction."""
    reference, optimizer = correction.reference, correction.optimizer
    settings = optimizer.settings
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
        ip_event('waist', 'cached', 'Loaded nominal IP waist response', response_source='nominal cache')
    else:
        def report(completed):
            ip_event('waist', 'calibrating', 'Preparing nominal IP waist response',
                  completed=completed, total=len(steps))
        report(0)
        optimizer.set_response(prepare_waist_matrix(correction, settings, report))
        optimizer.response.metadata.update(metadata)
        directory.mkdir(parents=True, exist_ok=True)
        cache.save_optimizer_responses(directory, {'waist': optimizer})
        response = optimizer.response.to_dict(include_svd=True)
        ip_event('waist', 'cached', 'Prepared nominal IP waist response', completed=len(steps), total=len(steps))
    return response, waist_response_spec(response)


def nominal_chromatic_evaluation(line, reference, feedback, ip_settings):
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingCorrection
    settings = commissioning_skew_settings(make_commissioning_settings())
    return ChromaticDyAndCouplingCorrection(
        line=line, reference=reference, feedback=feedback,
        ip_settings=ip_settings, settings=settings, nominal=True)


def measure_chromatic_columns(correction, columns, report=None, *, worker=None):
    """Centered physical derivatives in optimizer order, including constraint-only rows."""
    values = np.array(correction.line.get(correction.knobs), float)
    indices = range(len(values))[columns]
    optimizer = correction.optimizer
    matrix = np.empty((optimizer.n_rows, len(indices)))
    try:
        for i, j in enumerate(indices, 1):
            vary = correction.vary[j]
            dv = np.zeros_like(values)
            dv[j] = vary.step
            correction.set(values + dv)
            plus = optimizer.response_values(correction.measurement.measure(ideal=True))
            correction.set(values - dv)
            minus = optimizer.response_values(correction.measurement.measure(ideal=True))
            matrix[:, i-1] = (plus - minus) / (2 * vary.step)
            if report is not None:
                report(i)
            if worker is not None:
                np.savez_compressed(worker.with_suffix('.npz'), indices=indices[:i], matrix=matrix[:, :i])
                save_json(worker.with_suffix('.json'), dict(completed=i, last_column=j))
                print(f'Column {j+1}/{len(values)}', flush=True)
    finally:
        correction.set(values)
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite response')
    return matrix


def _chromatic_columns(columns, reference_dir, settings, response_spec):
    line, reference = nominal_ip_line(reference_dir=reference_dir, settings=settings)
    feedback = nominal_feedback(line=line, reference=reference)
    correction = nominal_chromatic_evaluation(
        line=line, reference=reference, feedback=feedback, ip_settings=settings)
    if correction.response_spec != response_spec:
        raise ValueError('Chromatic Dy and coupling worker definitions differ')
    return measure_chromatic_columns(correction=correction, columns=columns)


def prepare_ip_responses(reference_dir, *, settings):
    """Prepare both IP responses and publish the index once the tables are complete."""
    if not settings.momentum_offsets:
        raise ValueError('Chromatic Dy and coupling requires off-momentum response rows')
    line, reference = nominal_ip_line(reference_dir=reference_dir, settings=settings)
    directory, inputs = ip_directory(reference.reference_dir, settings)
    orbit_data = orbit_response_data(reference_dir)

    # The waist optimizer saves its matrix and SVD directly in this directory.
    feedback = nominal_feedback(line=line, reference=reference, responses=orbit_data)
    waist_correction = build_waist_correction(
        line=line, reference=reference, feedback=feedback, incoming_twiss=feedback.incoming_twiss,
        settings=settings, nominal=True)
    _, waist_response_spec = prepare_waist_response(waist_correction)

    # Probe the skew knobs against the same nominal machine and feedback.
    feedback = nominal_feedback(line=line, reference=reference, responses=orbit_data)
    correction = nominal_chromatic_evaluation(
        line=line, reference=reference, feedback=feedback, ip_settings=settings)
    stage = 'chromatic_dy_and_coupling'
    path = directory/f'{stage}.npz'
    if path.exists():
        cache.load_ip_response(path, correction.response_spec)
    else:
        total = len(correction.knobs)

        def progress(completed):
            ip_event(stage, 'calibrating', 'Preparing nominal IP response', completed=completed, total=total)

        progress(0)
        if min(settings.response_workers, total) == 1:
            matrix = measure_chromatic_columns(correction=correction, columns=slice(None), report=progress)
        else:
            matrix = parallel_response(
                _chromatic_columns, reference.reference_dir, settings, correction.response_spec,
                shape=(correction.optimizer.n_rows, total), workers=settings.response_workers, report=progress)
        cache.save_ip_response(path, correction.response_spec, matrix)
    ip_event(stage, 'cached', 'Loaded nominal IP response', response_source='nominal cache')

    # The nominal scan also supplies the off-momentum references for both fits.
    save_twiss(directory/'synchronous.npz', reference.twiss, metadata=inputs)
    for index, delta in enumerate(settings.momentum_offsets):
        save_twiss(directory/f'offset_{index}.npz', reference.off_momentum_twiss[delta],
                   metadata=dict(inputs, delta=delta))
    response_specs = {'waist': waist_response_spec, stage: correction.response_spec}
    save_json(directory/'references.json',
              dict(inputs=inputs, kw=reference.twiss_kwargs, definitions=response_specs))


def load_ip_references(reference_dir, settings):
    """Load the prepared IP data without constructing a lattice or running Twiss."""
    root = Path(reference_dir)
    directory, inputs = ip_directory(root, settings)
    path = directory/'references.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run 100c_prepare_ip_responses.py first.')
    saved = json.loads(path.read_text())
    response_specs = saved['definitions']
    if saved['inputs'] != inputs or set(response_specs) != set(IP_STAGES):
        raise ValueError('Incompatible IP references. Run 100c_prepare_ip_responses.py.')
    reference_twiss = load_twiss(directory/'synchronous.npz', metadata=inputs)
    if saved['kw'] != dict(correction_kwargs(reference_twiss.delta[0]), chrom=False):
        raise ValueError('Incompatible 5D correction settings. Run 100c_prepare_ip_responses.py.')
    off_momentum_twiss = {
        d: load_twiss(directory/f'offset_{i}.npz', metadata=dict(inputs, delta=d))
        for i, d in enumerate(settings.momentum_offsets)}
    if any(not np.array_equal(table.name, reference_twiss.name) for table in off_momentum_twiss.values()):
        raise ValueError('Prepared off-momentum element order differs from synchronous optics')
    reference = IPReference(twiss=reference_twiss, reference_dir=root, off_momentum_twiss=off_momentum_twiss)
    responses = {}
    for stage, response_spec in response_specs.items():
        if (response_spec['stage'] != stage
                or response_spec['reference_sha256'] != inputs['reference_sha256']
                or response_spec['taper'] != inputs['taper']
                or response_spec['delta0'] != float(reference_twiss.delta[0])
                or response_spec['radiation_method'] != inputs['radiation_method']
                or response_spec['reference_tunes'] != [reference_twiss.qx, reference_twiss.qy, reference_twiss.qs]
                or response_spec.get('offsets', inputs['offsets']) != inputs['offsets']):
            raise ValueError(f'Inconsistent {stage} reference. Run 100c_prepare_ip_responses.py.')
        if stage == 'waist':
            responses[stage] = cache.CachedResponses(directory)[stage]
            if response_spec != waist_response_spec(responses[stage]):
                raise ValueError('Inconsistent waist response. Run 100c_prepare_ip_responses.py.')
        else:
            if response_spec['implementation_sha256'] != inputs['implementation']:
                raise ValueError('Inconsistent skew response. Run 100c_prepare_ip_responses.py.')
            responses[stage] = cache.load_ip_response(directory/f'{stage}.npz', response_spec)
    return reference, responses, response_specs


def chromatic_optics_directory(directory, settings, ip_settings):
    inputs = reference_inputs(directory, ip_settings)
    inputs['offsets'] = list(settings.momentum_offsets)
    inputs['implementation_sha256'] = chromatic_optics_implementation()
    return directory/'normal_off_momentum_responses'/cache.fingerprint(inputs), inputs


def load_chromatic_optics_references(reference_dir, settings, ip_settings, reference):
    """Share the synchronous and 5D tables used for IP correction."""
    root = Path(reference_dir)
    directory, inputs = chromatic_optics_directory(root, settings, ip_settings)
    index = directory/'references.json'
    if not index.is_file():
        raise FileNotFoundError(f'Missing {index}. Run 100d_prepare_off_momentum_responses.py first.')
    saved = json.loads(index.read_text())
    response_spec = saved['spec']
    if saved['inputs'] != inputs or any(response_spec[key] != inputs[key] for key in
            ('reference_sha256', 'xtrack_version', 'implementation_sha256', 'offsets', 'start',
             'radiation_method', 'taper')):
        raise ValueError('Chromatic optics response inputs differ. Run 100d_prepare_off_momentum_responses.py.')
    if tuple(reference.off_momentum_twiss) != tuple(settings.momentum_offsets):
        raise ValueError('Prepared IP and chromatic optics momentum grids differ')
    if reference.twiss_kwargs['delta0'] != response_spec['delta0']:
        raise ValueError('Normal and IP reference momenta differ')
    path = root/'normal_off_momentum_responses'/cache.fingerprint(response_spec)/'response.npz'
    return reference, response_spec, cache.load_ip_response(path, response_spec), path


def chromatic_response_spec(correction, stage, saved=None):
    """Build the response specification and check it against the saved one, if supplied."""
    ip_reference, optimizer = correction.reference, correction.optimizer
    if not correction.targets or not correction.vary:
        raise ValueError('Chromatic correction needs objectives and varying knobs')
    if len({t.tag for t in optimizer.targets}) != len(optimizer.targets):
        raise ValueError('Chromatic response targets require distinct tags')
    metadata = json.loads((ip_reference.reference_dir/'reference.json').read_text())
    scales = [float(v.weight) for v in correction.vary]
    steps = [float(v.step) for v in correction.vary]
    if len(set(correction.knobs)) != len(correction.knobs) or not all(np.isfinite(s) and s > 0 for s in scales + steps):
        raise ValueError('Expected distinct knobs with positive finite weights and probe steps')
    blocks = [dict(name=t.tag, length=n) for t, n in zip(optimizer.targets, optimizer.target_sizes, strict=True)]
    layout = dict(blocks=blocks, labels=[t.labels for t in optimizer.targets],
                  objectives=optimizer.n_objectives, steps=steps, units='physical')
    kw, reference_twiss = ip_reference.twiss_kwargs, ip_reference.twiss
    skew = stage == 'chromatic_dy_and_coupling'
    circuit = correction.line.metadata['correction_knobs']['coupling' if skew else 'optics']
    names = [group[0] for group in circuit['magnet_groups']] if skew else circuit['quadrupoles']
    magnets = dict(zip(circuit['knobs'], names, strict=True))
    response_spec = dict(stage=stage, reference_sha256=metadata['reference_sha256'],
        implementation_sha256=skew_implementation() if skew else chromatic_optics_implementation(),
        xtrack_version=xt.__version__, radiation_method=kw['radiation_method'], delta0=kw['delta0'],
        inner_feedback='restore baseline BPM orbit and tunes',
        taper=correction.line.metadata['commissioning']['fixed_taper_sha256'],
        bpm_names=list(reference_twiss.name[ip_reference.bpm_indices]), offsets=list(correction.momentum_offsets),
        knobs=correction.knobs, scales=scales, projection_sha256=cache.fingerprint(layout),
        n_objectives=optimizer.n_objectives, probe_steps=steps, blocks=blocks, units='physical',
        magnets=[magnets.get(k) for k in correction.knobs])
    if skew:
        response_spec.update(
            version=4, radiation='mean', method='5d', ips=IPS, steps_R_matrix=kw['steps_R_matrix'],
            reference_tunes=[float(reference_twiss.qx), float(reference_twiss.qy), float(reference_twiss.qs)],
            delta='local synchronous momentum plus fixed offsets',
            vertical_reference_emittance=correction.ip_settings.vertical_reference_emittance)
    else:
        response_spec.update(version=2, start=reference_twiss.name[0],
                             method='6d reference, 5d correction at nominal local delta plus offset')
    if saved is not None and saved != response_spec:
        keys = sorted(k for k in set(response_spec) | set(saved) if response_spec.get(k) != saved.get(k))
        raise ValueError(f'Chromatic response mismatch: {keys}')
    return response_spec


def prepare_chromatic_optics_responses(reference_dir, *, settings, ip_settings):
    """Prepare the quadrupole response and publish its index after all workers finish."""
    import fcntl
    root = Path(reference_dir)
    line, reference = nominal_ip_line(reference_dir=root, settings=ip_settings)
    feedback = nominal_feedback(line=line, reference=reference)
    correction = ChromaticOpticsCorrection(
        line=line, reference=reference, feedback=feedback,
        settings=settings, ip_settings=ip_settings, nominal=True)
    directory = root/'normal_off_momentum_responses'/cache.fingerprint(correction.response_spec)
    path = directory/'response.npz'
    if path.exists():
        response = cache.load_ip_response(path, correction.response_spec)
    else:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory/'prepare.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            matrix = _prepare_optics_matrix(correction, directory)
            response = cache.save_ip_response(path, correction.response_spec, matrix)
    index, inputs = chromatic_optics_directory(root, settings, ip_settings)
    index.mkdir(parents=True, exist_ok=True)
    save_json(index/'references.json', dict(inputs=inputs, spec=correction.response_spec))
    optics_event('cached', 'Normal-quadrupole response ready', cache=str(path), columns=len(correction.knobs))
    return correction.response_spec, response


def _prepare_optics_matrix(correction, directory):
    """Keep the parent's exact local momentum and a checkpoint for each worker."""
    settings, ip_settings = correction.settings, correction.ip_settings
    reference = correction.reference
    correction.line.to_json(directory/'nominal.json.gz')
    save_json(directory/'spec.json', correction.response_spec)
    save_json(directory/'job.json', dict(reference_dir=str(reference.reference_dir.resolve()),
        twiss_kwargs=reference.twiss_kwargs, settings=asdict(settings), ip_settings=asdict(ip_settings)))
    total = len(correction.knobs)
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
                             shape=(correction.optimizer.n_rows, total),
                             workers=settings.response_workers, report=report,
                             progress_files=progress_files)


def _optics_columns(columns, directory, settings, ip_settings):
    worker = directory/f'worker_{columns.start}'
    with worker.with_suffix('.log').open('w') as stream, redirect_stdout(stream), redirect_stderr(stream):
        job = json.loads((directory/'job.json').read_text())
        response_spec = json.loads((directory/'spec.json').read_text())
        line = xt.load(directory/'nominal.json.gz', with_progress=False)
        enable_mean_radiation(line)
        reference = IPReference(twiss=reference_twiss(line), reference_dir=Path(job['reference_dir']))
        reference.twiss_kwargs = job['twiss_kwargs']
        feedback = nominal_feedback(line=line, reference=reference)
        correction = ChromaticOpticsCorrection(
            line=line, reference=reference, feedback=feedback,
            settings=settings, ip_settings=ip_settings, response_spec=response_spec, nominal=True)
        return measure_chromatic_columns(correction=correction, columns=columns, worker=worker)
