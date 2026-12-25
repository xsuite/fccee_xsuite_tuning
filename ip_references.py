"""Offline radiating reference optics and the response definitions used by 101."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import inspect
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import xtrack as xt

import ip_response_cache as cache
from commissioning_settings import IPSettings, commissioning_joint_fit, make_commissioning_settings
from corr_waist import build_waist_corr_optimizer, prepare_waist_matrix
from corr_orbit import (build_orbit_corr_optimizer, build_orbit_targets, build_orbit_vary,
                        OrbitMeasurement, bpm_targets, rms, plane_values,
                        plane_metrics, within_bpm_bounds)
from corr_tune import build_tune_corr_optimizer, build_tune_preservation_targets
from orbit_tune_feedback import FeedbackSettings, OrbitTuneFeedback, IPFeedbackSettings, IPOrbitTuneFeedback
from correction import Correction
from correction_optimizer import CorrectionOptimizer
from orbit_cleanup import OrbitCorrection, OrbitState
from correction_progress import IP_STAGES, ip_event
from ip_acquisition import (MultiMomentumCorrection, MultiMomentumMeasurement,
                            ChromaticOpticsReading, check_inner_feedback)
from machine_preparation import prepare_nominal_machine
from optics_scan import OpticsScan
from radiation_tools import STEPS_R_MATRIX, save_json
from reference_optics import lattice_digest, load_twiss, save_twiss
from response_cache import CachedResponses, save_optimizer_responses
from commissioning_radiation import (GLOBAL_RESPONSES, RADIATION_METHOD, apply_fixed_taper,
                                     correction_kwargs, ip_twiss, reference_twiss)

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
    line = prepare_nominal_machine(directory/'optics/fccee_z_lcc_nominal.json', start=settings.start)
    line.set(OpticsScan(directory/'optics').strengths(1.))
    apply_fixed_taper(line, directory/GLOBAL_RESPONSES, inputs['reference_sha256'])
    return line, IPReference(reference_twiss(line), directory)


def nominal_feedback(line, reference, responses=None):
    if responses is None:
        responses = orbit_response_data(reference.reference_dir)
    return IPOrbitTuneFeedback(line, reference, ip_twiss(line, reference), responses)


def orbit_response_data(reference_dir):
    """Bind both inner corrections to the nominal beta-star cache from 100b."""
    cache = CachedResponses(Path(reference_dir) / GLOBAL_RESPONSES / 'optics_000')
    return {key: cache[key] for key in ('orbit_x', 'orbit_y', 'tunes')}


# These declarations also affect every nominal IP response probe.
FEEDBACK_SOURCES = (FeedbackSettings, OrbitTuneFeedback, IPFeedbackSettings, IPOrbitTuneFeedback,
                    Correction.apply_step, Correction.correction_direction, Correction._fit_options,
                    Correction._direction, CorrectionOptimizer.correction_direction,
                    bpm_targets, rms, plane_values, plane_metrics, within_bpm_bounds,
                    OrbitState.__init__, OrbitCorrection.__init__, OrbitCorrection.state_from_orbit,
                    OrbitCorrection._planes, OrbitCorrection._direction,
                    orbit_response_data, build_orbit_corr_optimizer, build_orbit_targets, build_orbit_vary,
                    build_tune_corr_optimizer, build_tune_preservation_targets)

RETAINED_STATE_SOURCES = (Correction._capture_settings, Correction.retain, Correction.restore,
                          Correction.retained_knobs.fget, Correction.knob_names.fget,
                          Correction.feedback.fget, Correction.capture_settings,
                          Correction.retain_entrance)

def probe_fingerprint(*sources):
    """Hash the physical readout and nominal probes. Live fits and reports are independent."""
    from beam_measurements import (BetaMeasurement, CouplingMeasurement, DispersionMeasurement,
                                   IPOpticsMeasurement, PhaseMeasurement, TuneMeasurement, phase_advances)
    from measurement import Acquisition, Measurement
    common = (IPReference, ip_twiss, correction_kwargs, reference_twiss, nominal_ip_line,
              nominal_feedback, *FEEDBACK_SOURCES, *RETAINED_STATE_SOURCES,
              Acquisition, Measurement, IPOpticsMeasurement, BetaMeasurement, CouplingMeasurement,
              DispersionMeasurement, OrbitMeasurement, PhaseMeasurement, TuneMeasurement, phase_advances)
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
    return dict(reference_sha256=digest, start=settings.start, xtrack_version=xt.__version__,
                taper=lattice_digest(taper), radiation_method=RADIATION_METHOD,
                offsets=list(settings.momentum_offsets), steps_R_matrix=STEPS_R_MATRIX)


def waist_implementation():
    from corr_waist import (WaistCorrection, WaistMeasurement, build_waist_targets, build_waist_vary,
                            measure_waist_response, _nominal_columns)
    return probe_fingerprint(WaistMeasurement, WaistCorrection.__init__, WaistCorrection.acquire,
                             WaistCorrection.measure, WaistCorrection.set, check_inner_feedback,
                             build_waist_targets, build_waist_vary, build_waist_corr_optimizer,
                             measure_waist_response, _nominal_columns, prepare_waist_matrix)


def skew_implementation():
    from corr_chromatic_dy_and_coupling import (
        ChromaticDyAndCouplingCorrection, ChromaticDyAndCouplingMeasurement,
        build_chromatic_dy_and_coupling_targets, build_chromatic_dy_and_coupling_vary,
        build_chromatic_dy_and_coupling_constraints)
    return chromatic_probe_fingerprint(
        ChromaticDyAndCouplingCorrection.__init__, ChromaticDyAndCouplingCorrection.acquire,
        ChromaticDyAndCouplingMeasurement, build_chromatic_dy_and_coupling_targets,
        build_chromatic_dy_and_coupling_vary, build_chromatic_dy_and_coupling_constraints,
        check_inner_feedback, cache.measure, nominal_chromatic_evaluation,
        measure_chromatic_columns, _chromatic_columns)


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


def prepare_waist_response(optimizer, *, settings, allow_build, event):
    """Prepare the actual Xdeps response, including the factors used during correction."""
    reference = optimizer.measurement.reference
    directory, inputs = ip_directory(reference.reference_dir, settings)
    steps = [v.step for v in optimizer.vary]
    metadata = dict(steps=steps, reference_sha256=inputs['reference_sha256'],
                    taper=optimizer.measurement.line.metadata['commissioning']['fixed_taper_sha256'],
                    radiation_method=reference.twiss_kwargs['radiation_method'], delta0=reference.twiss_kwargs['delta0'],
                    reference_tunes=[reference.twiss.qx, reference.twiss.qy, reference.twiss.qs])
    if (directory/'responses.json').is_file():
        response = CachedResponses(directory)['waist']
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
        save_optimizer_responses(directory, {'waist': optimizer})
        response = optimizer.response.to_dict(include_svd=True)
        event('waist', 'cached', 'Prepared nominal IP waist response', completed=len(steps), total=len(steps))
    return response, waist_spec(response)


def nominal_chromatic_evaluation(line, reference, feedback, settings):
    from corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingCorrection
    return ChromaticDyAndCouplingCorrection(line, reference, feedback, settings,
                                           commissioning_joint_fit(make_commissioning_settings()), nominal=True)


def measure_chromatic_columns(ev, columns, report):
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

    matrix = cache.measure(set_values, ev.evaluate, values[columns], steps, step=1., report=report)
    return matrix * (np.array([v.weight for v in selected]) / steps)


def _chromatic_columns(reference_dir, settings, columns):
    line, reference = nominal_ip_line(reference_dir, settings)
    feedback = nominal_feedback(line, reference)
    ev = nominal_chromatic_evaluation(line, reference, feedback, settings)
    return ev.spec, measure_chromatic_columns(ev, columns, lambda message: None)


def prepare_chromatic_dy_and_coupling_response(line, reference, feedback, settings, *, allow_build, event):
    ev = nominal_chromatic_evaluation(line, reference, feedback, settings)
    stage = 'chromatic_dy_and_coupling'
    directory = reference.reference_dir/'ip_responses'/cache.fingerprint(ev.spec)
    path = directory/f'{stage}.npz'
    if path.exists():
        response = cache.load(path, ev.spec)
    else:
        if not allow_build:
            raise FileNotFoundError(f'Missing {path}. Run 100c_prepare_ip_responses.py first.')
        total = len(ev.knobs)
        completed = 0

        def progress(count):
            nonlocal completed
            completed += count
            event(stage, 'calibrating', 'Preparing nominal IP response', completed=completed, total=total)

        progress(0)
        count = min(settings.response_workers, total)
        if count == 1:
            matrix = measure_chromatic_columns(ev, slice(None), lambda message: progress(1))
        else:
            matrix = np.empty((len(ev.measurement.readings), total))
            with ProcessPoolExecutor(count, mp_context=get_context('spawn')) as pool:
                jobs = {pool.submit(_chromatic_columns, reference.reference_dir, settings,
                                    slice(i, None, count)): i for i in range(count)}
                for job in as_completed(jobs):
                    spec, data = job.result()
                    if spec != ev.spec:
                        raise ValueError('Chromatic Dy and coupling worker definitions differ')
                    matrix[:, jobs[job]::count] = data
                    progress(data.shape[1])
        response = cache.save(path, ev.spec, matrix)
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
    cache.save(directory/f'{stage}.npz', spec, responses[stage]['matrix'])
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
            responses[stage] = CachedResponses(directory)[stage]
            if spec != waist_spec(responses[stage]):
                raise ValueError('Inconsistent waist response. Run 100c_prepare_ip_responses.py.')
        else:
            if spec['implementation_sha256'] != inputs['implementation']:
                raise ValueError('Inconsistent skew response. Run 100c_prepare_ip_responses.py.')
            responses[stage] = cache.load(directory/f'{stage}.npz', spec)
    return clean, responses, definitions


def chromatic_optics_directory(directory, settings, ip_settings):
    from corr_chromatic_optics import chromatic_optics_implementation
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
    return clean, spec, cache.load(path, spec), path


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
