"""Offline radiating reference optics and the response definitions used by 101."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import inspect
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xtrack as xt

import ip_response_cache as cache
from corr_ip import (IPS, Evaluation, Feedback, Model, make_evaluation, nominal_model,
                     orbit_response_data, stage_names)
from corr_waist import prepare_waist_matrix
from ip_joint_correction import JointEvaluation
from corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingCorrection, rdt_fit_rows, rdt_response
from radiation_tools import STEPS_R_MATRIX, save_json
from reference_optics import lattice_digest, load_twiss, save_twiss
from response_cache import CachedResponses, save_optimizer_responses
from commissioning_radiation import GLOBAL_RESPONSES, RADIATION_METHOD, correction_kwargs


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
    """Include the physical readouts used in nominal waist probes."""
    from beam_measurements import (BetaMeasurement, CouplingMeasurement, DispersionMeasurement,
                                   IPOpticsMeasurement, PhaseMeasurement, TuneMeasurement, phase_advances)
    from corr_orbit import OrbitMeasurement
    from measurement import Acquisition, Measurement
    sources = (Acquisition, Measurement, IPOpticsMeasurement, BetaMeasurement,
               CouplingMeasurement, DispersionMeasurement, OrbitMeasurement, PhaseMeasurement, phase_advances,
               TuneMeasurement)
    return cache.fingerprint([lattice_digest(Path(__file__).with_name('corr_waist.py')),
                              *(inspect.getsource(source) for source in sources)])


def ip_directory(directory, settings, joint):
    inputs = reference_inputs(directory, settings)
    sources = [Model, Feedback, Evaluation, nominal_model, make_evaluation, cache.measure,
               JointEvaluation, rdt_fit_rows, rdt_response]
    inputs['waist'] = waist_implementation()
    inputs.update(joint=joint, ips=IPS, vertical_reference_emittance=settings.vertical_reference_emittance,
                  implementation=[hashlib.sha256(inspect.getsource(f).encode()).hexdigest()
                                  for f in sources],
                  workers=lattice_digest(Path(__file__).with_name('ip_response_workers.py')))
    root = directory/'ip_responses'
    path = root/cache.fingerprint(inputs)
    # Only the verified readouts below can reuse the earlier nominal probes.
    compatible = ('88ff9bda8f19d286859bcdbe40f3982acde9a4ee64598a6c0cbb1a2630170a80',
                  '12c4c5ddeeadea5c09b61a37702129c700a8fd3de312f9f43b95767f2a1d3261',
                  'c2c7b094df2f772771488503de4f47068fc7d6c9cf528a22cb8c77c7c3170160')
    if not path.exists() and inputs['waist'] in compatible:
        for digest in compatible[compatible.index(inputs['waist'])+1:]:
            previous = dict(inputs, waist=digest)
            legacy = root/cache.fingerprint(previous)
            if (legacy/'responses.json').is_file():
                return legacy, previous
    return path, inputs


def waist_spec(response):
    """Compare physical row and knob definitions independently of target values."""
    layout = response['layout']
    return dict(stage='waist', knobs=layout['columns'], scales=layout['knob_weights'],
                layout_sha256=cache.fingerprint(layout), **response['metadata'])


def prepare_waist_response(optimizer, *, settings, joint, allow_build, event):
    """Prepare the actual Xdeps response, including the factors used during correction."""
    model = optimizer.measurement.model
    directory, inputs = ip_directory(model.reference_dir, settings, joint)
    steps = [v.step for v in optimizer.vary]
    metadata = dict(steps=steps, reference_sha256=inputs['reference_sha256'],
                    taper=model.line.metadata['commissioning']['fixed_taper_sha256'],
                    radiation_method=model.kw['radiation_method'], delta0=model.kw['delta0'],
                    reference_tunes=[model.ref.qx, model.ref.qy, model.ref.qs])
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


def nominal_chromatic_evaluation(model, feedback, settings):
    from commissioning_settings import make_commissioning_settings
    from corr_joint_ip import commissioning_joint_fit
    fit = commissioning_joint_fit(make_commissioning_settings())
    return ChromaticDyAndCouplingCorrection(model, feedback, settings, clean_off=None, fit=fit)


def measure_chromatic_columns(ev, columns, report):
    """Probe physical Vary steps, returning normalized rows per unit scaled trim."""
    values = np.array(ev.model.line.get(ev.knobs), float)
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
    model = nominal_model(reference_dir, settings)
    feedback = Feedback(model, model.twiss(), orbit_response_data(reference_dir))
    ev = nominal_chromatic_evaluation(model, feedback, settings)
    return ev.spec, measure_chromatic_columns(ev, columns, lambda message: None)


def prepare_chromatic_dy_and_coupling_response(model, feedback, settings, *, allow_build, event):
    ev = nominal_chromatic_evaluation(model, feedback, settings)
    stage = 'chromatic_dy_and_coupling'
    directory = model.reference_dir/'ip_responses'/cache.fingerprint(ev.spec)
    path = directory/f'{stage}.npz'
    legacy = directory/'chromatic_coupling_dispersion.npz'
    if path.exists():
        response = cache.load(path, ev.spec)
    elif 'projection_sha256' not in ev.spec and legacy.exists():
        # response_spec verified the original rows, weights, knobs and steps.
        response = rdt_response(cache.load(legacy, ev.spec), ev.slices)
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
            matrix = np.empty((len(ev.target), total))
            with ProcessPoolExecutor(count, mp_context=get_context('spawn')) as pool:
                jobs = {pool.submit(_chromatic_columns, model.reference_dir, settings,
                                    slice(i, None, count)): i for i in range(count)}
                for job in as_completed(jobs):
                    spec, data = job.result()
                    if spec != ev.spec:
                        raise ValueError('Chromatic Dy and coupling worker definitions differ')
                    matrix[:, jobs[job]::count] = data
                    progress(data.shape[1])
        response = cache.save(path, ev.spec, matrix, n_objectives=ev.n_objectives)
        save_json(path.with_suffix('.json'), ev.spec)
    event(stage, 'cached', 'Loaded nominal IP response', response_source='nominal cache')
    # Reference files also need the full nominal Twiss, including s and delta.
    clean_off = {d: getattr(tw, 'twiss', tw) for d, tw in ev.base_off.items()}
    return dict(response, clean_off=clean_off), ev.spec


def save_ip_references(clean, responses, definitions, *, settings, joint):
    """Publish synchronous and off-energy optics and both projected responses."""
    directory, inputs = ip_directory(clean.reference_dir, settings, joint)
    directory.mkdir(parents=True, exist_ok=True)
    save_twiss(directory/'synchronous.npz', clean.ref, metadata=inputs)
    for index, delta in enumerate(settings.momentum_offsets):
        save_twiss(directory/f'offset_{index}.npz', clean.off_momentum[delta],
                   metadata=dict(inputs, delta=delta))

    # The waist matrix, target/vary layout and weighted SVD were saved together.
    if joint:
        # The joint fit omits the C- rows, which enter as nonlinear constraints.
        response = responses['chromatic_dy_and_coupling']
        spec = definitions['chromatic_dy_and_coupling']
        np.savez_compressed(directory/'joint_skew.npz', metadata=json.dumps(spec),
                            fingerprint=cache.fingerprint(spec),
                            **{k: response[k] for k in ('matrix', 'U', 's', 'Vh')})
        # Keep the prepared cache readable by both versions of 101.
        definitions = definitions.copy()
        definitions['joint_skew'] = definitions.pop('chromatic_dy_and_coupling')
    save_json(directory/'references.json', dict(inputs=inputs, kw=clean.kw, definitions=definitions))


def load_ip_references(reference_dir, settings, *, joint):
    """Load the prepared IP data without constructing a lattice or running Twiss."""
    root = Path(reference_dir)
    directory, inputs = ip_directory(root, settings, joint)
    path = directory/'references.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run 100c_prepare_ip_responses.py first.')
    saved = json.loads(path.read_text())
    definitions = saved['definitions']
    if joint and 'joint_skew' in definitions and 'chromatic_dy_and_coupling' not in definitions:
        definitions['chromatic_dy_and_coupling'] = definitions.pop('joint_skew')
    if saved['inputs'] != inputs or set(definitions) != set(stage_names(settings, joint=joint)):
        raise ValueError('Incompatible IP references. Run 100c_prepare_ip_responses.py.')
    ref = load_twiss(directory/'synchronous.npz', metadata=inputs)
    if saved['kw'] != dict(correction_kwargs(ref.delta[0]), chrom=False):
        raise ValueError('Incompatible 5D correction settings. Run 100c_prepare_ip_responses.py.')
    off = {d: load_twiss(directory/f'offset_{i}.npz', metadata=dict(inputs, delta=d))
           for i, d in enumerate(settings.momentum_offsets)}
    if any(not np.array_equal(table.name, ref.name) for table in off.values()):
        raise ValueError('Prepared off-momentum element order differs from synchronous optics')
    clean = SimpleNamespace(ref=ref, kw=saved['kw'], reference_dir=root, off_momentum=off)
    responses = {}
    for stage, spec in definitions.items():
        expected = 'chromatic_coupling_dispersion' if stage == 'chromatic_dy_and_coupling' else stage
        if (spec['stage'] != expected or spec['reference_sha256'] != inputs['reference_sha256']
                or spec['taper'] != inputs['taper'] or spec['delta0'] != float(ref.delta[0])
                or spec['radiation_method'] != inputs['radiation_method']
                or spec['reference_tunes'] != [ref.qx, ref.qy, ref.qs]
                or spec.get('offsets', inputs['offsets']) != inputs['offsets']):
            raise ValueError(f'Inconsistent {stage} reference. Run 100c_prepare_ip_responses.py.')
        if stage == 'waist':
            responses[stage] = CachedResponses(directory)[stage]
            if spec != waist_spec(responses[stage]):
                raise ValueError('Inconsistent waist response. Run 100c_prepare_ip_responses.py.')
        elif stage == 'chromatic_dy_and_coupling':
            responses[stage] = cache.load(directory/'joint_skew.npz', spec)
            responses[stage]['clean_off'] = off
        else:
            raw = root/'ip_responses'/cache.fingerprint(spec)/f'{stage}.npz'
            responses[stage] = cache.load(raw, spec)
    return clean, responses, definitions


def chromatic_optics_directory(directory, settings, ip_settings, *, implementation=None):
    from corr_chromatic_optics import chromatic_optics_implementation
    inputs = reference_inputs(directory, ip_settings)
    inputs['offsets'] = list(settings.momentum_offsets)
    inputs['implementation_sha256'] = implementation or chromatic_optics_implementation()
    return directory/'normal_off_momentum_responses'/cache.fingerprint(inputs), inputs


def save_chromatic_optics_references(clean, spec, *, settings, ip_settings):
    directory, inputs = chromatic_optics_directory(clean.reference_dir, settings, ip_settings,
                                                  implementation=spec['implementation_sha256'])
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory/'references.json', dict(inputs=inputs, spec=spec))


def load_chromatic_optics_references(reference_dir, settings, ip_settings, clean):
    """Share the synchronous and 5D tables used for IP correction."""
    settings.validate()
    root = Path(reference_dir)
    from corr_chromatic_optics import compatible_implementations
    for implementation in compatible_implementations():
        directory, inputs = chromatic_optics_directory(root, settings, ip_settings,
                                                      implementation=implementation)
        index = directory/'references.json'
        if index.is_file():
            break
    else:
        raise FileNotFoundError(f'Missing {index}. Run 100d_prepare_off_momentum_responses.py first.')
    saved = json.loads(index.read_text())
    spec = saved['spec']
    if saved['inputs'] != inputs or any(spec[key] != inputs[key] for key in
            ('reference_sha256', 'xtrack_version', 'implementation_sha256', 'offsets', 'start',
             'radiation_method', 'taper')):
        raise ValueError('Chromatic optics response inputs differ. Run 100d_prepare_off_momentum_responses.py.')
    if tuple(clean.off_momentum) != tuple(settings.momentum_offsets):
        raise ValueError('Prepared IP and chromatic optics momentum grids differ')
    if clean.kw['delta0'] != spec['delta0']:
        raise ValueError('Normal and IP reference momenta differ')
    path = root/'normal_off_momentum_responses'/cache.fingerprint(spec)/'response.npz'
    return clean, spec, cache.load(path, spec), path


# Older standalone studies import these helpers directly.
load_normal_references = load_chromatic_optics_references
save_normal_references = save_chromatic_optics_references
normal_directory = chromatic_optics_directory
