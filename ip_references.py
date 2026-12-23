"""Offline radiating reference optics and the response definitions used by 101."""

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xtrack as xt

import ip_response_cache as cache
from corr_ip import (IPS, Evaluation, Feedback, Model, make_evaluation, nominal_model,
                     orbit_response_data, stage_names)
from corr_waist import WaistMeasurement, build_waist_corr_optimizer, waist_fit_rows
from ip_joint_correction import JointEvaluation
from corr_chromatic_dy_and_coupling import rdt_fit_rows, rdt_response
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


def ip_directory(directory, settings, joint):
    inputs = reference_inputs(directory, settings)
    sources = [Model, Feedback, Evaluation, nominal_model, make_evaluation, cache.measure,
               JointEvaluation, waist_fit_rows, WaistMeasurement, build_waist_corr_optimizer,
               rdt_fit_rows, rdt_response]
    inputs.update(joint=joint, ips=IPS, vertical_reference_emittance=settings.vertical_reference_emittance,
                  implementation=[hashlib.sha256(inspect.getsource(f).encode()).hexdigest()
                                  for f in sources],
                  workers=lattice_digest(Path(__file__).with_name('ip_response_workers.py')))
    return directory/'ip_responses'/cache.fingerprint(inputs), inputs


def save_ip_references(clean, responses, definitions, *, settings, joint):
    """Publish synchronous and off-energy optics and both projected responses."""
    directory, inputs = ip_directory(clean.reference_dir, settings, joint)
    directory.mkdir(parents=True, exist_ok=True)
    save_twiss(directory/'synchronous.npz', clean.ref, metadata=inputs)
    for index, delta in enumerate(settings.momentum_offsets):
        save_twiss(directory/f'offset_{index}.npz', clean.off_momentum[delta],
                   metadata=dict(inputs, delta=delta))

    # Preserve the exact Xdeps scaling and SVD of the adjacent-phase fit.
    evaluation = Evaluation(clean, 'waist', Feedback(clean, clean.ref, orbit_response_data(clean.reference_dir)))
    optimizer = build_waist_corr_optimizer(
        evaluation, responses['waist'], np.asarray(evaluation.spec['scales']),
        clean.target(clean.ref, 'waist'), settings=settings,
        target_met=lambda metrics: settings.targets_met('waist', metrics))
    save_optimizer_responses(directory, {'waist': optimizer})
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
        if stage == 'chromatic_dy_and_coupling':
            responses[stage] = cache.load(directory/'joint_skew.npz', spec)
            responses[stage]['clean_off'] = off
        else:
            raw = root/'ip_responses'/cache.fingerprint(spec)/f'{stage}.npz'
            responses[stage] = cache.load(raw, spec)
    responses['waist']['optimizer_response'] = CachedResponses(directory)['waist']
    return clean, responses, definitions


def chromatic_optics_directory(directory, settings, ip_settings):
    from corr_chromatic_optics import NormalEvaluation, phase
    inputs = reference_inputs(directory, ip_settings)
    inputs['offsets'] = list(settings.momentum_offsets)
    inputs['implementation_sha256'] = hashlib.sha256(''.join(
        inspect.getsource(f) for f in (NormalEvaluation, phase, Feedback, Model)).encode()).hexdigest()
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
    if clean.kw['delta0'] != spec['delta0']:
        raise ValueError('Normal and IP reference momenta differ')
    path = root/'normal_off_momentum_responses'/cache.fingerprint(spec)/'response.npz'
    return clean, spec, cache.load(path, spec), path


# Older standalone studies import these helpers directly.
load_normal_references = load_chromatic_optics_references
save_normal_references = save_chromatic_optics_references
normal_directory = chromatic_optics_directory
