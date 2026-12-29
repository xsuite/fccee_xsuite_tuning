"""Closed-orbit readout, shared actions and regularization of total trims."""
from copy import copy
import importlib
from pathlib import Path

import numpy as np
import pytest
import xtrack as xt

from measurement_helpers import patch_fit


@pytest.fixture
def orbit_problem(monkeypatch, temp_context_default_func):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('fccee_tuning.corrections.corr_orbit')
    elements = {}
    for i in range(8):
        elements[f'h{i}'] = xt.Multipole(knl=[0.])
        if i == 0:
            elements['h_duplicate'] = xt.Multipole(knl=[0.])
        elements.update({f'v{i}': xt.Multipole(ksl=[0.]),
            f'qf{i}': xt.Quadrupole(length=.4, k1=.5),
            f'df{i}': xt.Drift(length=1.), f'bpm{i}': xt.Marker(),
            f'qd{i}': xt.Quadrupole(length=.4, k1=-.45),
            f'dd{i}': xt.Drift(length=1.)})
    line = xt.Line(elements=elements)
    line.particle_ref = xt.Particles(p0c=1e9)
    line.vars.update(dict(dx=0., dy=0., roll=0., on_errors=1., on_nonlinear=1.))
    line['bpm_dx'] = line.ref['dx'] * line.ref['on_errors']
    bpms = [f'bpm{i}' for i in range(8)]
    line.metadata['tuning_errors'] = dict(bpm_alignment_variables={
        name: dict(shift_x='bpm_dx', shift_y='dy', rot_s_rad='roll') for name in bpms})
    line.metadata['correction_knobs'] = dict(orbit={})
    for plane, prefix, field, sign in [('x', 'h', 'knl', -1.), ('y', 'v', 'ksl', 1.)]:
        correctors = [name for name in elements if name.startswith(prefix)]
        knobs = ['trim_' + name for name in correctors]
        monitors = bpms[::-1] if plane == 'x' else bpms[::2]
        line.metadata['correction_knobs']['orbit'][plane] = dict(
            correctors=correctors, knobs=knobs, monitors=monitors)
        for name, knob in zip(correctors, knobs):
            line[knob] = 0.
            getattr(line.ref[name], field)[0] = sign * line.ref[knob]
    line.build_tracker()
    reference = line.twiss4d(chrom=False)
    measurement = module.OrbitMeasurement(line)
    return module, line, reference, measurement


def test_nominal_reference_includes_chromaticity_and_preserves_4d_optics(orbit_problem):
    from fccee_tuning.machine.machine_preparation import nominal_reference
    from fccee_tuning.machine.optics import TWISS_COLUMNS

    _, line, on_momentum, _ = orbit_problem
    line.metadata['correction_knobs']['switches'] = dict(errors='on_errors', nonlinear='on_nonlinear')
    with nominal_reference(line, delta_chrom=2e-4) as reference:
        assert line['on_errors'] == 0. and line['on_nonlinear'] == 1.
        for key in (*TWISS_COLUMNS, 'qx', 'qy'):
            np.testing.assert_allclose(reference[key], on_momentum[key], rtol=1e-12, atol=1e-14)
        assert np.isfinite([reference.dqx, reference.dqy]).all()
    assert line['on_errors'] == 1.


def test_readout_is_shared_live_and_snapshot_based(orbit_problem, monkeypatch):
    module, line, reference, measurement = orbit_problem
    line.vars.update(dict(dx=1e-4, dy=-2e-4, roll=.1, trim_h0=1e-5, trim_v1=-2e-5))
    calls = []
    original = line.twiss4d
    def measured(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(line, 'twiss4d', measured)
    orbit = measurement.run()
    assert len(calls) == 1 and calls[0] == dict(only_orbit=True, chrom=False)
    tw = original(only_orbit=True, chrom=False)
    idx = tw.rows.indices[measurement.bpm_names]
    expected = ((tw.x[idx]-1e-4)*np.cos(.1)+(tw.y[idx]+2e-4)*np.sin(.1))
    np.testing.assert_allclose(orbit.bx, expected, atol=1e-14)
    assert orbit['trim_h0'] == 1e-5
    saved = orbit.bx.copy()
    line['on_errors'] = .5
    line['trim_h0'] = 3e-5
    converted = measurement.from_twiss(tw)
    np.testing.assert_allclose(converted.bx-orbit.bx, 5e-5*np.cos(.1))
    assert converted['trim_h0'] == 3e-5
    np.testing.assert_array_equal(orbit.bx, saved)
    assert orbit['trim_h0'] == 1e-5 and len(calls) == 1
    retained = measurement.read(orbit.acquisition)
    np.testing.assert_array_equal(retained.bx, saved)
    assert retained['trim_h0'] == 1e-5
    ideal = measurement.from_twiss(tw, ideal=True)
    np.testing.assert_array_equal(ideal.bx, tw.x[idx])
    np.testing.assert_array_equal(ideal.by, tw.y[idx])


def test_relative_orbit_and_absolute_readiness_use_the_same_reading(orbit_problem):
    from fccee_tuning.corrections.corr_orbit import OrbitCorrection

    module, line, reference, measurement = orbit_problem
    line.vars.update(dx=3e-4, dy=-2e-4, trim_v1=2e-6)
    initial = measurement.from_twiss(reference)
    settings = copy(module.DEFAULT_ORBIT_CORR_SETTINGS)
    settings.corrector_weight = 3.
    opts = [module.build_orbit_corr_optimizer(line, reference, plane=p, settings=settings,
            measurement=measurement, orbit_reading=initial, target_orbit_reading=initial.rows[::-1]) for p in 'xy']
    correction = OrbitCorrection(line, optimizers=opts, measurement=measurement)
    state = correction.state_from_orbit(initial)
    assert state.target_met and state.scaled_bpm_sum_squared == 0.
    assert not module.full_orbit_ready(initial, correction.settings)
    for opt in opts:
        plane = opt.plane
        metrics = opt.compute_metrics(initial)
        assert metrics[f'orbit_{plane}_rms'] == state.metrics[plane]['bpm_rms'] == 0.
        assert metrics[f'orbit_{plane}_corrector_rms'] == state.metrics[plane]['kick_rms']
    assert state.metrics['y']['kick_max'] == 2e-6


def test_orbit_target_uses_monitor_names_for_direction_and_goal(orbit_problem):
    module, line, reference, measurement = orbit_problem
    line['dx'] = 1e-4
    initial = measurement.from_twiss(reference)
    line['dx'] = 0.
    current = measurement.from_twiss(reference)
    opt = module.build_orbit_corr_optimizer(line, reference, plane='x',
        measurement=measurement, orbit_reading=current, target_orbit_reading=initial.rows[::-1])
    assert opt.goal(initial)
    assert not opt.goal(current)
    assert opt.compute_metrics(current)['orbit_x_rms'] == pytest.approx(1e-4)
    np.testing.assert_allclose(opt.correction_direction(initial), 0., atol=1e-15)
    np.testing.assert_allclose(opt.response.matrix @ opt.correction_direction(current),
                               (initial.bx - current.bx)[opt.monitor_indices], atol=1e-12)


@pytest.mark.parametrize('weight', [0., 3.])
def test_shared_solve_matches_augmented_lstsq_and_reuses_svd(orbit_problem, monkeypatch, weight):
    module, line, reference, measurement = orbit_problem
    line.vars.update(dict(dx=1e-4, dy=-2e-4, roll=.02, trim_h0=1e-5, trim_v1=-2e-5))
    orbit = measurement.run()
    settings = copy(module.DEFAULT_ORBIT_CORR_SETTINGS)
    settings.corrector_weight = weight
    optimizers = [module.build_orbit_corr_optimizer(line, reference, plane=plane,
                  measurement=measurement, orbit_reading=orbit, settings=settings) for plane in 'xy']
    expected = []
    for opt in optimizers:
        response = module.orbit_response(reference, opt.monitor_names,
            line.metadata['correction_knobs']['orbit'][opt.plane]['correctors'], opt.plane)
        np.testing.assert_array_equal(opt.response.matrix[:len(opt.monitor_names)], response)
        values = np.array([orbit[name] for name in opt.knob_names])
        readings = orbit['b'+opt.plane][opt.monitor_indices]
        matrix, residual = response/np.sqrt(len(readings)), readings/np.sqrt(len(readings))
        if weight:
            matrix = np.vstack([matrix, weight*np.eye(len(values))/np.sqrt(len(values))])
            residual = np.r_[residual, weight*values/np.sqrt(len(values))]
        expected.append(values + np.linalg.lstsq(matrix, -residual, rcond=settings.rcond)[0])
        metrics = opt.compute_metrics(orbit)
        assert metrics[f'orbit_{opt.plane}_objective'] == pytest.approx(
            np.mean(readings**2) + weight**2*np.mean(values**2))
        status = opt.target_status(ret=True, action_results={measurement: orbit})
        np.testing.assert_allclose(status.residue[:len(readings)], readings)
        assert opt.actions == [measurement] and opt.action_twiss is None
    calls = []
    svd = np.linalg.svd
    def counted(*args, **kwargs):
        calls.append(1)
        return svd(*args, **kwargs)
    monkeypatch.setattr(np.linalg, 'svd', counted)
    monkeypatch.setattr(measurement, 'run', lambda **kw: pytest.fail('Unexpected tracking'))
    for opt, values in zip(optimizers, expected):
        opt.run_lstsq(action_results={measurement: orbit})
        np.testing.assert_allclose(line.get(opt.knob_names), values, atol=1e-14)
    assert len(calls) == 2
    cached = [opt.solver._last_jac_svd for opt in optimizers]
    next_orbit = measurement.from_twiss(line.twiss4d(only_orbit=True, chrom=False))
    # Twiss may decompose a small tracking matrix; count correction solves only.
    calls.clear()
    for opt in optimizers:
        opt.run_lstsq(action_results={measurement: next_orbit})
    assert not calls
    assert all(opt.solver._last_jac_svd is cache for opt, cache in zip(optimizers, cached))
    assert line['on_errors'] == line['on_nonlinear'] == 1.


def test_strength_penalty_removes_invisible_existing_kicks(orbit_problem):
    module, line, reference, measurement = orbit_problem
    # Two colocated equal/opposite kicks leave every BPM reading unchanged.
    line['trim_h0'], line['trim_h_duplicate'] = 1e-4, -1e-4
    orbit = measurement.run()
    opt = module.build_orbit_corr_optimizer(line, reference, plane='x',
                                            measurement=measurement, orbit_reading=orbit)
    opt.run_lstsq(action_results={measurement: orbit})
    np.testing.assert_allclose(line.get(['trim_h0', 'trim_h_duplicate']), [1e-4, -1e-4], atol=1e-14)
    settings = copy(module.DEFAULT_ORBIT_CORR_SETTINGS)
    settings.corrector_weight = 1.
    opt = module.build_orbit_corr_optimizer(line, reference, plane='x', settings=settings,
                                            measurement=measurement, orbit_reading=orbit)
    opt.run_lstsq(action_results={measurement: orbit})
    np.testing.assert_allclose(line.get(opt.knob_names), 0., atol=1e-13)
    assert opt.goal(measurement.run())


def test_invalid_readings_fail_before_changing_controls(orbit_problem):
    module, line, reference, measurement = orbit_problem
    orbit = measurement.run()
    opt = module.build_orbit_corr_optimizer(line, reference, plane='x',
                                            measurement=measurement, orbit_reading=orbit)
    before = line.get(opt.knob_names)
    orbit.bx[0] = np.nan
    assert not opt.goal(orbit)
    with pytest.raises(ValueError, match='non-finite'):
        opt.run_lstsq(action_results={measurement: orbit})
    assert line.get(opt.knob_names) == before
    reference.x[reference.rows.indices['bpm0']] = np.nan
    with pytest.raises(ValueError, match='Non-finite'):
        measurement.from_twiss(reference)




def test_orbit_noise_follows_alignment_and_is_cached(orbit_problem):
    from copy import deepcopy
    from fccee_tuning.corrections.measurement import Acquisition
    module, line, twiss, _ = orbit_problem
    line.vars.update(dict(dx=1e-4, dy=-2e-4, roll=.1))
    rng = np.random.default_rng(42)
    measurement = module.OrbitMeasurement(line, noise_std=1e-6, rng=rng)
    initial_state = deepcopy(rng.bit_generator.state)
    ideal = measurement.from_twiss(twiss, ideal=True)
    assert rng.bit_generator.state == initial_state
    assert ideal.uncertainty['bx'] == 0.
    noiseless = module.OrbitMeasurement(line).from_twiss(twiss)
    acquisition = Acquisition(twiss)
    measured = measurement.read(acquisition)
    expected_noise = np.random.default_rng(42).normal(scale=1e-6, size=(2, len(measurement.bpm_names)))
    np.testing.assert_allclose(measured.bx - noiseless.bx, expected_noise[0], atol=1e-19)
    np.testing.assert_allclose(measured.by - noiseless.by, expected_noise[1], atol=1e-19)
    assert measured.uncertainty == dict(bx=1e-6, by=1e-6)
    state = deepcopy(rng.bit_generator.state)
    np.testing.assert_array_equal(measurement.read(acquisition).bx, measured.bx)
    assert rng.bit_generator.state == state
    np.testing.assert_array_equal(twiss.x[twiss.rows.indices[measurement.bpm_names]], ideal.bx)

def test_orbit_fit_follows_target_and_vary_order(orbit_problem, monkeypatch):
    from xdeps import ResponseMismatchError

    module, line, reference, measurement = orbit_problem
    line.vars.update(dx=3e-4, trim_h0=2e-5, trim_h3=-3e-5)
    orbit = measurement.run()
    settings = copy(module.DEFAULT_ORBIT_CORR_SETTINGS)
    settings.corrector_weight = 2.

    def build(**kwargs):
        return module.build_orbit_corr_optimizer(line, reference, plane='x', settings=settings,
            measurement=measurement, orbit_reading=orbit, **kwargs)

    original = build().response.to_dict(include_svd=True)

    # Feedback uses the weights of the nominal response even if the requested scales differ.
    feedback = build(response=original, use_response_weights=True, bpm_weight=7., kick_weight=3.)
    np.testing.assert_allclose(feedback.bpm_weights, 1/np.sqrt(8))
    np.testing.assert_allclose(feedback.kick_scales, 1.)

    def select(targets, vary):
        vary[4].weight = 3.
        targets[2].weight = 5.
        targets[2].value = 1e-4
        # Retain the strength targets for the two selected correctors.
        targets[8].weight = targets[12].weight = settings.corrector_weight / np.sqrt(2)
        return [targets[8], targets[2], targets[12], targets[0]], [vary[4], vary[0]]

    patch_fit(monkeypatch, module, select)
    opt = build()
    assert opt.knob_names == ['trim_h3', 'trim_h0']
    assert opt.monitor_names == ['bpm5', 'bpm7']
    np.testing.assert_array_equal(module.bpm_targets(opt), [1e-4, 0.])
    matrix = original['matrix'][np.ix_([8, 2, 12, 0], [4, 0])]
    np.testing.assert_array_equal(opt.response.matrix, matrix)
    readings = orbit.bx[opt.monitor_indices] - [1e-4, 0.]
    residual = np.array([orbit.trim_h0, readings[0], orbit.trim_h3, readings[1]])
    weights = np.array([np.sqrt(2.), 5., np.sqrt(2.), 1/np.sqrt(8)])
    step = np.linalg.lstsq(weights[:, None] * matrix, -weights * residual, rcond=None)[0]
    np.testing.assert_allclose(opt.correction_direction(orbit), step, atol=1e-15)
    assert opt.compute_metrics(orbit)['orbit_x_objective'] == pytest.approx(np.sum((weights*residual)**2))
    with pytest.raises(ValueError, match='Response shape'):
        build(response=original)
    cached = opt.response.to_dict(include_svd=True)
    stale = dict(cached, layout=dict(cached['layout'], columns=opt.knob_names[::-1]))
    with pytest.raises(ResponseMismatchError, match='columns'):
        build(response=stale)
    restored = build(response=cached)
    np.testing.assert_allclose(restored.correction_direction(orbit), step, atol=1e-15)
