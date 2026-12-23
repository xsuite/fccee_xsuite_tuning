"""Phase-pair response, independent measurement noise and retained snapshots."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from test_fccee_optics_response import optics_problem


@pytest.fixture
def phase_problem(optics_problem):
    module, line, reference = optics_problem
    module.install_optics_knobs(line)
    settings = SimpleNamespace(
        phase_scale=1e-4, dispersion_weight=3e3, tune_tol=1e-5,
        ir_phase_weight=5., ir_half_length=.2, rcond=1e-5, max_trim_change=.5,
        phase_rms_tol=3e-4, phase_max_tol=1e-2, horizontal_dispersion_rms_tol=1e-3)
    measurement = module.PhaseOpticsMeasurement(
        line, reference, observation_names=['qd5', 'qf0', 'qf3', 'driftf1'],
        noise_std=1e-4, rng=np.random.default_rng(12346))
    return module, line, reference, measurement, settings


def build(problem):
    module, line, reference, measurement, settings = problem
    return module.build_phase_optics_corr_optimizer(
        line, reference, measurement=measurement,
        interaction_points=['qf0', 'bendd7'], settings=settings)


def test_phase_noise_is_per_pair_and_snapshot(phase_problem, monkeypatch):
    _, line, reference, measurement, _ = phase_problem
    state = deepcopy(measurement.rng.bit_generator.state)
    optimizer = build(phase_problem)
    assert measurement.rng.bit_generator.state == state
    assert measurement.bpm_names == ['qf0', 'driftf1', 'qf3', 'qd5']
    clean = measurement.from_twiss(reference, ideal=True)
    assert clean.noise_std == 0.
    np.testing.assert_allclose([sum(clean.dmux), sum(clean.dmuy)], [reference.qx, reference.qy])
    original_mux = reference.mux.copy()
    generator = np.random.default_rng(12346)
    expected_first = generator.normal(scale=1e-4, size=(2, 4))
    expected_second = generator.normal(scale=1e-4, size=(2, 4))
    calls = []
    def twiss(**kwargs):
        calls.append(kwargs)
        return reference
    monkeypatch.setattr(line, 'twiss4d', twiss)
    first = measurement.run(co_guess=reference.particle_on_co)
    np.testing.assert_allclose(np.array([first.dmux-clean.dmux, first.dmuy-clean.dmuy]), expected_first)
    assert abs(sum(first.dmux)-reference.qx) > 1e-6  # No enforced sum constraint.
    state = deepcopy(measurement.rng.bit_generator.state)
    metrics = optimizer.compute_metrics(first)
    for _ in range(3):
        assert optimizer.compute_metrics(first)['objective'] == metrics['objective']
        optimizer.goal(first)
        optimizer.print_metrics(first, log=lambda *args: None)
    assert measurement.rng.bit_generator.state == state
    second = measurement.run()
    np.testing.assert_allclose(np.array([second.dmux-clean.dmux, second.dmuy-clean.dmuy]), expected_second)
    np.testing.assert_array_equal(reference.mux, original_mux)
    np.testing.assert_array_equal(first.dx, clean.dx)
    assert first.qx == clean.qx and first.qy == clean.qy
    assert calls == [dict(chrom=False, co_guess=reference.particle_on_co), dict(chrom=False)]


def test_phase_response_is_analytic_and_matches_tracking(phase_problem, monkeypatch):
    _, line, reference, measurement, _ = phase_problem
    original_twiss = line.twiss4d
    def unexpected(*args, **kwargs):
        pytest.fail('Model preparation must not track or probe knobs')
    with monkeypatch.context() as context:
        context.setattr(line, 'twiss', unexpected)
        context.setattr(line, 'twiss4d', unexpected)
        context.setattr(line, 'set', unexpected)
        line['on_corr_optics'] = 0.
        optimizer = build(phase_problem)
    line['on_corr_optics'] = 1.
    matrix = optimizer.response.matrix
    np.testing.assert_allclose(matrix[:4].sum(axis=0), matrix[-2], atol=1e-13)
    np.testing.assert_allclose(matrix[4:8].sum(axis=0), matrix[-1], atol=1e-13)
    # Include magnets on both sides of the last/first BPM pair.
    for magnet in ('qf0', 'qd3', 'qd7'):
        column = line.metadata['correction_knobs']['optics']['quadrupoles'].index(magnet)
        knob = optimizer.vary[column].name
        step = 1e-6
        try:
            line[knob] = step
            plus = measurement.from_twiss(original_twiss(chrom=False), ideal=True)
            line[knob] = -step
            minus = measurement.from_twiss(original_twiss(chrom=False), ideal=True)
        finally:
            line[knob] = 0.
        numerical = np.concatenate([np.atleast_1d((plus[key]-minus[key])/(2*step))
                                    for key in ('dmux', 'dmuy', 'dx', 'qx', 'qy')])
        np.testing.assert_allclose(matrix[:, column], numerical, rtol=3e-3, atol=1e-7)


def test_phase_objective_weights_variance_and_goal(phase_problem):
    _, _, reference, measurement, settings = phase_problem
    optimizer = build(phase_problem)
    measured = measurement.from_twiss(reference, ideal=True)
    weights = np.array([target.weight for target in optimizer.targets])
    a = np.array([5., 1., 1., 5.])
    np.testing.assert_allclose(weights[:8], np.tile(a/1e-4/2, 2))
    np.testing.assert_allclose(weights[8:12], 1500.)
    np.testing.assert_allclose(weights[-2:], 1e5)
    assert optimizer.goal(measured)
    measured.dmux[:] += 2e-4
    measured.dmuy[:] -= 1e-4
    measured.dx[:] += 2e-4
    measured['qx'] += 2e-6
    measured['noise_std'] = 1e-4
    phase_error = np.array([np.full(4, 2e-4), np.full(4, -1e-4)])
    expected = np.sum((a*phase_error/1e-4)**2)/4 + (3*2e-4/1e-3)**2 + (2e-6/1e-5)**2
    metrics = optimizer.compute_metrics(measured)
    assert metrics['objective'] == pytest.approx(expected)
    omega = np.tile(a/1e-4/2, 2)
    variance = (4e-8 * max(np.dot(omega**4, phase_error.ravel()**2-1e-8), 0.)
                + 2e-16*np.sum(omega**4))
    assert metrics['objective_variance'] == pytest.approx(variance)
    measured['noise_std'] = 0.
    assert optimizer.compute_metrics(measured)['objective_variance'] == 0.
    assert optimizer.goal(measured)
    measured.dmux[0] += 2*settings.phase_max_tol
    assert not optimizer.goal(measured)


@pytest.mark.parametrize('quantity,tolerance,error,limit', [
    ('dmux', 'phase_rms_tol', 2e-4, 1e-4),
    ('dmux', 'phase_max_tol', 2e-4, 1e-4),
    ('dx', 'horizontal_dispersion_rms_tol', 2e-4, 1e-4),
    ('qx', 'tune_tol', 2e-6, 1e-6),
])
def test_phase_tolerance_changes_goal_without_changing_objective_or_svd(
        phase_problem, quantity, tolerance, error, limit):
    _, _, reference, measurement, settings = phase_problem
    optimizer = build(phase_problem)
    measured = measurement.from_twiss(reference, ideal=True)
    measured[quantity] += error
    weights = [target.weight for target in optimizer.targets]
    objective = optimizer.compute_metrics(measured)['objective']
    svd = optimizer.response.svd
    assert optimizer.goal(measured)
    setattr(optimizer, tolerance, limit)
    assert not optimizer.goal(measured)
    assert getattr(settings, tolerance) != limit
    assert optimizer.compute_metrics(measured)['objective'] == objective
    assert [target.weight for target in optimizer.targets] == weights
    assert optimizer.response.svd is svd


def test_phase_direction_reuses_svd_and_scales_whole_step(phase_problem, monkeypatch):
    module, line, reference, measurement, settings = phase_problem
    optimizer = build(phase_problem)
    correction = module.OpticsCorrection(line, optics_optimizer=optimizer)
    measured = measurement.from_twiss(reference, ideal=True)
    measured.dmux[:] += np.array([.1, -.2, .15, -.05])
    measured.dx[:] += .01
    cached = optimizer.response.svd
    weights = np.array([target.weight for target in optimizer.targets])
    residual = np.r_[measured.dmux-optimizer.reference_measurement.dmux,
                     measured.dmuy-optimizer.reference_measurement.dmuy,
                     measured.dx-optimizer.reference_measurement.dx, 0., 0.]
    raw = np.linalg.lstsq(weights[:, None]*optimizer.response.matrix,
                         -weights*residual, rcond=settings.rcond)[0]
    assert np.max(np.abs(raw)) > settings.max_trim_change
    expected = raw * settings.max_trim_change/np.max(np.abs(raw))
    knobs = [vary.name for vary in optimizer.vary]
    before = line.get(knobs)
    state = deepcopy(measurement.rng.bit_generator.state)
    def unexpected(*args, **kwargs):
        pytest.fail('Direction must reuse the response and measured snapshot')
    monkeypatch.setattr(np.linalg, 'svd', unexpected)
    monkeypatch.setattr(line, 'twiss4d', unexpected)
    for _ in range(2):
        np.testing.assert_allclose(optimizer.correction_direction(measured), raw, atol=1e-12)
        np.testing.assert_allclose(correction._direction(measured), expected, atol=1e-12)
        assert optimizer.response.svd is cached
    np.testing.assert_array_equal(line.get(knobs), before)
    assert measurement.rng.bit_generator.state == state
