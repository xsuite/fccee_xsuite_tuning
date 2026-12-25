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
        phase_noise_std=1e-4, interaction_points=['qf0', 'bendd7'],
        phase_scale=1e-4, dispersion_weight=3e3, tune_tol=1e-5,
        ir_phase_weight=5., ir_half_length=.2, rcond=1e-5, max_trim_change=.5,
        phase_rms_tol=3e-4, phase_max_tol=1e-2, horizontal_dispersion_rms_tol=1e-3)
    return module, line, reference, np.random.default_rng(12346), settings


def build(problem, response=None):
    module, line, reference, rng, settings = problem
    return module.build_optics_correction(
        line, reference, settings=settings, observation_names=['qd5', 'qf0', 'qf3', 'driftf1'],
        rng=rng, dispersion_measurement=None, tune_measurement=None, response=response)


def test_phase_noise_is_per_pair_and_snapshot(phase_problem, monkeypatch):
    _, line, reference, rng, _ = phase_problem
    state = deepcopy(rng.bit_generator.state)
    correction = build(phase_problem)
    optimizer, measurement = correction.optimizer, correction.measurement
    assert optimizer.actions == [measurement]
    assert not hasattr(optimizer, 'measurement')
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
    _, line, reference, _, _ = phase_problem
    original_twiss = line.twiss4d
    def unexpected(*args, **kwargs):
        pytest.fail('Model preparation must not track or probe knobs')
    with monkeypatch.context() as context:
        context.setattr(line, 'twiss', unexpected)
        context.setattr(line, 'twiss4d', unexpected)
        context.setattr(line, 'set', unexpected)
        line['on_corr_optics'] = 0.
        correction = build(phase_problem)
        optimizer, measurement = correction.optimizer, correction.measurement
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


def test_phase_fit_follows_targets_and_varies(phase_problem, monkeypatch, tmp_path):
    from response_cache import CachedResponses, save_optimizer_responses
    module, _, reference, _, settings = phase_problem
    full = build(phase_problem).optimizer
    make_targets = module.build_phase_optics_targets
    make_vary = module.build_phase_optics_vary
    # Leave out both neighbors of the closing phase pair. Its end BPM must
    # still be qf0. Select magnets independently of the installed knob order.
    rows = [13, 3, 8, 5]
    columns = [7, 2, 0]
    def targets(*args):
        all_targets = make_targets(*args)
        all_targets[3].tag = 'closing pair'
        return [all_targets[i] for i in rows]

    def varies(line):
        all_varies = make_vary(line)
        return [all_varies[i] for i in columns]

    monkeypatch.setattr(module, 'build_phase_optics_targets', targets)
    monkeypatch.setattr(module, 'build_phase_optics_vary', varies)
    opt = build(phase_problem).optimizer
    expected = full.response.matrix[np.ix_(rows, columns)]
    np.testing.assert_array_equal(opt.response.matrix, expected)
    save_optimizer_responses(tmp_path, {'optics': opt})
    cached = CachedResponses(tmp_path)['optics']
    correction = build(phase_problem, response=cached)
    opt, measurement = correction.optimizer, correction.measurement
    measured = measurement.from_twiss(reference, ideal=True)
    measured['qy'] += 1e-5
    measured.dmux[-1] += 3e-4
    measured.dx[0] -= 2e-4
    measured.dmuy[1] += 4e-4
    measured.uncertainty.update(dmux=1e-4, dmuy=2e-4, dx=1e-5, qy=1e-6)
    weights = np.array([t.weight for t in opt.targets])
    errors = np.array([1e-5, 3e-4, -2e-4, 4e-4])
    sigma = np.array([1e-6, 1e-4, 1e-5, 2e-4])
    metrics = opt.compute_metrics(measured)
    assert metrics['objective'] == pytest.approx(np.sum((weights*errors)**2))
    variance = np.sum(weights**4 * (4*sigma**2 * (errors**2 - sigma**2) + 2*sigma**4))
    assert metrics['objective_variance'] == pytest.approx(variance)
    step = np.linalg.lstsq(weights[:, None]*expected, -weights*errors, rcond=settings.rcond)[0]
    np.testing.assert_allclose(opt.correction_direction(measured), step, atol=1e-12)
    # Adding a single target changes the response, while preserving existing rows.
    rows.insert(1, 10)
    expanded = build(phase_problem).optimizer
    np.testing.assert_array_equal(expanded.response.matrix, full.response.matrix[np.ix_(rows, columns)])
    with pytest.raises(ValueError, match='Response shape'):
        build(phase_problem, response=cached)
    assert not np.allclose(expanded.correction_direction(measured), step)


def test_global_fit_replays_saved_knobs_for_solve_score_and_prediction(phase_problem, monkeypatch):
    _, line, reference, _, settings = phase_problem
    correction = build(phase_problem)
    opt, measurement = correction.optimizer, correction.measurement
    measured = measurement.from_twiss(reference, ideal=True)
    measured.dmux[0] += 2e-4
    knobs = correction.knobs
    start = np.linspace(-.01, .01, len(knobs))
    line.set(knobs, start)
    correction.retain(measured)
    assert correction.knob_regularization_weight == 0.
    assert correction.objective(measured) == opt.compute_metrics(measured)['objective']

    # Give the fit a nonzero penalty and move the live machine elsewhere.
    correction.knob_regularization_weight = 3.
    correction.knob_regularization_target = target = start / 2
    options = dict(knob_values=start, knob_regularization_weight=3., knob_regularization_target=target)
    expected = opt.correction_direction(measured, **options)
    assert np.max(np.abs(expected)) < settings.max_trim_change
    line.set(knobs, -start)
    correction.retain(measurement.from_twiss(reference, ideal=True))
    for vary in opt.vary:
        monkeypatch.setattr(vary, 'container', {})

    dk, info = correction.correction_direction(measured, return_info=True)
    assert info is None
    np.testing.assert_array_equal(dk, expected)
    cost, residual = correction.objective(measured, return_residual=True)
    assert cost == pytest.approx(residual @ residual + 9 * np.sum((start - target)**2))
    assert correction._metrics(measured)['objective'] == cost
    prediction = residual + [t.weight for t in opt.targets] * (opt.response.matrix @ dk)
    assert correction.predicted_objective(measured, dk) == pytest.approx(
        prediction @ prediction + 9 * np.sum((start + dk - target)**2))
    np.testing.assert_array_equal(line.get(knobs), -start)


def test_repeated_phase_target_shares_one_noise_draw(phase_problem, monkeypatch):
    module, _, reference, _, _ = phase_problem
    make_targets = module.build_phase_optics_targets
    def targets(*args):
        first = make_targets(*args)[0]
        second = first.copy()
        second.tag = 'same reading'
        return [first, second]
    monkeypatch.setattr(module, 'build_phase_optics_targets', targets)
    correction = build(phase_problem)
    opt = correction.optimizer
    measured = correction.measurement.from_twiss(reference, ideal=True)
    measured.uncertainty['dmux'] = 1e-4
    measured.dmux[0] += 2e-4
    both = opt.compute_metrics(measured)
    opt.targets[0].active = False
    one = opt.compute_metrics(measured)
    assert both['objective'] == pytest.approx(2 * one['objective'])
    assert both['objective_variance'] == pytest.approx(4 * one['objective_variance'])
    measured.dx[1] = 1.
    assert opt.compute_metrics(measured)['objective'] == one['objective']
    assert not opt.goal(measured)  # The physical Dx limit still applies.


def test_phase_objective_weights_variance_and_goal(phase_problem):
    _, _, reference, _, settings = phase_problem
    correction = build(phase_problem)
    optimizer = correction.optimizer
    measured = correction.measurement.from_twiss(reference, ideal=True)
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
    measured.uncertainty.update(dmux=1e-4, dmuy=1e-4)
    phase_error = np.array([np.full(4, 2e-4), np.full(4, -1e-4)])
    expected = np.sum((a*phase_error/1e-4)**2)/4 + (3*2e-4/1e-3)**2 + (2e-6/1e-5)**2
    metrics = optimizer.compute_metrics(measured)
    assert metrics['objective'] == pytest.approx(expected)
    omega = np.tile(a/1e-4/2, 2)
    variance = (4e-8 * max(np.dot(omega**4, phase_error.ravel()**2-1e-8), 0.)
                + 2e-16*np.sum(omega**4))
    assert metrics['objective_variance'] == pytest.approx(variance)
    measured.uncertainty.update(dmux=0., dmuy=0.)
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
    _, _, reference, _, settings = phase_problem
    correction = build(phase_problem)
    optimizer = correction.optimizer
    measured = correction.measurement.from_twiss(reference, ideal=True)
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
    _, line, reference, _, settings = phase_problem
    correction = build(phase_problem)
    optimizer, measurement = correction.optimizer, correction.measurement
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
