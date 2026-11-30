"""Phase-only fitting, including thick responses and the ring-closing pair."""
from copy import copy, deepcopy
import importlib
import numpy as np
import pytest
from test_fccee_optics_response import optics_problem


@pytest.fixture
def phase_problem(optics_problem):
    _, line, reference, _, _ = optics_problem
    module = importlib.import_module('corr_phase')
    names = [n for n in line.element_names if n.startswith(('qf','qd'))]
    settings = copy(module.DEFAULT_PHASE_CORR_SETTINGS)
    settings.phase_noise_rms = 0.
    optimizer = module.build_phase_corr_optimizer(line, reference, knobs=['trim','family','unused'],
        observation_names=names[::-1], interaction_points=['bendf3'], ip_names=['bendf3'], settings=settings)
    return module, line, reference, optimizer


def test_phase_response_matches_tracking_and_ring_sum(phase_problem):
    module, line, reference, opt = phase_problem
    matrix = opt.response.matrix
    n = len(opt.monitor_names)
    for j, vary in enumerate(opt.vary[:2]):
        value = line[vary.name]
        try:
            line[vary.name] = value+1e-6
            plus = line.twiss(method='4d')
            line[vary.name] = value-1e-6
            minus = line.twiss(method='4d')
        finally:
            line[vary.name] = value
        measured = np.array([(t.eval({t.action:plus})-t.eval({t.action:minus}))/2e-6 for t in opt.targets])
        np.testing.assert_allclose(matrix[:,j], measured, rtol=3e-3, atol=1e-5)
    for i in range(2):
        np.testing.assert_allclose(matrix[i*n:(i+1)*n].sum(axis=0), matrix[3*n+i], atol=1e-12)
    np.testing.assert_array_equal(matrix[:,-1],0.)
    assert all(t.tar[0]=='dx' for t in opt.targets[2*n:3*n])
    assert all(isinstance(t.tar, module.PhaseAdvance) for t in opt.targets[:2*n])


def test_phase_goal_and_objective_do_not_use_beta_alpha_or_ip_dx(phase_problem):
    module, line, reference, opt = phase_problem
    tw = deepcopy(reference)
    tw.betx[:] *= 3
    tw.bety[:] *= .5
    tw.alfx[:] += 20
    tw.alfy[:] -= 30
    tw.dx[reference.rows.indices['bendf3']] += 1.
    tw.mux[:] += 3.2
    tw.muy[:] -= 1.3
    assert opt.goal(tw)
    status = opt.target_status(ret=True, action_results=[tw])
    np.testing.assert_allclose(status.residue,0.,atol=1e-14)
    tw.mux[opt.monitor_indices[2]] += .01
    assert not opt.goal(tw)


def test_tune_gate_uses_measured_phase_and_dx_without_tune_error_gate(phase_problem):
    module, line, reference, opt = phase_problem
    tw = deepcopy(reference)
    tw.qx += 2e-5  # Within phase tolerances, outside the tune tolerance.
    assert module.phase_dispersion_goal(opt, tw)
    assert not opt.goal(tw)
    tw.dx[opt.monitor_indices] += 2e-3
    assert not module.phase_dispersion_goal(opt, tw)
    tw.dx[:] = reference.dx
    measurements = enable_noise(module, line, reference, opt, rms=1e-4)
    opt.target_status(ret=True, action_results=[tw])
    draws = measurements.record['draws']
    assert module.phase_dispersion_goal(opt, tw)
    assert measurements.record['draws'] == draws
    # A failing noisy phase readout must close the gate, even with ideal true phases.
    tw._data['_phase_advance_measurement']['errors'][1, 0] = .01
    assert not module.phase_dispersion_goal(opt, tw)
    assert measurements.record['draws'] == draws


@pytest.mark.parametrize('peak,fill,gate,ready', [
    (1.5e-3, 0., True, True),
    (2.1e-3, 0., True, False),
    (4e-4, 4e-4, False, False),
    (np.nan, 0., False, False),
])
def test_rms_tune_gate_and_final_peak_guard_are_distinct(monkeypatch, peak, fill, gate, ready):
    from types import SimpleNamespace
    module = importlib.import_module('corr_phase')
    reference = SimpleNamespace(dx=np.zeros(100), qx=.16, qy=.20)
    tw = SimpleNamespace(dx=np.zeros(100), qx=.16, qy=.20)
    opt = SimpleNamespace(reference=reference, monitor_indices=np.arange(100),
        phase_rms_tol=3e-4, phase_max_tol=2e-3, dx_err_rms_tol=1e-3, tune_tol=1e-5)
    errors = np.full(100, fill)
    errors[0] = peak
    monkeypatch.setattr(module, 'phase_advances',
                        lambda opt, table, p: np.zeros(100) if table is reference else errors)
    assert module.phase_dispersion_goal(opt, tw, require_max=False) is gate
    assert module.goal(opt, tw) is ready


def test_phase_retarget_reuses_svd_and_changes_pair_targets(phase_problem):
    module, line, reference, opt = phase_problem
    svd = opt.response.svd
    tw = deepcopy(reference)
    tw.mux[opt.monitor_indices[2]] += .01
    before = np.array([t.value for t in opt.targets])
    for target in opt.targets:
        target.value = float(target.eval({target.action:tw}))
    assert opt.response.svd is svd
    changed = np.array([t.value for t in opt.targets])-before
    np.testing.assert_allclose(changed[1:3], [.01,-.01],atol=1e-14)


def enable_noise(module, line, reference, opt, rms=1e-4):
    module.configure_phase_measurements(line, rms=rms, seed=42)
    measurements = module.PhaseMeasurements(line, reference, opt.monitor_names, opt.settings)
    opt.phase_measurements = measurements
    for target in opt.targets:
        if isinstance(target.tar, module.PhaseAdvance):
            old = target.tar
            target.tar = module.PhaseAdvance(old.plane, old.start, old.end, old.wrap, measurements)
    return measurements


def test_noise_readout_shared_by_objective_metrics_goal_and_repeated_calls(phase_problem):
    module, line, reference, opt = phase_problem
    measurements = enable_noise(module, line, reference, opt)
    tw = deepcopy(reference)
    original = tw.mux.copy()
    status = opt.target_status(ret=True, action_results=[tw])
    noise = measurements.errors(tw)
    n = len(opt.monitor_names)
    np.testing.assert_allclose(status.residue[:2*n], noise.ravel(), atol=1e-14)
    np.testing.assert_array_equal(status.residue[2*n:], 0.)
    metrics = opt.compute_metrics(tw)
    np.testing.assert_allclose(metrics['phase_err_rms'], np.sqrt(np.mean(noise**2, axis=1)))
    np.testing.assert_array_equal(metrics['phase_true_err_rms_diagnostic'], 0.)
    assert opt.goal(tw)
    opt.phase_rms_tol = 1e-10
    assert not opt.goal(tw)  # perfect true optics cannot bypass noisy stopping
    np.testing.assert_array_equal(tw.mux, original)
    np.testing.assert_array_equal(measurements.errors(reference), 0.)
    np.testing.assert_array_equal(measurements.errors(tw), noise)
    assert measurements.record['draws'] == 1
    assert not np.array_equal(measurements.errors(deepcopy(reference)), noise)


def test_noise_rms_independence_and_restart_stream(phase_problem):
    module, line, reference, opt = phase_problem
    measurements = enable_noise(module, line, reference, opt)
    samples = np.array([measurements.errors(deepcopy(reference)) for _ in range(2000)])
    assert np.std(samples) == pytest.approx(1e-4, rel=.02)
    assert abs(np.corrcoef(samples[:,0,0], samples[:,0,1])[0,1]) < .08
    assert abs(np.corrcoef(samples[:,0,0], samples[:,1,0])[0,1]) < .08
    # Round-trip the saved metadata, then compare the next measurement.
    import json
    from types import SimpleNamespace
    saved_line = SimpleNamespace(metadata=json.loads(json.dumps(line.metadata)))
    restarted = module.PhaseMeasurements(saved_line, reference, opt.monitor_names, opt.settings)
    expected = measurements.errors(deepcopy(reference))
    np.testing.assert_array_equal(restarted.errors(deepcopy(reference)), expected)


def test_retarget_does_not_add_noise_to_reference_or_rebuild_svd(phase_problem):
    module, line, reference, opt = phase_problem
    measurements = enable_noise(module, line, reference, opt)
    from correction_squeeze import retarget_correction
    from types import SimpleNamespace
    svd = opt.response.svd
    new_reference = deepcopy(reference)
    new_reference.mux[opt.monitor_indices[2]] += .01
    correction = SimpleNamespace(reference=reference, optimizers=SimpleNamespace(
        optics=opt, chromaticity=SimpleNamespace(targets=[], reference=reference)))
    retarget_correction(correction, new_reference)
    assert measurements.record.get('draws', 0) == 0
    np.testing.assert_allclose(opt.target_status(ret=True, action_results=[new_reference]).residue, 0.)
    assert opt.response.svd is svd
    assert opt.goal(new_reference)


def test_noisy_correction_uses_clean_response_and_reduces_optics_error(phase_problem):
    module, line, reference, ideal = phase_problem
    module.configure_phase_measurements(line, rms=1e-4, seed=42)
    opt = module.build_phase_corr_optimizer(line, reference,
        knobs=['trim','family','unused'], observation_names=ideal.monitor_names,
        interaction_points=['bendf3'], ip_names=['bendf3'])
    np.testing.assert_array_equal(opt.response.matrix, ideal.response.matrix)
    assert opt.phase_measurements.record.get('draws', 0) == 0
    svd = opt.response.svd
    line['trim'] += 1e-3
    before = line.twiss(method='4d')
    before_error = opt.compute_metrics(before)['phase_true_err_rms_diagnostic']
    opt.run_lstsq(action_results=[before])
    after = line.twiss(method='4d')
    after_error = opt.compute_metrics(after)['phase_true_err_rms_diagnostic']
    assert np.linalg.norm(after_error) < np.linalg.norm(before_error)
    assert opt.phase_measurements.record['draws'] == 2
    assert opt.response.svd is svd


def test_objective_noise_variance_matches_gaussian_sampling_with_weights(phase_problem):
    module, line, reference, opt = phase_problem
    measurements = enable_noise(module, line, reference, opt)
    n = len(opt.monitor_names)
    opt.targets[0].weight *= 5.
    tw = deepcopy(reference)
    tw.mux[opt.monitor_indices[2]] += .01
    tw.muy[opt.monitor_indices[3]] += .008
    status = opt.target_status(ret=True, action_results=[tw])
    weights = np.array([t.weight for t in opt.targets[:2*n]])
    # Independent ensemble checks the variance of the actual weighted objective.
    true = status.residue[:2*n] - measurements.errors(tw).ravel()
    rng = np.random.default_rng(123)
    samples = true + rng.normal(0., measurements.rms, (50000, 2*n))
    objectives = np.sum((samples*weights)**2, axis=1)
    variance = module.phase_objective_noise_variance(opt, tw)
    assert variance == pytest.approx(np.var(objectives), rel=.06)
    # The estimate uses existing measured residuals, without another noise draw.
    draws = measurements.record['draws']
    assert module.phase_objective_noise_variance(opt, tw) == variance
    assert measurements.record['draws'] == draws
    # Tuned/noiseless observables contribute no measurement variance.
    opt.targets[-2].value += .1
    tw.dx[:] += .2
    assert module.phase_objective_noise_variance(opt, tw) == variance


def test_noise_margin_has_finite_floor_and_vanishes_without_noise(phase_problem):
    module, line, reference, opt = phase_problem
    measurements = enable_noise(module, line, reference, opt)
    a, b = deepcopy(reference), deepcopy(reference)
    measurements.errors(a)[:] = 0.
    measurements.errors(b)[:] = 0.
    w4 = sum(t.weight**4 for t in opt.targets[:2*len(opt.monitor_names)])
    expected = 3*np.sqrt(4*measurements.rms**4*w4)
    assert module.phase_improvement_margin(opt, a, b) == pytest.approx(expected)
    measurements.rms = 0.
    assert module.phase_improvement_margin(opt, a, b) == 0.


def test_guarded_phase_step_uses_margin_and_reuses_response(phase_problem, monkeypatch):
    from types import SimpleNamespace
    from correction_from_threading import guarded_optics_step
    module, line, reference, opt = phase_problem
    enable_noise(module, line, reference, opt)
    svd = opt.response.svd
    line['trim'] += 1e-3
    before = line.twiss4d(chrom=False)
    correction = SimpleNamespace(line=line, optimizers=SimpleNamespace(
        optics=opt, tunes=SimpleNamespace(goal=lambda tw: True, vary=[])),
        last_accepted_twiss=before, correction_errors=(ValueError, RuntimeError),
        log=lambda *a: None, twiss=lambda **kw: line.twiss4d(**kw))
    # This phase-only lattice has no orbit correctors. Model a converged orbit
    # solver while exercising the fresh post-cleanup measurement and margin.
    cleanups = []
    def clean_orbit(line, orbit, penalties, **kwargs):
        assert orbit == []
        cleanups.append(penalties)
        return kwargs['initial_twiss'], []
    monkeypatch.setattr('correction_from_threading.cleanup_closed_orbit', clean_orbit)
    after, changed = guarded_optics_step(correction, before, [])
    assert cleanups
    assert changed and after is correction.last_accepted_twiss
    assert opt.response.svd is svd
    accepted = [t for t in correction.optics_step_history[0]['trials'] if t['accepted']]
    assert len(accepted) == 1
    trial = accepted[0]
    assert (trial['objective_before'] - trial['objective_after_recovery']
            > trial['required_improvement_after_recovery'] > 0.)
