"""Specification-level checks for spectral cleanup, bounds, search and restart."""
from copy import copy
import gc
import importlib
import runpy
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import xtrack as xt

from test_fccee_orbit import orbit_problem


@pytest.fixture
def cleanup_problem(orbit_problem):
    module, line, reference, measurement = orbit_problem
    settings = copy(module.DEFAULT_ORBIT_CLEANUP_SETTINGS)
    line['trim_h0'], line['trim_h_duplicate'] = 1e-4, -1e-4
    orbit = measurement.run()
    opts = module.build_orbit_correction(line, reference, measurement=measurement, settings=settings).optimizers
    return module, line, reference, measurement, orbit, opts, settings


def build_cleanup(line, reference, measurement, settings=None):
    from fccee_tuning.corrections.corr_orbit import build_orbit_correction
    from fccee_tuning.corrections.orbit_cleanup import OrbitCleanup
    return OrbitCleanup(build_orbit_correction(line, reference, measurement=measurement, settings=settings))


def test_construction_uses_ideal_reference_without_acquiring_orbit(cleanup_problem, monkeypatch):
    module, line, reference, measurement, _, _, settings = cleanup_problem
    def unexpected(*args, **kwargs):
        pytest.fail('Model construction must not acquire or perturb orbit readings')
    monkeypatch.setattr(line, 'twiss4d', unexpected)
    monkeypatch.setattr(measurement, 'run', unexpected)
    monkeypatch.setattr(measurement, '_apply_systematics', unexpected)
    monkeypatch.setattr(measurement, '_apply_noise', unexpected)
    before = line.get(measurement.knob_names)
    cleanup = build_cleanup(line, reference, measurement, settings)
    assert cleanup.initial_state is cleanup.current_state is cleanup.best_state is None
    assert all(opt.response.svd is not None for opt in cleanup.correction.optimizers)
    np.testing.assert_array_equal(line.get(measurement.knob_names), before)


@pytest.mark.parametrize('search_weights', [False, True])
def test_correction_acquires_current_orbit_with_callers_guess(cleanup_problem, monkeypatch, search_weights):
    module, line, reference, measurement, _, _, settings = cleanup_problem
    settings.max_weight_trials = settings.max_iterations = 1
    cleanup = build_cleanup(line, reference, measurement, settings)
    acquisitions = []
    measure = measurement.run
    def record(**kwargs):
        orbit = measure(**kwargs)
        acquisitions.append((kwargs['co_guess'], orbit))
        return orbit
    monkeypatch.setattr(measurement, 'run', record)
    for offset in (20e-6, 40e-6):
        line['dx'] = offset
        co_guess = line.twiss4d(only_orbit=True, chrom=False).particle_on_co
        acquisitions.clear()
        if search_weights:
            result = cleanup.run(co_guess=co_guess)
            assert result.initial_orbit_reading is cleanup.initial_state.orbit_reading is acquisitions[0][1]
        else:
            result = cleanup.correction.correct(
                co_guess=co_guess, corrector_strength_weight=.001, max_iterations=0)
            assert result.orbit_reading is acquisitions[0][1]
            assert len(acquisitions) == 1
        assert acquisitions[0][0] is co_guess


def test_fixed_fit_replays_both_planes_from_orbit_readbacks(cleanup_problem, monkeypatch):
    from fccee_tuning.corrections.correction import Correction

    module, line, reference, measurement, _, _, settings = cleanup_problem
    cleanup = build_cleanup(line, reference, measurement, settings)
    correction = cleanup.correction
    assert isinstance(correction, Correction)
    line['trim_v1'] = 1e-6
    orbit = measurement.run()
    saved = np.array(line.get(cleanup.correction.knob_names))
    line.set(cleanup.correction.knob_names, -saved)
    result = correction.correct(orbit_reading=orbit, corrector_strength_weight=.25, max_iterations=0)
    assert result.orbit_reading is orbit
    measured = correction.retained_reading
    assert measured is cleanup.current_state and measured.orbit_reading is orbit
    np.testing.assert_array_equal(line.get(cleanup.correction.knob_names), saved)
    assert correction.knob_regularization_weight == .5
    assert correction.knob_regularization_target == 0.

    line.set(cleanup.correction.knob_names, -saved)
    monkeypatch.setattr(measurement, 'run', lambda **kw: pytest.fail('Unexpected orbit measurement'))
    for opt in cleanup.correction.optimizers:
        for vary in opt.vary:
            monkeypatch.setattr(vary, 'container', {})
    dk = correction.correction_direction(measured)
    cost, residual = correction.objective(measured, return_residual=True)
    keep, info = correction.is_accepted(measured, measured, return_info=True)
    assert not keep and info['objective'] == cost
    assert info['metrics'] is measured.metrics
    assert 'objective_after' not in info and info['within_bounds'] == measured.ready
    assert cost == pytest.approx(residual @ residual + .25 * np.sum((saved/settings.kick_scale)**2))
    dx, dy = np.split(dk, [len(measured.strengths_x)])
    response = np.concatenate([opt.response.matrix @ step
                               for opt, step in zip(cleanup.correction.optimizers, (dx, dy), strict=True)])
    expected = (np.sum((residual + response/settings.bpm_scale)**2)
                + .25 * np.sum(((saved + dk)/settings.kick_scale)**2))
    assert correction.predicted_objective(measured, dk) == pytest.approx(expected)
    assert correction.predicted_objective(measured, dk, return_change=True) == pytest.approx(expected - cost)
    assert expected < cost
    np.testing.assert_array_equal(line.get(cleanup.correction.knob_names), -saved)


def test_orbit_feedback_restores_weight_and_diagnostics(cleanup_problem):
    from fccee_tuning.corrections.orbit_tune_feedback import GlobalOrbitTuneFeedback

    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    cleanup = build_cleanup(line, reference, measurement, settings)
    correction = cleanup.correction
    feedback = GlobalOrbitTuneFeedback(measurement, orbit_correction=correction,
                                       orbit_corrector_strength_weight=1.)
    correction.correct(orbit_reading=orbit, corrector_strength_weight=1., max_iterations=1)
    first, report = correction.retained_reading, correction.report
    history, result = correction.history, correction.result
    assert correction.twiss is first.orbit_reading.twiss
    assert result['stop_reason'] == report['stop_reason']
    assert result['objective'] == correction.objective(first) == history[-1]['objective']
    assert history[-1]['metrics'] is first.metrics
    state = feedback.snapshot()
    correction.correct(orbit_reading=orbit, corrector_strength_weight=10., max_iterations=0)
    assert correction.retained_reading is not first
    before = line.get(cleanup.correction.knob_names)
    feedback.restore(state)
    assert cleanup.current_state is first and correction.report is report
    assert correction.history is history and correction.result is result
    assert correction.retained_objective == result['objective']
    assert correction.corrector_strength_weight == 1.
    assert correction.retained_metrics is first.metrics
    assert correction.iterations_attempted == correction.accepted_steps == 1
    np.testing.assert_array_equal(line.get(cleanup.correction.knob_names), before)
    correction.restore()
    np.testing.assert_array_equal(line.get(cleanup.correction.knob_names), first.strengths)


@pytest.mark.parametrize('incoming_kick', [0., 2e-6])
def test_spectral_solution_matches_augmented_system_across_weights(
        cleanup_problem, monkeypatch, incoming_kick):
    module, line, reference, measurement, orbit, opts, settings = cleanup_problem
    if incoming_kick:
        # Add a visible kick to the cancelling pair in the fixture. Penalizing
        # only the step would give a different endpoint at every weight.
        line['trim_h1'] = incoming_kick
        line['dx'] = 20e-6
        orbit = measurement.run()
    cleanup = build_cleanup(line, reference, measurement, settings)
    initial = module.OrbitState(orbit_reading=orbit, optimizers=cleanup.correction.optimizers,
                                settings=settings, source={})
    calls = []
    svd = np.linalg.svd
    def counted(*args, **kwargs):
        calls.append(args[0].shape)
        return svd(*args, **kwargs)
    monkeypatch.setattr(np.linalg, 'svd', counted)
    measured_strengths = []
    run = measurement.run
    def record_trial(**kwargs):
        measured_strengths.append(line.get(cleanup.correction.knob_names))
        return run(**kwargs)
    monkeypatch.setattr(measurement, 'run', record_trial)

    for weight in (.001, .01, .1, 1., 10., 100.):
        expected = []
        for opt in cleanup.correction.optimizers:
            theta = np.array([orbit[name] for name in opt.knob_names])
            residual = orbit['b'+opt.plane][opt.monitor_indices]/settings.bpm_scale
            a = opt.response.matrix * settings.kick_scale/settings.bpm_scale
            # Independent solve for the total strength, including the null space.
            augmented = np.vstack([a, np.sqrt(weight)*np.eye(len(theta))])
            rhs = np.r_[a@(theta/settings.kick_scale)-residual, np.zeros(len(theta))]
            expected.extend(settings.kick_scale*np.linalg.lstsq(augmented, rhs, rcond=None)[0])
        cleanup.best_state = initial
        measured_strengths.clear()
        cleanup.correction.correct(
            orbit_reading=initial.orbit_reading, corrector_strength_weight=weight, stage_index=0, max_iterations=1, on_iteration=cleanup._consider)
        np.testing.assert_allclose(measured_strengths[0], expected, atol=1e-13)
    # A changed orbit can also trigger 6x6 closed-orbit solves. Only the two
    # BPM response decompositions must be shared across all six weights.
    assert [shape for shape in calls if shape != (6, 6)] == [
        opt.response.matrix.shape for opt in cleanup.correction.optimizers]


def test_cleanup_search_reuses_svd_and_removes_null_kicks(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    shapes = []
    svd = np.linalg.svd
    def counted(*args, **kwargs):
        shapes.append(args[0].shape)
        return svd(*args, **kwargs)
    monkeypatch.setattr(np.linalg, 'svd', counted)
    result = build_cleanup(line, reference, measurement).run(orbit_reading=orbit)
    assert result.report['ready_for_optics'] and result.report['target_met']
    assert [s['corrector_strength_weight'] for s in result.report['history']] == [.001,.01,.1,1.,10.,100.]
    assert shapes.count((8,9)) == shapes.count((4,8)) == 1
    assert result.report['total_trim_squared'] < 1e-22
    assert line['on_errors'] == line['on_nonlinear'] == 1.
    np.testing.assert_allclose(line.get(['trim_h0','trim_h_duplicate']), 0., atol=1e-13)
    assert result.orbit_reading.particle_on_co is not None


def test_retained_cleanup_result_does_not_keep_response_models_alive(cleanup_problem):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    cleanup = build_cleanup(line, reference, measurement, settings)
    result = cleanup.run(orbit_reading=orbit)
    optimizer_refs = [weakref.ref(opt) for opt in cleanup.correction.optimizers]
    svd_refs = [weakref.ref(opt.response.svd) for opt in cleanup.correction.optimizers]
    del cleanup
    gc.collect()
    assert all(ref() is None for ref in optimizer_refs + svd_refs)
    assert result.report['ready_for_optics']
    assert result.orbit_reading.particle_on_co is not None
    assert len(result.initial_orbit_reading.bx) == len(result.orbit_reading.bx)


def test_recovery_uses_current_orbit_and_keeps_endpoint_below_target(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    cleanup = build_cleanup(line, reference, measurement, settings)
    best = cleanup.best_state
    cached = [opt.response.svd for opt in cleanup.correction.optimizers]
    def unexpected_selection(*args):
        pytest.fail('Recovery must not rank candidates by trim strength')
    monkeypatch.setattr(module.OrbitState, 'better_than', unexpected_selection)
    shapes = []
    svd = np.linalg.svd
    def counted(matrix, **kwargs):
        shapes.append(matrix.shape)
        return svd(matrix, **kwargs)
    monkeypatch.setattr(np.linalg, 'svd', counted)

    # Both fresh inputs already meet 50 um and have the minimum possible trim
    # norm (zero). Recovery must nevertheless reduce the fixed-weight objective.
    for offset in (20e-6, 40e-6):
        line.set(cleanup.correction.knob_names, np.zeros(len(cleanup.correction.knob_names)))
        line['dx'] = offset
        current = measurement.run()
        expected = []
        for opt in cleanup.correction.optimizers:
            a = opt.response.matrix * settings.kick_scale / settings.bpm_scale
            residual = current['b' + opt.plane][opt.monitor_indices] / settings.bpm_scale
            augmented = np.vstack([a, np.sqrt(.001) * np.eye(a.shape[1])])
            rhs = np.r_[-residual, np.zeros(a.shape[1])]
            expected.extend(settings.kick_scale * np.linalg.lstsq(augmented, rhs, rcond=None)[0])
        result = cleanup.correction.correct(orbit_reading=current, corrector_strength_weight=.001, max_iterations=1)
        assert result.report['ready'] and result.report['trials'][0]['accepted']
        assert result.report['corrector_strength_weight'] == .001
        assert result.report['metrics']['x']['bpm_rms'] < offset
        assert np.linalg.norm(line.get(cleanup.correction.knob_names)) > 0.
        np.testing.assert_allclose(line.get(cleanup.correction.knob_names), expected, atol=1e-13)
        np.testing.assert_array_equal(
            [result.orbit_reading[k] for k in cleanup.correction.knob_names], line.get(cleanup.correction.knob_names))
    assert cleanup.best_state is best
    assert all(opt.response.svd is svd for opt, svd in zip(cleanup.correction.optimizers, cached))
    # The closed-orbit search may decompose its own 6x6 matrix.
    assert (8, 9) not in shapes and (4, 8) not in shapes


@pytest.mark.parametrize('interrupt', [False, True])
def test_recovery_restores_last_endpoint_on_failure_or_interrupt(cleanup_problem, monkeypatch, interrupt):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    cleanup = build_cleanup(line, reference, measurement, settings)
    best = cleanup.best_state
    accepted = []
    run = measurement.run
    def fail_after_first(**kwargs):
        if accepted:
            assert kwargs['co_guess'] is accepted[0].particle_on_co
            line['trim_h0'] = 999.
            if interrupt:
                raise KeyboardInterrupt
            raise ValueError('No closed orbit')
        measured = run(**kwargs)
        accepted.append(measured)
        return measured
    monkeypatch.setattr(measurement, 'run', fail_after_first)
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            cleanup.correction.correct(orbit_reading=orbit, corrector_strength_weight=1.)
    else:
        result = cleanup.correction.correct(orbit_reading=orbit, corrector_strength_weight=1.)
        assert result.report['ready']
        assert result.report['stop_reason'] == 'no_acceptable_step'
        assert len(result.report['trials']) == 9
        assert result.orbit_reading is accepted[0]
    np.testing.assert_array_equal(line.get(cleanup.correction.knob_names),
                                  [accepted[0][k] for k in cleanup.correction.knob_names])
    assert cleanup.best_state is best


@pytest.mark.parametrize('require_ready', [False, True])
def test_failed_recovery_reports_not_ready_and_retains_input(cleanup_problem, monkeypatch, require_ready):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    cleanup = build_cleanup(line, reference, measurement, settings)
    line['dx'] = 200e-6
    current = measurement.run()
    def fail(**kwargs):
        raise ValueError('No closed orbit')
    monkeypatch.setattr(measurement, 'run', fail)
    if require_ready:
        with pytest.raises(ValueError, match='outside the BPM bounds'):
            cleanup.correction.correct(orbit_reading=current, corrector_strength_weight=100., require_ready=True)
    else:
        result = cleanup.correction.correct(orbit_reading=current, corrector_strength_weight=100.)
        assert not result.report['ready']
        assert result.orbit_reading is current
    np.testing.assert_array_equal(line.get(cleanup.correction.knob_names),
                                  [current[k] for k in cleanup.correction.knob_names])


def test_failed_search_backtracks_from_baseline_with_accepted_guess(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, opts, settings = cleanup_problem
    cleanup = build_cleanup(line, reference, measurement, settings)
    baseline = module.OrbitState(orbit_reading=orbit, optimizers=cleanup.correction.optimizers,
                                 settings=settings, source={})
    run = measurement.run
    calls = []
    def fail_first(**kwargs):
        calls.append(line.get(['trim_h0','trim_h_duplicate']))
        assert kwargs['co_guess'] is orbit.particle_on_co
        if len(calls) == 1:
            raise ValueError('Closed orbit search failed')
        return run(**kwargs)
    monkeypatch.setattr(measurement, 'run', fail_first)
    stage = cleanup.correction.correct(orbit_reading=orbit, corrector_strength_weight=1., max_iterations=1).report
    trials = stage['trials']
    candidate = cleanup.current_state
    assert candidate is not baseline and len(trials) == 2
    assert trials[0]['error'] == 'Closed orbit search failed'
    assert trials[1]['accepted'] and trials[1]['gain'] == .5
    np.testing.assert_allclose(calls[1], [5e-5,-5e-5], atol=1e-13)


def test_exhausted_backtracking_restores_every_trim(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, opts, settings = cleanup_problem
    cleanup = build_cleanup(line, reference, measurement, settings)
    baseline = module.OrbitState(orbit_reading=orbit, optimizers=cleanup.correction.optimizers,
                                 settings=settings, source={})
    def fail(**kwargs):
        raise ValueError('No closed orbit')
    monkeypatch.setattr(measurement, 'run', fail)
    stage = cleanup.correction.correct(orbit_reading=orbit, corrector_strength_weight=1., max_iterations=1).report
    trials = stage['trials']
    candidate = cleanup.current_state
    assert candidate.orbit_reading is baseline.orbit_reading and len(trials) == 8
    assert [t['gain'] for t in trials] == [2.**-i for i in range(8)]
    np.testing.assert_array_equal(line.get(opts[0].knob_names), baseline.strengths_x)
    np.testing.assert_array_equal(line.get(opts[1].knob_names), baseline.strengths_y)


def test_small_orbit_change_stops_gain_scan_without_report(cleanup_problem, monkeypatch):
    module, line, _, measurement, orbit, opts, settings = cleanup_problem
    correction = module.OrbitCorrection(line, optimizers=opts, measurement=measurement, settings=settings)
    correction.retain(correction.state_from_orbit(orbit))
    monkeypatch.setattr(correction, 'measure', lambda: correction.state_from_orbit(orbit))
    assert correction.report is None
    accepted, trials = correction.scan_gains(np.zeros(len(correction.knobs)), gains=(1., .5))
    assert not accepted and len(trials) == 1
    assert correction.scan_stop_reason == 'small_objective_change'
    trial, = trials
    assert not trial['accepted'] and trial['small_change'] and trial['error'] is None
    assert trial['objective'] == correction.retained_objective
    assert trial['metrics'] == correction.retained_metrics


def test_global_readiness_includes_bpms_outside_a_plane_fit(cleanup_problem):
    from fccee_tuning.corrections.orbit_tune_feedback import GlobalOrbitTuneFeedback

    module, line, _, measurement, orbit, opts, settings = cleanup_problem
    correction = module.OrbitCorrection(line, optimizers=opts, measurement=measurement, settings=settings)
    feedback = GlobalOrbitTuneFeedback(measurement, orbit_correction=correction,
                                       orbit_corrector_strength_weight=1.)
    # The vertical optimizer uses only even-numbered BPMs.
    orbit.by[orbit.rows.indices['bpm1']] = 3e-3
    state = correction.state_from_orbit(orbit)
    assert state.ready and state.target_met
    assert state.metrics['y']['bpm_max'] < settings.target_bpm_rms
    assert not feedback.orbit_ready(orbit)


def test_peak_bound_uses_bpm_readings_and_is_independent_of_rms(cleanup_problem):
    module, _, _, _, _, _, settings = cleanup_problem
    opts = [SimpleNamespace(plane=p, monitor_indices=np.arange(1000), knob_names=[p+'trim'],
                            bpm_weights=1/settings.bpm_scale, kick_scales=settings.kick_scale) for p in 'xy']
    orbit = xt.Table(dict(name=np.array([f'b{i}' for i in range(1000)]),
        bx=np.r_[2.1e-3,np.zeros(999)], by=np.zeros(1000), xtrim=0., ytrim=0., uncertainty=dict(bx=0., by=0.)),
        col_names=['name','bx','by'])
    candidate = module.OrbitState(orbit_reading=orbit, optimizers=opts, settings=settings, source={})
    assert candidate.metrics['x']['bpm_rms'] < settings.max_bpm_rms
    assert not candidate.ready
    orbit.bx[0] = 2e-3
    assert module.OrbitState(orbit_reading=orbit, optimizers=opts, settings=settings, source={}).ready
    orbit.bx[:] = 100e-6
    assert module.OrbitState(orbit_reading=orbit, optimizers=opts, settings=settings, source={}).ready
    orbit.bx[:] = 101e-6
    assert not module.OrbitState(orbit_reading=orbit, optimizers=opts, settings=settings, source={}).ready


def test_one_plane_may_worsen_when_objective_decreases(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, opts, settings = cleanup_problem
    orbit.bx[:], orbit.by[:] = 20e-6,20e-6
    cleanup = build_cleanup(line, reference, measurement, settings)
    baseline = module.OrbitState(orbit_reading=orbit, optimizers=cleanup.correction.optimizers,
                                 settings=settings, source={})
    run = measurement.run
    def trial(**kwargs):
        candidate = run(**kwargs)
        candidate.bx[:], candidate.by[:] = 10e-6, 30e-6
        return candidate
    monkeypatch.setattr(measurement,'run',trial)
    stage = cleanup.correction.correct(orbit_reading=orbit, corrector_strength_weight=1., max_iterations=1).report
    trials = stage['trials']
    candidate = cleanup.current_state
    assert candidate is not baseline and trials[-1]['accepted']
    assert candidate.metrics['y']['bpm_rms'] > baseline.metrics['y']['bpm_rms']
    assert trials[-1]['objective_after'] < trials[-1]['objective_before']


def test_weight_bracket_uses_stage_endpoints(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    cleanup = build_cleanup(line, reference, measurement, settings)
    seen = []
    def stage(orbit_reading, corrector_strength_weight, **kwargs):
        seen.append(corrector_strength_weight)
        cleanup.correction.retain(copy(cleanup.best_state))
        cleanup.current_state.target_met = corrector_strength_weight <= .1
        return SimpleNamespace(report=dict(
            corrector_strength_weight=corrector_strength_weight, iterations_attempted=1,
            trials=[], endpoint_target_met=cleanup.current_state.target_met))
    monkeypatch.setattr(cleanup.correction, 'correct', stage)
    result = cleanup.run(orbit_reading=orbit)
    np.testing.assert_allclose(seen, [.001,.01,.1,1.,10**-.5,10**-.75,10**-.875,10**-.9375])
    assert result.report['stop_reason'] == 'weight_bracket_converged'
    assert result.report['iterations_attempted'] == 8


@pytest.mark.parametrize('budget,reason,count', [(3,'weight_budget',3),(12,'iteration_budget',6)])
def test_search_budgets(cleanup_problem,monkeypatch,budget,reason,count):
    module,line,reference,measurement,orbit,_,settings=cleanup_problem
    settings.max_weight_trials=budget
    cleanup = build_cleanup(line, reference, measurement, settings)
    def stage(orbit_reading, corrector_strength_weight, **kwargs):
        cleanup.correction.retain(copy(cleanup.best_state))
        cleanup.current_state.target_met = True
        return SimpleNamespace(report=dict(corrector_strength_weight=corrector_strength_weight,
                    iterations_attempted=kwargs['max_iterations'], trials=[]))
    monkeypatch.setattr(cleanup.correction, 'correct', stage)
    result = cleanup.run(orbit_reading=orbit)
    assert len(result.report['history'])==count
    assert result.report['stop_reason']==reason
    assert result.report['iterations_attempted']==15*count


def test_best_intermediate_state_survives_interruption(cleanup_problem,monkeypatch):
    module,line,reference,measurement,orbit,_,settings=cleanup_problem
    cleanup = build_cleanup(line, reference, measurement, settings)
    retained_strengths = []
    run = measurement.run
    def interrupt_second_measurement(**kwargs):
        if retained_strengths:
            line['trim_h0'] = 999.
            raise KeyboardInterrupt
        retained_strengths.append(line.get(cleanup.correction.knob_names))
        return run(**kwargs)
    monkeypatch.setattr(measurement, 'run', interrupt_second_measurement)
    with pytest.raises(KeyboardInterrupt):
        cleanup.run(orbit_reading=orbit)
    assert cleanup.best_state is not cleanup.initial_state
    np.testing.assert_array_equal(line.get(cleanup.correction.knob_names), retained_strengths[0])


@pytest.mark.parametrize('require_ready', [False, True])
def test_no_usable_state_retains_input_and_reports_not_ready(cleanup_problem, monkeypatch, require_ready):
    module,line,reference,measurement,orbit,_,settings=cleanup_problem
    orbit.bx[:]=200e-6
    def fail(*args,**kwargs):
        raise ValueError('No closed orbit')
    cleanup = build_cleanup(line, reference, measurement, settings)
    monkeypatch.setattr(measurement,'run',fail)
    before=line.get(measurement.knob_names)
    if require_ready:
        with pytest.raises(ValueError, match='did not reach the BPM bounds'):
            cleanup.run(orbit_reading=orbit, require_ready=True)
    else:
        result = cleanup.run(orbit_reading=orbit)
        assert result.report['status'] == 'not_ready'
        assert not result.report['target_met']
        assert result.report['selected_state']['stage'] == 'input'
        assert len(result.report['history']) == 1
    np.testing.assert_array_equal(line.get(measurement.knob_names),before)


@pytest.mark.parametrize('search_weights', [False, True])
def test_require_ready_allows_missed_preferred_target(cleanup_problem, monkeypatch, search_weights):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    orbit.bx[:] = 75e-6  # Within the 100 um bounds, above the preferred 50 um target.
    cleanup = build_cleanup(line, reference, measurement, settings)
    def fail(**kwargs):
        raise ValueError('No closed orbit')
    monkeypatch.setattr(measurement, 'run', fail)
    before = line.get(cleanup.correction.knob_names)
    if search_weights:
        result = cleanup.run(orbit_reading=orbit, require_ready=True)
        assert result.ready and not result.report['target_met']
    else:
        result = cleanup.correction.correct(orbit_reading=orbit, corrector_strength_weight=100., require_ready=True)
        assert result.report['ready'] and not result.report['endpoint_target_met']
    np.testing.assert_array_equal(line.get(cleanup.correction.knob_names), before)


@pytest.mark.parametrize('script_name', ['101_correct.py', '101b_correct_error_ramp.py'])
def test_script_handoff_to_commissioning_workflow(orbit_problem, monkeypatch, tmp_path, script_name):
    _, line, _, _ = orbit_problem
    line['on_orbit_corr'] = 1.
    line.metadata['correction_knobs']['switches'] = dict(
        errors='on_errors', orbit='on_orbit_corr', nonlinear='on_nonlinear', tunes='on_tune_corr')
    line.vars.update(on_tune_corr=1., tune_x=0., tune_y=0.)
    line.metadata['correction_knobs']['tunes'] = dict(knobs=['tune_x', 'tune_y'])
    for plane, field in [('x', 'knl'), ('y', 'ksl')]:
        for name in line.metadata['correction_knobs']['orbit'][plane]['correctors']:
            getattr(line.ref[name], field)[0] *= line.ref['on_orbit_corr']
    line.metadata['commissioning'] = dict(stage='prepared')
    prepared = tmp_path / 'prepared.json'
    line.to_json(prepared)
    root = Path(__file__).resolve().parents[1]
    squeeze = script_name == '101_correct.py'
    reference_dir = tmp_path/'experiments/minimal_reference' if squeeze else tmp_path/'large_beta_optics'
    optics_dir = reference_dir / 'optics'
    optics_dir.mkdir(parents=True)
    (optics_dir / 'high_beta.json').write_text('{"betx_ipa": 0.45}')
    (optics_dir / 'nominal.json').write_text('{"betx_ipa": 0.09}')
    (optics_dir / 'scan_summary.json').write_text(
        '{"high_beta.json": {"beta_factor": 5.0}, "nominal.json": {"beta_factor": 1.0}}')

    def execute(input_file):
        name = script_name
        source = (root / name).read_text()
        source = source.replace("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(tmp_path)!r})")
        source = source.replace(next(row for row in source.splitlines() if row.startswith('INPUT = ')),
                                f"INPUT = Path({str(input_file)!r})")
        source = source.replace('SECTION_LENGTH = 2000.', 'SECTION_LENGTH = 7.')
        source = source.replace('BOUNDARY_WINDOW = 2000.', 'BOUNDARY_WINDOW = 7.')
        script = tmp_path / name
        script.write_text(source)
        return runpy.run_path(str(script))

    cache_dir = reference_dir/'global_responses_5d'
    cache_dir.mkdir(parents=True)
    (cache_dir / 'points.json').write_text(json.dumps([
        dict(beta_star_scale=5., directory='high_beta'),
        dict(beta_star_scale=1., directory='nominal')]))
    calls = []
    class Workflow:
        def __init__(self, current_line, **kwargs):
            self.combined_correction = SimpleNamespace()
            self.line = current_line
            calls.append(kwargs)
        def run(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(twiss=None, beta_star_scale=1., report=dict(status='completed'))
    monkeypatch.setattr(importlib.import_module('fccee_tuning.commissioning.error_ramp_workflow'),
                        'ErrorRampWorkflow', Workflow)

    monkeypatch.setattr(importlib.import_module('fccee_tuning.machine.machine_preparation'),
                        'prepare_machine', lambda input_file, **kwargs: xt.load(input_file))
    if squeeze:
        # Exercise real threading/closure and export. Stub only the fits missing
        # from the toy ring and provide its saved initial optics.
        for name in ('coupling', 'optics', 'chromaticity'):
            line.metadata['correction_knobs'][name] = dict(knobs=[])
        line.to_json(prepared)
        runner = importlib.import_module('fccee_tuning.commissioning.commissioning_run')
        from fccee_tuning.responses.response_cache import OpticsResponseCache
        def load_references(self, *args):
            self.lattice_digest = 'test'
            self.references = {5.: line.twiss4d(chrom=False)}
        ip_reference = SimpleNamespace(twiss=line.get_table())
        monkeypatch.setattr(runner, 'load_ip_references', lambda *_: (ip_reference, {}, {}))
        monkeypatch.setattr(runner, 'load_chromatic_optics_references', lambda *_: ())
        monkeypatch.setattr(runner, 'apply_fixed_taper', lambda line, *a: line.build_tracker())
        monkeypatch.setattr(OpticsResponseCache, 'load_references', load_references)
        class TestWorkflow(runner.CommissioningWorkflow):
            def __init__(self, current_line, **kwargs):
                calls.append(kwargs)
                super().__init__(current_line, **kwargs)

            def initial_correction(self, co_guess):
                calls.append(dict(beta_star_scale=self.beta_star_scale, co_guess=co_guess))

            def squeeze(self):
                self.beta_star_scale = 1.

            def polish(self):
                self.report['status'] = 'completed'
                self.accepted_metrics = {}

            # This toy ring has no interaction regions. test_joint_101 covers the IP stages.
            def prepare_ip(self):
                pass

            def correct_waist(self):
                pass

            def correct_chromatic_dy_and_coupling(self):
                self.ip_report.update(status='completed')

            def correct_chromatic_optics(self):
                pass

        monkeypatch.setattr(runner, 'CommissioningWorkflow', TestWorkflow)
        monkeypatch.setattr(runner, 'prepare_machine', lambda input_file, **kwargs: xt.load(input_file))
    first = execute(prepared)
    assert first['workflow'].line is first['line']
    assert 'orbit_measurement' not in calls[0] and 'orbit_measurement' not in first
    assert calls[0]['settings'] is first['settings']
    assert calls[0]['settings'].max_iterations == 10
    assert calls[0]['settings'].orbit.corrector_strength_weight == 1e-3
    assert calls[0]['settings'].coupling.gains == tuple(2.**-i for i in range(1, 10))
    if squeeze:
        assert calls[0]['optics_scan'] is first['optics_scan']
        assert calls[0]['response_cache'] is first['response_cache']
        assert calls[0]['settings'].initial_max_iterations == 40
        assert first['line']['betx_ipa'] == .45
        assert calls[1] == dict(beta_star_scale=5., co_guess=None)
        assert 'threading_result' in first and 'closure_result' in first
    else:
        assert first['line']['betx_ipa'] == .09
        assert calls[1] == dict(initial_increment=.0125, min_increment=1e-5, max_increment=.1)
    assert first['output'].name == ('final_machine.json.gz' if squeeze else 'final_machine.json')
    assert first['output'].exists()


@pytest.mark.parametrize('factor,tolerance,within_bounds,expected_stop,trial_count', [
    (.9999, 1e-3, True, 'small_objective_change', 1),
    (1.0001, 1e-3, True, 'small_objective_change', 1),
    (.5, 1e-3, True, 'iteration_limit', 1),
    (2., 1e-3, True, 'no_acceptable_step', 8),
    (1.0001, 1e-3, False, 'no_acceptable_step', 8),
    (1.0001, 1e-6, True, 'no_acceptable_step', 8),
])
def test_relative_stop_preserves_bounds_and_rollback(cleanup_problem, monkeypatch,
        factor, tolerance, within_bounds, expected_stop, trial_count):
    module, line, reference, measurement, _, _, settings = cleanup_problem
    line.set(measurement.knob_names, np.zeros(len(measurement.knob_names)))
    line['dx'] = 20e-6
    settings.relative_tolerance = tolerance
    if not within_bounds:
        settings.target_bpm_rms = settings.max_bpm_rms = 20e-6
    cleanup = build_cleanup(line, reference, measurement, settings)
    initial = measurement.run()
    run = measurement.run
    def trial(**kwargs):
        candidate = run(**kwargs)
        # Controlled tiny/large changes in the readout, with actual trim readbacks.
        candidate.bx[:] = initial.bx * factor
        candidate.by[:] = initial.by * factor
        return candidate
    monkeypatch.setattr(measurement, 'run', trial)
    result = cleanup.correction.correct(orbit_reading=initial,
        corrector_strength_weight=.001, max_iterations=1)
    assert result.report['stop_reason'] == expected_stop
    assert len(result.report['trials']) == trial_count
    if factor > 1.:
        assert result.orbit_reading is initial
        assert not any(t['accepted'] for t in result.report['trials'])
    else:
        assert result.report['trials'][0]['accepted']
        assert result.orbit_reading is not initial
    np.testing.assert_array_equal(line.get(cleanup.correction.knob_names),
                                  [result.orbit_reading[k] for k in cleanup.correction.knob_names])


@pytest.mark.parametrize('bound', ['rms', 'peak'])
@pytest.mark.parametrize('iterations', [1, 2])
def test_cleanup_can_approach_bounds_over_multiple_iterations(cleanup_problem, monkeypatch, bound, iterations):
    module, line, reference, measurement, _, _, settings = cleanup_problem
    line.set(measurement.knob_names, np.zeros(len(measurement.knob_names)))
    if bound == 'peak':
        settings.max_bpm_rms = 1e-3
        settings.max_bpm_abs = 100e-6
    cleanup = build_cleanup(line, reference, measurement, settings)
    initial = measurement.run()
    initial.bx[:], initial.by[:] = 200e-6, 0.
    run = measurement.run
    readings = iter([150e-6, 75e-6])

    def trial(**kwargs):
        measured = run(**kwargs)
        measured.bx[:], measured.by[:] = next(readings), 0.
        return measured

    monkeypatch.setattr(measurement, 'run', trial)
    if iterations == 1:
        with pytest.raises(ValueError, match='outside the BPM bounds'):
            cleanup.correction.correct(orbit_reading=initial,
                corrector_strength_weight=1e-12, max_iterations=iterations, require_ready=True)
        assert not cleanup.current_state.ready
        np.testing.assert_allclose(cleanup.current_state.orbit_reading.bx, 150e-6)
    else:
        result = cleanup.correction.correct(orbit_reading=initial,
            corrector_strength_weight=1e-12, max_iterations=iterations, require_ready=True)
        assert result.report['ready']
        assert [t['accepted'] for t in result.report['trials']] == [True, True]
        assert [t['within_bounds'] for t in result.report['trials']] == [False, True]
        np.testing.assert_allclose(result.orbit_reading.bx, 75e-6)


@pytest.mark.parametrize('initial_rms', [75e-6, 200e-6])
def test_objective_improvement_cannot_worsen_bound_violation(cleanup_problem, monkeypatch, initial_rms):
    module, line, reference, measurement, _, _, settings = cleanup_problem
    line.set(measurement.knob_names, np.zeros(len(measurement.knob_names)))
    settings.max_bpm_abs = 100e-6
    cleanup = build_cleanup(line, reference, measurement, settings)
    initial = measurement.run()
    initial.bx[:], initial.by[:] = initial_rms, 0.
    run = measurement.run

    def trial(**kwargs):
        measured = run(**kwargs)
        measured.bx[:], measured.by[:] = 0., 0.
        measured.bx[0] = 2 * initial_rms  # Lower RMS/objective, but a worse peak violation.
        return measured

    monkeypatch.setattr(measurement, 'run', trial)
    result = cleanup.correction.correct(orbit_reading=initial,
        corrector_strength_weight=1e-12, max_iterations=1)
    assert result.orbit_reading is initial
    assert result.report['stop_reason'] == 'no_acceptable_step'
    assert all(t['objective_after'] < t['objective_before'] for t in result.report['trials'])
    assert not any(t['accepted'] for t in result.report['trials'])
