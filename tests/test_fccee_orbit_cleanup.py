"""Specification-level checks for spectral cleanup, bounds, search and restart."""
from copy import copy
import importlib
import runpy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt

from test_fccee_orbit import orbit_problem


@pytest.fixture
def cleanup_problem(orbit_problem):
    _, line, reference, measurement = orbit_problem
    module = importlib.import_module('orbit_cleanup')
    settings = copy(module.DEFAULT_ORBIT_CLEANUP_SETTINGS)
    line['trim_h0'], line['trim_h_duplicate'] = 1e-4, -1e-4
    orbit = measurement.run()
    opts = module._build_optimizers(line, reference, measurement, orbit, settings)
    return module, line, reference, measurement, orbit, opts, settings


def test_spectral_solution_matches_augmented_system_across_weights(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, opts, settings = cleanup_problem
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
    initial = cleanup.initial_state
    calls = []
    svd = np.linalg.svd
    def counted(*args, **kwargs):
        calls.append(args[0].shape)
        return svd(*args, **kwargs)
    monkeypatch.setattr(np.linalg, 'svd', counted)
    measured_strengths = []
    run = measurement.run
    def record_trial(**kwargs):
        measured_strengths.append(line.get(cleanup.knob_names))
        return run(**kwargs)
    monkeypatch.setattr(measurement, 'run', record_trial)

    for weight in (.001, .01, .1, 1., 10., 100.):
        expected = []
        for opt in cleanup.optimizers:
            theta = np.array([orbit[name] for name in opt.knob_names])
            residual = orbit['b'+opt.plane][opt.monitor_indices]/settings.bpm_scale
            a = opt.response.matrix * settings.kick_scale/settings.bpm_scale
            # Independent solve for the total strength, including the null space.
            augmented = np.vstack([a, np.sqrt(weight)*np.eye(len(theta))])
            rhs = np.r_[a@(theta/settings.kick_scale)-residual, np.zeros(len(theta))]
            expected.extend(settings.kick_scale*np.linalg.lstsq(augmented, rhs, rcond=None)[0])
        cleanup.best_state = initial
        measured_strengths.clear()
        cleanup.correct_orbit_at_fixed_weight(
            initial.orbit, weight, stage_index=0, max_iterations=1, select_best=True)
        np.testing.assert_allclose(measured_strengths[0], expected, atol=1e-13)
    assert len(calls) == 2


def test_cleanup_search_reuses_svd_and_removes_null_kicks(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    shapes = []
    svd = np.linalg.svd
    def counted(*args, **kwargs):
        shapes.append(args[0].shape)
        return svd(*args, **kwargs)
    monkeypatch.setattr(np.linalg, 'svd', counted)
    result = module.OrbitCleanup(line, reference, measurement=measurement,
                                       orbit=orbit, log=lambda *a: None).run()
    assert result.report['ready_for_optics'] and result.report['target_met']
    assert [s['corrector_strength_weight'] for s in result.report['history']] == [.001,.01,.1,1.,10.,100.]
    assert shapes.count((8,9)) == shapes.count((4,8)) == 1
    assert result.report['total_trim_squared'] < 1e-22
    assert line['on_errors'] == line['on_nonlinear'] == 1.
    np.testing.assert_allclose(line.get(['trim_h0','trim_h_duplicate']), 0., atol=1e-13)
    assert result.orbit.particle_on_co is not None


def test_recovery_uses_current_orbit_and_keeps_endpoint_below_target(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
    best = cleanup.best_state
    cached = [opt.response.svd for opt in cleanup.optimizers]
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
        line.set(cleanup.knob_names, np.zeros(len(cleanup.knob_names)))
        line['dx'] = offset
        current = measurement.run()
        expected = []
        for opt in cleanup.optimizers:
            a = opt.response.matrix * settings.kick_scale / settings.bpm_scale
            residual = current['b' + opt.plane][opt.monitor_indices] / settings.bpm_scale
            augmented = np.vstack([a, np.sqrt(.001) * np.eye(a.shape[1])])
            rhs = np.r_[-residual, np.zeros(a.shape[1])]
            expected.extend(settings.kick_scale * np.linalg.lstsq(augmented, rhs, rcond=None)[0])
        result = cleanup.correct_orbit_at_fixed_weight(current, .001, max_iterations=1)
        assert result.report['ready'] and result.report['trials'][0]['accepted']
        assert result.report['corrector_strength_weight'] == .001
        assert result.report['metrics']['x']['bpm_rms'] < offset
        assert np.linalg.norm(line.get(cleanup.knob_names)) > 0.
        np.testing.assert_allclose(line.get(cleanup.knob_names), expected, atol=1e-13)
        np.testing.assert_array_equal(
            [result.orbit[k] for k in cleanup.knob_names], line.get(cleanup.knob_names))
    assert cleanup.best_state is best
    assert all(opt.response.svd is svd for opt, svd in zip(cleanup.optimizers, cached))
    # The closed-orbit search may decompose its own 6x6 matrix.
    assert (8, 9) not in shapes and (4, 8) not in shapes


@pytest.mark.parametrize('interrupt', [False, True])
def test_recovery_restores_last_endpoint_on_failure_or_interrupt(cleanup_problem, monkeypatch, interrupt):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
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
            cleanup.correct_orbit_at_fixed_weight(orbit, 1.)
    else:
        result = cleanup.correct_orbit_at_fixed_weight(orbit, 1.)
        assert result.report['ready']
        assert result.report['stop_reason'] == 'no_acceptable_step'
        assert len(result.report['trials']) == 9
        assert result.orbit is accepted[0]
    np.testing.assert_array_equal(line.get(cleanup.knob_names),
                                  [accepted[0][k] for k in cleanup.knob_names])
    assert cleanup.best_state is best


def test_failed_recovery_reports_not_ready_and_retains_input(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
    line['dx'] = 200e-6
    current = measurement.run()
    def fail(**kwargs):
        raise ValueError('No closed orbit')
    monkeypatch.setattr(measurement, 'run', fail)
    result = cleanup.correct_orbit_at_fixed_weight(current, 100.)
    assert not result.report['ready']
    assert result.orbit is current
    np.testing.assert_array_equal(line.get(cleanup.knob_names),
                                  [current[k] for k in cleanup.knob_names])


def test_failed_search_backtracks_from_baseline_with_accepted_guess(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, opts, settings = cleanup_problem
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
    baseline = cleanup.current_state
    run = measurement.run
    calls = []
    def fail_first(**kwargs):
        calls.append(line.get(['trim_h0','trim_h_duplicate']))
        assert kwargs['co_guess'] is orbit.particle_on_co
        if len(calls) == 1:
            raise ValueError('Closed orbit search failed')
        return run(**kwargs)
    monkeypatch.setattr(measurement, 'run', fail_first)
    stage = cleanup.correct_orbit_at_fixed_weight(orbit, 1., max_iterations=1).report
    trials = stage['trials']
    candidate = cleanup.current_state
    assert candidate is not baseline and len(trials) == 2
    assert trials[0]['error'] == 'Closed orbit search failed'
    assert trials[1]['accepted'] and trials[1]['gain'] == .5
    np.testing.assert_allclose(calls[1], [5e-5,-5e-5], atol=1e-13)


def test_exhausted_backtracking_restores_every_trim(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, opts, settings = cleanup_problem
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
    baseline = cleanup.current_state
    def fail(**kwargs):
        raise ValueError('No closed orbit')
    monkeypatch.setattr(measurement, 'run', fail)
    stage = cleanup.correct_orbit_at_fixed_weight(orbit, 1., max_iterations=1).report
    trials = stage['trials']
    candidate = cleanup.current_state
    assert candidate.orbit is baseline.orbit and len(trials) == 8
    assert [t['gain'] for t in trials] == [2.**-i for i in range(8)]
    np.testing.assert_array_equal(line.get(opts[0].knob_names), baseline.strengths_x)
    np.testing.assert_array_equal(line.get(opts[1].knob_names), baseline.strengths_y)


def test_peak_bound_uses_bpm_readings_and_is_independent_of_rms(cleanup_problem):
    module, _, _, _, _, _, settings = cleanup_problem
    opts = [SimpleNamespace(plane=p, monitor_indices=np.arange(1000), knob_names=[p+'trim']) for p in 'xy']
    orbit = xt.Table(dict(name=np.array([f'b{i}' for i in range(1000)]),
        bx=np.r_[2.1e-3,np.zeros(999)], by=np.zeros(1000), xtrim=0., ytrim=0.),
        col_names=['name','bx','by'])
    candidate = module.OrbitState(orbit=orbit, optimizers=opts, settings=settings, source={})
    assert candidate.metrics['x']['bpm_rms'] < settings.max_bpm_rms
    assert not candidate.ready
    orbit.bx[0] = 2e-3
    assert module.OrbitState(orbit=orbit, optimizers=opts, settings=settings, source={}).ready
    orbit.bx[:] = 100e-6
    assert module.OrbitState(orbit=orbit, optimizers=opts, settings=settings, source={}).ready
    orbit.bx[:] = 101e-6
    assert not module.OrbitState(orbit=orbit, optimizers=opts, settings=settings, source={}).ready


def test_one_plane_may_worsen_when_objective_decreases(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, opts, settings = cleanup_problem
    orbit.bx[:], orbit.by[:] = 20e-6,20e-6
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
    baseline = cleanup.current_state
    def trial(**kwargs):
        data = dict(name=orbit.name.copy(), bx=np.full(len(orbit),10e-6),
                    by=np.full(len(orbit),30e-6), particle_on_co=orbit.particle_on_co)
        data.update({k:float(line[k]) for opt in opts for k in opt.knob_names})
        return xt.Table(data,col_names=['name','bx','by'])
    monkeypatch.setattr(measurement,'run',trial)
    stage = cleanup.correct_orbit_at_fixed_weight(orbit, 1., max_iterations=1).report
    trials = stage['trials']
    candidate = cleanup.current_state
    assert candidate is not baseline and trials[-1]['accepted']
    assert candidate.metrics['y']['bpm_rms'] > baseline.metrics['y']['bpm_rms']
    assert trials[-1]['objective_after'] < trials[-1]['objective_before']


def test_weight_bracket_uses_stage_endpoints(cleanup_problem, monkeypatch):
    module, line, reference, measurement, orbit, _, settings = cleanup_problem
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
    seen = []
    def stage(orbit, corrector_strength_weight, **kwargs):
        seen.append(corrector_strength_weight)
        cleanup.current_state = copy(cleanup.best_state)
        cleanup.current_state.target_met = corrector_strength_weight <= .1
        return SimpleNamespace(report=dict(
            corrector_strength_weight=corrector_strength_weight, iterations_attempted=1,
            trials=[], endpoint_target_met=cleanup.current_state.target_met))
    monkeypatch.setattr(cleanup, 'correct_orbit_at_fixed_weight', stage)
    result = cleanup.run()
    np.testing.assert_allclose(seen, [.001,.01,.1,1.,10**-.5,10**-.75,10**-.875,10**-.9375])
    assert result.report['stop_reason'] == 'weight_bracket_converged'
    assert result.report['iterations_attempted'] == 8


@pytest.mark.parametrize('budget,reason,count', [(3,'weight_budget',3),(12,'iteration_budget',6)])
def test_search_budgets(cleanup_problem,monkeypatch,budget,reason,count):
    module,line,reference,measurement,orbit,_,settings=cleanup_problem
    settings.max_weight_trials=budget
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
    def stage(orbit, corrector_strength_weight, **kwargs):
        cleanup.current_state = copy(cleanup.best_state)
        cleanup.current_state.target_met = True
        return SimpleNamespace(report=dict(corrector_strength_weight=corrector_strength_weight,
                    iterations_attempted=kwargs['max_iterations'], trials=[]))
    monkeypatch.setattr(cleanup, 'correct_orbit_at_fixed_weight', stage)
    result = cleanup.run()
    assert len(result.report['history'])==count
    assert result.report['stop_reason']==reason
    assert result.report['iterations_attempted']==15*count


def test_best_intermediate_state_survives_interruption(cleanup_problem,monkeypatch):
    module,line,reference,measurement,orbit,_,settings=cleanup_problem
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
    retained_strengths = []
    run = measurement.run
    def interrupt_second_measurement(**kwargs):
        if retained_strengths:
            line['trim_h0'] = 999.
            raise KeyboardInterrupt
        retained_strengths.append(line.get(cleanup.knob_names))
        return run(**kwargs)
    monkeypatch.setattr(measurement, 'run', interrupt_second_measurement)
    with pytest.raises(KeyboardInterrupt):
        cleanup.run()
    assert cleanup.best_state is not cleanup.initial_state
    np.testing.assert_array_equal(line.get(cleanup.knob_names), retained_strengths[0])


def test_no_usable_state_retains_input_and_reports_not_ready(cleanup_problem,monkeypatch):
    module,line,reference,measurement,orbit,_,settings=cleanup_problem
    orbit.bx[:]=200e-6
    def fail(*args,**kwargs):
        raise ValueError('No closed orbit')
    cleanup = module.OrbitCleanup(line, reference, measurement=measurement, orbit=orbit,
                                  settings=settings, log=lambda *a: None)
    monkeypatch.setattr(measurement,'run',fail)
    before=line.get(measurement.knob_names)
    result=cleanup.run()
    assert result.report['status']=='not_ready'
    assert not result.report['target_met']
    assert result.report['selected_state']['stage']=='input'
    assert len(result.report['history'])==1
    np.testing.assert_array_equal(line.get(measurement.knob_names),before)


def test_script_handoff_and_full_twiss_failure(orbit_problem, monkeypatch, tmp_path):
    _, line, _, _ = orbit_problem
    line['on_orbit_corr'] = 1.
    line.metadata['correction_knobs']['switches'] = dict(
        errors='on_errors', orbit='on_orbit_corr', nonlinear='on_nonlinear', tunes='on_tune_corr')
    line.vars.update(on_tune_corr=1., tune_x=0., tune_y=0.)
    line.metadata['correction_knobs']['tunes'] = dict(knobs=['tune_x', 'tune_y'])
    for plane, field in [('x', 'knl'), ('y', 'ksl')]:
        for name in line.metadata['correction_knobs']['orbit'][plane]['correctors']:
            getattr(line.ref[name], field)[0] *= line.ref['on_orbit_corr']
    prepared = tmp_path / 'prepared.json'
    line.to_json(prepared)
    root = Path(__file__).resolve().parents[1]

    def execute(name, input_file):
        source = (root / name).read_text()
        source = source.replace("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(tmp_path)!r})")
        source = source.replace(next(row for row in source.splitlines() if row.startswith('INPUT = ')),
                                f"INPUT = Path({str(input_file)!r})")
        source = source.replace("OUTPUT_DIR = HERE / 'experiments' / 'commissioning'",
                                "OUTPUT_DIR = HERE / 'run'")
        source = source.replace('SHOW_PLOTS = True', 'SHOW_PLOTS = False')
        source = source.replace('SECTION_LENGTH = 2000.', 'SECTION_LENGTH = 7.')
        source = source.replace('BOUNDARY_WINDOW = 2000.', 'BOUNDARY_WINDOW = 7.')
        source = source.replace('ORBIT_SETTINGS = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS)',
            'ORBIT_SETTINGS = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS)\nORBIT_SETTINGS.max_weight_trials = 2')
        script = tmp_path / name
        script.write_text(source)
        return runpy.run_path(str(script))

    first = execute('101_correct.py', prepared)
    checkpoint = tmp_path / 'run/threading/threaded.json'
    assert checkpoint.exists() and (checkpoint.parent / 'orbit_guess.json').exists()
    assert first['report']['closed_orbit_valid']
    assert 'orbit_cleanup' not in first

    def unexpected(*args, **kwargs):
        pytest.fail('102 must start at the threading checkpoint without threading again')
    threading = importlib.import_module('corr_threading')
    monkeypatch.setattr(threading, 'thread_trajectory', unexpected)
    monkeypatch.setattr(threading, 'close_trajectory', unexpected)
    coupling = SimpleNamespace(response=SimpleNamespace(svd=object()))
    monkeypatch.setattr(importlib.import_module('corr_coupling'),
                        'build_coupling_corr_optimizer', lambda **kwargs: coupling)
    monkeypatch.setattr(importlib.import_module('corr_optics'),
                        'PhaseOpticsMeasurement', lambda **kwargs: object())
    monkeypatch.setattr(importlib.import_module('corr_optics'),
                        'build_phase_optics_corr_optimizer', lambda **kwargs: coupling)
    monkeypatch.setattr(importlib.import_module('corr_tune'),
                        'build_tune_corr_optimizer', lambda **kwargs: coupling)
    def no_stable_twiss(**kwargs):
        assert kwargs['tune_step'] == .05
        return SimpleNamespace(twiss=None, report=dict(status='no_stable_point'))
    monkeypatch.setattr(importlib.import_module('commissioning_workflow'),
        'CommissioningCorrection', lambda *args, **kwargs: SimpleNamespace(
            tune_correction=SimpleNamespace(find_stable_twiss=no_stable_twiss)))
    with pytest.raises(RuntimeError, match='No stable full Twiss'):
        execute('102_correct_coupling.py', checkpoint)
    assert checkpoint.exists()
    assert (tmp_path / 'run/orbit_cleanup/orbit_cleaned.json').exists()
    assert json.loads((tmp_path / 'run/initial_twiss.json').read_text())['status'] == 'no_stable_point'
    assert not (tmp_path / 'run/correction/corrected.json').exists()
