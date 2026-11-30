"""Fixed-strength trial acceptance and rollback without changing error knobs."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
import xdeps as xd


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('correction_from_threading')

    class Line(dict):
        def set(self, values):
            self.update(values)

    line = Line(trim=0., on_errors=1., on_nonlinear=1.)
    line.metadata = {}
    initial = SimpleNamespace(value=0., particle_on_co=object())
    correction = SimpleNamespace(line=line, correction_errors=(ValueError, RuntimeError),
                                 last_accepted_twiss=initial, log=lambda *args: None)
    correction.twiss = lambda **kwargs: SimpleNamespace(
        value=line['trim'], particle_on_co=object())
    correction.prepare_orbit_baseline = module.prepare_orbit_baseline
    monkeypatch.setattr(module, 'prepare_orbit_baseline', lambda c, orbit, tw: tw)
    calls = []

    def propose(**kwargs):
        calls.append(kwargs)
        line['trim'] += 4 * kwargs['step_scale']

    optimizer = SimpleNamespace(name='test', vary=[SimpleNamespace(
        name='trim', get_value=lambda: line['trim'])], run_lstsq=propose,
        target_status=lambda **kwargs: SimpleNamespace(
            penalty=abs(kwargs['action_results'][0].value - 1.)))
    return module, correction, optimizer, initial, calls


def test_guarded_step_backtracks_without_new_response_solve(experiment):
    module, correction, optimizer, initial, calls = experiment
    tw, accepted = module.guarded_step(correction, optimizer, initial)
    assert accepted and tw.value == 1.
    assert len(calls) == 1
    assert correction.last_accepted_twiss is tw
    assert correction.line['on_errors'] == correction.line['on_nonlinear'] == 1.


@pytest.mark.parametrize('failure', [ValueError, KeyboardInterrupt])
def test_guarded_step_restores_failed_or_interrupted_trials(experiment, failure):
    module, correction, optimizer, initial, calls = experiment

    def fail(**kwargs):
        raise failure('Trial failed')

    correction.twiss = fail
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            module.guarded_step(correction, optimizer, initial, min_step=.25)
    else:
        tw, accepted = module.guarded_step(correction, optimizer, initial, min_step=.25)
        assert not accepted and tw is initial
    assert correction.line == dict(trim=0., on_errors=1., on_nonlinear=1.)
    assert correction.last_accepted_twiss is initial
    assert len(calls) == 1


@pytest.fixture
def coupling_trial(experiment, monkeypatch):
    module, correction, optimizer, initial, calls = experiment
    correction.line['orbit_trim'] = 0.
    optimizer.step_scale = .5
    optimizer.run_lstsq = lambda **kw: correction.line.set(
        {'trim': correction.line['trim'] + 2*kw['step_scale']})
    optimizer.compute_metrics = lambda tw: dict(c_minus=tw.c_minus)
    correction.optimizers = SimpleNamespace(coupling=optimizer)
    correction.reference = initial
    initial.c_minus = .02
    initial.bpm_rms, initial.bpm_max = 25e-6, 100e-6
    measured = []
    def measure(**kwargs):
        assert kwargs['chrom'] is False
        measured.append(dict(correction.line))
        return SimpleNamespace(value=correction.line['trim'], particle_on_co=object(),
                               c_minus=.001, bpm_rms=40e-6, bpm_max=100e-6,
                               qx=194.5, qy=170.7)
    correction.twiss = measure
    orbit = SimpleNamespace(plane='x', knobs=['orbit_trim'], metrics=lambda tw: dict(
        bpm_rms=tw.bpm_rms, bpm_max=tw.bpm_max))
    monkeypatch.setattr(module, 'coupling_solve_twiss', lambda ref, tw, **kw: tw)
    monkeypatch.setattr(module, 'cleanup_closed_orbit',
                        lambda line, orbit, penalties, **kw: (kw['initial_twiss'], []))
    # Atomic acceptance tests isolate recovery; endpoint measurements are tested separately.
    monkeypatch.setattr(module, 'recover_trial_orbit', lambda c, orbit, tw, event: tw)
    return module, correction, initial, [orbit], measured


@pytest.mark.parametrize('failure', ['not_ready', 'exception'])
def test_squeeze_recovery_limits_skip_direction_then_abort_trial(coupling_trial, monkeypatch, failure):
    module, correction, initial, orbits, measured = coupling_trial
    correction.orbit_recovery_budget = module.OrbitRecoveryBudget()
    calls=[]
    def cleanup(c, orbit, tw, event):
        calls.append(True)
        c.line['orbit_trim']=42.
        c.orbit_recovery_budget.record(False, event)
        if failure=='exception':
            raise RuntimeError('failed recovery')
        return None
    monkeypatch.setattr(module,'recover_trial_orbit',cleanup)
    result,changed=module.guarded_coupling_step(correction,initial,orbits)
    assert not changed and result is initial
    assert len(calls)==3
    assert correction.orbit_recovery_budget.direction_stops==1
    assert correction.line['trim']==correction.line['orbit_trim']==0.
    with pytest.raises(module.OrbitRecoveryBudgetExceeded):
        module.guarded_coupling_step(correction,initial,orbits)
    assert len(calls)==6
    assert correction.line['trim']==correction.line['orbit_trim']==0.
    assert correction.last_accepted_twiss is initial


def test_successful_recovery_resets_direction_streak(experiment):
    module,c,opt,initial,_=experiment
    budget=c.orbit_recovery_budget=module.OrbitRecoveryBudget(trial_limit=20)
    calls=[]
    def recover(tw,event):
        calls.append(True)
        success=len(calls)==3
        budget.record(success,event)
        if success:
            # Orbit recovery succeeds but the outer objective rejects this trial.
            return SimpleNamespace(value=10.)
        return None
    result,changed=module.guarded_step(c,opt,initial,recover_trial=recover,
                                      recover_before_objective=True)
    assert not changed and result is initial
    assert len(calls)==6 and budget.failures==5 and budget.successes==1
    assert c.line['trim']==0.


def test_objective_rejections_do_not_charge_recovery_budget(experiment):
    module,c,opt,initial,_=experiment
    c.orbit_recovery_budget=module.OrbitRecoveryBudget()
    c.twiss=lambda **kw: SimpleNamespace(value=10.)
    result,changed=module.guarded_step(c,opt,initial)
    assert not changed and result is initial
    assert c.orbit_recovery_budget.failures==c.orbit_recovery_budget.successes==0


def test_coupling_startup_cleans_baseline_before_direction(coupling_trial, monkeypatch):
    module, correction, initial, orbits, measured = coupling_trial
    order=[]
    def baseline(c, orbit, tw):
        order.append('baseline')
        c.line['orbit_trim'] = .1
        return tw
    def recovery(c, orbit, tw, event):
        order.append('trial')
        assert c.line['orbit_trim'] == .1
        return tw
    monkeypatch.setattr(module, 'prepare_orbit_baseline', baseline)
    monkeypatch.setattr(module, 'recover_trial_orbit', recovery)
    result = module.correct_coupling_startup(correction, orbits)
    assert result.value == 1. and order == ['baseline', 'trial']
    assert correction.coupling_startup_report['stop_reason'] == 'startup_target_met'


@pytest.mark.parametrize('failure', ['not_ready', 'worse_coupling', 'exception'])
def test_coupling_recovery_failure_backtracks_from_complete_baseline(
        coupling_trial, monkeypatch, failure):
    module, correction, initial, orbits, measured = coupling_trial
    calls = []
    def cleanup(c, orbit, trial, event):
        calls.append(True)
        assert c.line['orbit_trim'] == 0.
        c.line['orbit_trim'] = 42.
        if trial.value > .75:
            if failure == 'exception':
                raise RuntimeError('Recovery failed')
            if failure == 'not_ready':
                return None
            trial.value = -1.
        return trial
    monkeypatch.setattr(module, 'recover_trial_orbit', cleanup)
    result, accepted = module.guarded_coupling_step(correction, initial, orbits)
    assert accepted and result.value == .5
    assert len(calls) == 2
    assert [m['orbit_trim'] for m in measured] == [0., 0.]
    assert correction.line['orbit_trim'] == 42.
    assert correction.last_accepted_twiss is result
    assert correction.line['on_errors'] == correction.line['on_nonlinear'] == 1.


def test_coupling_accepts_only_post_cleanup_objective(coupling_trial, monkeypatch):
    module, c, initial, orbit, measured = coupling_trial
    c.optimizers.coupling.run_lstsq = lambda **kw: c.line.set({'trim': 3.})
    def recover(c, orbit, tw, event):
        # Raw value=3 worsens objective; recovered value=1 improves it.
        tw.value = 1.
        c.line['orbit_trim'] = .2
        return tw
    monkeypatch.setattr(module, 'recover_trial_orbit', recover)
    result, accepted = module.guarded_coupling_step(c, initial, orbit)
    assert accepted and len(measured) == 1 and result.value == 1.
    assert c.line['orbit_trim'] == .2


@pytest.mark.parametrize('interrupt', [False, True])
def test_coupling_recovery_stall_or_interrupt_restores_all_controls(coupling_trial, monkeypatch, interrupt):
    module, correction, initial, orbits, measured = coupling_trial
    def cleanup(c, orbit, tw, event):
        c.line['orbit_trim'] = 42.
        if interrupt:
            raise KeyboardInterrupt()
        return None
    monkeypatch.setattr(module, 'recover_trial_orbit', cleanup)
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            module.guarded_coupling_step(correction, initial, orbits)
    else:
        result, accepted = module.guarded_coupling_step(correction, initial, orbits)
        assert not accepted and result is initial
    assert correction.line == dict(trim=0., orbit_trim=0., on_errors=1., on_nonlinear=1.)
    assert correction.last_accepted_twiss is initial


@pytest.mark.parametrize('changed,reason,nsteps', [(False, 'stalled', 1),
                                                (True, 'iteration_limit', 10)])
def test_coupling_startup_retains_existing_stopping_policy(coupling_trial, monkeypatch, changed, reason, nsteps):
    module, correction, initial, orbits, measured = coupling_trial
    calls = []
    def step(*args):
        calls.append(True)
        return initial, changed
    monkeypatch.setattr(module, 'guarded_coupling_step', step)
    assert module.correct_coupling_startup(correction, orbits) is initial
    assert len(calls) == nsteps
    assert correction.coupling_startup_report['stop_reason'] == reason
    assert correction.last_accepted_twiss is initial


def test_reversed_direction_requires_measured_improvement(experiment):
    module, correction, optimizer, initial, calls = experiment
    optimizer.target_status = lambda **kwargs: SimpleNamespace(
        penalty=abs(kwargs['action_results'][0].value + 1.))
    tw, accepted = module.guarded_step(
        correction, optimizer, initial, min_step=.25, allow_reverse=True)
    assert accepted and tw.value == -1.
    assert len(calls) == 1
    assert correction.line['on_errors'] == correction.line['on_nonlinear'] == 1.


def test_coupling_rescaling_preserves_measured_twiss(experiment):
    module = experiment[0]
    reference = xd.Table(dict(name=np.array(['ip']), qx=.16, qy=.20,
        f1001=np.array([1e-8+2e-8j]), f1010=np.array([3e-8-4e-8j])),
        col_names=['name', 'f1001', 'f1010'])
    tw = xd.Table(dict(name=np.array(['ip']), qx=.205, qy=.134,
        f1001=np.array([.2+.3j]), f1010=np.array([.01-.02j])),
        col_names=['name', 'f1001', 'f1010'])
    originals = {field: tw[field].copy() for field in ['f1001', 'f1010']}
    out = module.coupling_solve_twiss(reference, tw)
    for field, sign in [('f1001', -1), ('f1010', 1)]:
        ratio = ((1 - np.exp(2j*np.pi*(tw.qx+sign*tw.qy))) /
                 (1 - np.exp(2j*np.pi*(reference.qx+sign*reference.qy))))
        np.testing.assert_allclose(out[field] - reference[field],
                                    (originals[field] - reference[field]) * ratio)
        np.testing.assert_array_equal(tw[field], originals[field])

    # Retargeting a squeeze does not change the resonance denominator already
    # included in the cached response matrix.
    anchor = SimpleNamespace(qx=.17, qy=.23)
    out = module.coupling_solve_twiss(reference, tw, response_reference=anchor)
    for field, sign in [('f1001', -1), ('f1010', 1)]:
        ratio = ((1 - np.exp(2j*np.pi*(tw.qx+sign*tw.qy))) /
                 (1 - np.exp(2j*np.pi*(anchor.qx+sign*anchor.qy))))
        np.testing.assert_allclose(out[field] - reference[field],
                                   (originals[field] - reference[field]) * ratio)
        np.testing.assert_array_equal(tw[field], originals[field])


@pytest.mark.parametrize('force', [False, True])
def test_initial_orbit_cleanup_can_run_despite_satisfied_bpm_goal(experiment, monkeypatch, force):
    module, correction, _, initial, _ = experiment
    import corr_optics
    import corr_coupling
    initial.qx, initial.qy = .16, .20
    def optimizer(settings=None):
        return SimpleNamespace(goal=lambda tw: True, settings=settings)
    correction.optimizers = SimpleNamespace(
        optics=optimizer(corr_optics.DEFAULT_OPTICS_CORR_SETTINGS),
        coupling=optimizer(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS),
        orbit_x=optimizer(), orbit_y=optimizer(), tunes=optimizer(),
        chromaticity=optimizer())
    correction.correction_knobs = ['trim']
    correction.goals_met = lambda *args, **kwargs: True
    correction.twiss = lambda **kwargs: initial
    correction.log_iteration = lambda *args: None
    calls = []
    def cleanup(line, corrections, penalties, **kwargs):
        assert penalties == [10.]
        assert kwargs['accept_trial'](initial, initial)
        calls.append(True)
        return initial, []
    monkeypatch.setattr(module, 'cleanup_closed_orbit', cleanup)
    assert module.correct_from_threading(correction, startup_iterations=0,
        max_iterations=1, orbit_corrections=[object()], force_initial_orbit=force)
    assert len(calls) == int(force)
    assert correction.line == dict(trim=0., on_errors=1., on_nonlinear=1.)


@pytest.fixture
def optics_trial(coupling_trial, monkeypatch):
    import corr_phase
    module, correction, initial, orbits, measured = coupling_trial
    opt = correction.optimizers.coupling
    correction.optimizers.optics = opt
    correction.optimizers.tunes = SimpleNamespace(goal=lambda tw: True, vary=[])
    opt.goal = lambda tw: False
    monkeypatch.setattr(corr_phase, 'phase_improvement_margin', lambda *a: .1)
    return module, correction, initial, orbits, measured


def test_optics_skips_satisfied_goal_without_trial(optics_trial):
    module, correction, initial, orbits, measured = optics_trial
    correction.optimizers.optics.goal = lambda tw: True
    result, changed = module.guarded_optics_step(correction, initial, orbits)
    assert result is initial and not changed and measured == []


def test_optics_noise_margin_rejects_small_improvements_and_keeps_baseline(optics_trial, monkeypatch):
    import corr_phase
    module, correction, initial, orbits, measured = optics_trial
    baseline_ids = []
    def margin(opt, before, after):
        baseline_ids.append(id(before))
        return 2.
    monkeypatch.setattr(corr_phase, 'phase_improvement_margin', margin)
    result, changed = module.guarded_optics_step(correction, initial, orbits)
    assert result is initial and not changed
    assert len(measured) == 9 and set(baseline_ids) == {id(initial)}
    assert correction.line['trim'] == correction.line['orbit_trim'] == 0.
    assert all(t['rejection'] == 'insignificant_objective_improvement'
               for t in correction.optics_step_history[0]['trials'])


def test_optics_rechecks_noise_margin_after_cleanup_and_restores_both_trims(optics_trial, monkeypatch):
    import corr_phase
    module, correction, initial, orbits, measured = optics_trial
    correction.optimizers.optics.run_lstsq = lambda **kw: correction.line.set({'trim': 1.})
    measure = correction.twiss
    def twiss(**kw):
        tw = measure(**kw)
        tw.bpm_rms = 60e-6 if tw.value > .75 else 40e-6
        return tw
    correction.twiss = twiss
    def cleanup(c, orbit, trial, event):
        if trial.value > .75:
            c.line['orbit_trim'] = 42.
            trial.value = .8
            trial.recovered = True
            trial.bpm_rms = 75e-6
        return trial
    monkeypatch.setattr(module, 'recover_trial_orbit', cleanup)
    monkeypatch.setattr(corr_phase, 'phase_improvement_margin',
                        lambda opt, a, b: 1. if getattr(b, 'recovered', False) else .1)
    result, changed = module.guarded_optics_step(correction, initial, orbits)
    assert changed and result.value == .5
    assert correction.line['trim'] == .5 and correction.line['orbit_trim'] == 0.
    assert [m['orbit_trim'] for m in measured] == [0., 0.]
    trials = correction.optics_step_history[0]['trials']
    assert trials[0]['objective_after_recovery'] < trials[0]['objective_before']
    assert trials[0]['required_improvement_after_recovery'] == 1.
    assert not trials[0]['accepted'] and trials[1]['accepted']


def test_optics_interruption_during_cleanup_restores_both_trims(optics_trial, monkeypatch):
    module, correction, initial, orbits, measured = optics_trial
    correction.optimizers.optics.run_lstsq = lambda **kw: correction.line.set({'trim': 1.})
    orbits[0].metrics = lambda tw: dict(bpm_rms=60e-6, bpm_max=1e-3)
    def cleanup(*a, **kw):
        correction.line['orbit_trim'] = 42.
        raise KeyboardInterrupt()
    monkeypatch.setattr(module, 'recover_trial_orbit', cleanup)
    with pytest.raises(KeyboardInterrupt):
        module.guarded_optics_step(correction, initial, orbits)
    assert correction.line['trim'] == correction.line['orbit_trim'] == 0.
    assert correction.last_accepted_twiss is initial


@pytest.fixture
def atomic_optics(optics_trial):
    module, correction, initial, orbits, measured = optics_trial
    line = correction.line
    line['tune_trim'] = 0.
    initial.q = 0.
    calls = []
    def measure(**kw):
        assert kw['chrom'] is False
        calls.append(dict(line))
        return SimpleNamespace(value=line['trim'], q=10*line['trim']+line['tune_trim'],
            particle_on_co=object(), bpm_rms=40e-6, bpm_max=1e-3)
    correction.twiss = measure
    opt = correction.optimizers.optics
    opt.run_lstsq = lambda **kw: line.set({'trim':1.})
    opt.target_status = lambda **kw: SimpleNamespace(penalty=np.hypot(
        kw['action_results'][0].value-1, kw['action_results'][0].q))
    tunes = SimpleNamespace(name='tunes', vary=[SimpleNamespace(name='tune_trim',
        get_value=lambda:line['tune_trim'])], goal=lambda tw: abs(tw.q)<1e-5,
        target_status=lambda **kw:SimpleNamespace(penalty=abs(kw['action_results'][0].q)))
    def retune(**kw):
        line['tune_trim'] -= kw['action_results'][0].q*kw['step_scale']
    tunes.run_lstsq = retune
    correction.optimizers.tunes = tunes
    return module, correction, initial, orbits, calls


def test_optics_repairs_tunes_before_objective_acceptance(atomic_optics):
    module, c, before, orbit, calls = atomic_optics
    result, accepted = module.guarded_optics_step(c, before, orbit)
    assert accepted and result.value == 1. and result.q == 0.
    assert c.line['trim'] == 1. and c.line['tune_trim'] == -10.
    assert len(calls) == 2
    event = c.optics_step_history[-1]['trials'][0]
    assert event['tune_correction_attempted'] and event['tune_correction_accepted']
    assert event['objective_after_recovery'] == 0.
    assert c.line['on_errors'] == c.line['on_nonlinear'] == 1.


def test_optics_rejects_joint_trial_and_restores_tunes_on_every_backtrack(atomic_optics, monkeypatch):
    import corr_phase
    module, c, before, orbit, calls = atomic_optics
    monkeypatch.setattr(corr_phase, 'phase_improvement_margin', lambda *a: 2.)
    result, accepted = module.guarded_optics_step(c, before, orbit)
    assert not accepted and result is before
    assert c.last_accepted_twiss is before
    assert c.line['trim'] == c.line['orbit_trim'] == c.line['tune_trim'] == 0.
    assert len(calls) == 18
    assert all(row['tune_trim'] == 0. for row in calls[::2])


@pytest.mark.parametrize('failure', [ValueError, KeyboardInterrupt])
def test_optics_rolls_back_all_trims_when_tune_solve_fails(atomic_optics, failure):
    module, c, before, orbit, calls = atomic_optics
    def fail(**kw):
        c.line['tune_trim'] = 42.
        c.line['orbit_trim'] = 7.
        raise failure('tune solve failed')
    c.optimizers.tunes.run_lstsq = fail
    if failure is KeyboardInterrupt:
        with pytest.raises(failure):
            module.guarded_optics_step(c, before, orbit)
    else:
        result, accepted = module.guarded_optics_step(c, before, orbit)
        assert not accepted and result is before
    assert c.line['trim'] == c.line['orbit_trim'] == c.line['tune_trim'] == 0.
    assert c.last_accepted_twiss is before


@pytest.mark.parametrize('rms,peak', [(101e-6, 1e-3), (40e-6, 2.1e-3), (np.nan, 1e-3)])
def test_optics_checks_bpm_bounds_after_tune_restoration(atomic_optics, rms, peak):
    module, c, before, orbit, calls = atomic_optics
    measure = c.twiss
    def read(**kw):
        tw = measure(**kw)
        if c.line['tune_trim'] != 0.:
            tw.bpm_rms, tw.bpm_max = rms, peak
        return tw
    c.twiss = read
    result, accepted = module.guarded_optics_step(c, before, orbit)
    assert not accepted and result is before
    assert c.line['trim'] == c.line['tune_trim'] == 0.


def test_phase_workflow_uses_combined_step_without_legacy_orbit_cleanup(experiment, monkeypatch):
    import corr_optics
    import corr_coupling
    module, correction, _, initial, _ = experiment
    def opt(goal=True, settings=None):
        return SimpleNamespace(goal=lambda tw: goal, settings=settings)
    correction.optimizers = SimpleNamespace(
        optics=opt(False, corr_optics.DEFAULT_OPTICS_CORR_SETTINGS),
        coupling=opt(True, corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS),
        orbit_x=opt(False), orbit_y=opt(False), tunes=opt(), chromaticity=opt())
    correction.optimizers.optics.phase_measurements = object()
    correction.correction_knobs = ['trim']
    correction.goals_met = lambda *a, **kw: True
    correction.log_iteration = lambda *a: None
    correction.twiss = lambda **kw: initial
    calls = []
    orbits = [object()]
    def combined(state, tw, orbit_corrections):
        assert state is correction and tw is initial and orbit_corrections is orbits
        calls.append(True)
        return initial, True
    monkeypatch.setattr(module, 'guarded_optics_step', combined)
    monkeypatch.setattr(module, 'cleanup_closed_orbit',
                        lambda *a, **kw: pytest.fail('Legacy loose-bounds/tune-guard cleanup'))
    assert module.correct_from_threading(correction, startup_iterations=0,
                                        max_iterations=1, orbit_corrections=orbits)
    assert calls == [True]


@pytest.mark.parametrize('optics_ready,shape_ready', [(True, True), (False, True), (False, False)])
def test_commissioning_loop_uses_readiness_and_continues_after_stage_stall(
        experiment, monkeypatch, optics_ready, shape_ready):
    import corr_optics
    import corr_coupling
    import commissioning_readiness
    import corr_phase
    from correction_workflow import FCCeeCorrection
    module, correction, _, tw, _ = experiment
    def opt(ready=True, settings=None):
        return SimpleNamespace(goal=lambda tw: ready, settings=settings)
    correction.optimizers = SimpleNamespace(
        optics=opt(optics_ready, corr_optics.DEFAULT_OPTICS_CORR_SETTINGS),
        coupling=opt(False, corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS),
        orbit_x=opt(False), orbit_y=opt(False), tunes=opt(False), chromaticity=opt())
    correction.optimizers.optics.phase_measurements = object()
    correction.optimizers.coupling.compute_metrics = lambda tw: dict(
        c_minus=.002, dy_rms=.0005, coupling_rms=np.array([.1, .1]))
    correction.commissioning_readiness = commissioning_readiness.CommissioningReadiness()
    monkeypatch.setattr(commissioning_readiness, 'orbit_error', lambda *a: np.array([30e-6]))
    monkeypatch.setattr(corr_phase, 'phase_dispersion_goal', lambda *a, **kw: shape_ready)
    correction.goal_status = lambda tw, **kw: FCCeeCorrection.goal_status(correction, tw, **kw)
    correction.goals_met = lambda tw, **kw: all(correction.goal_status(tw, **kw).values())
    correction.correction_knobs = ['trim']
    correction.log_iteration = lambda *a: None
    chrom_calls, tune_calls = [], []
    def measure(**kwargs):
        chrom_calls.append(kwargs['chrom'])
        return tw
    correction.twiss = measure
    monkeypatch.setattr(module, 'guarded_coupling_step',
                        lambda *a: pytest.fail('Readiness already met; strict RDT goal must not run'))
    monkeypatch.setattr(module, 'guarded_optics_step', lambda *a: (tw, False))
    def tune_step(state, optimizer, initial):
        tune_calls.append(True)
        state.line['trim'] += 1.
        optimizer.goal = lambda tw: True
        return tw, True
    monkeypatch.setattr(module, 'guarded_step', tune_step)
    ready = module.correct_from_threading(correction, startup_iterations=0,
                                         max_iterations=3, orbit_corrections=[object()])
    assert ready is optics_ready
    assert tune_calls == ([True] if shape_ready else [])
    assert chrom_calls == ([True] if optics_ready else [])
    if not optics_ready:
        assert correction.failure_reason == 'All correction stages stalled at fixed strengths'
        assert correction.fixed_strength_iterations == (2 if shape_ready else 1)
        assert correction.line['trim'] == (1. if shape_ready else 0.)


def test_tune_gate_reopens_and_closes_after_each_optics_step(experiment, monkeypatch):
    import corr_phase
    import corr_optics
    import corr_coupling
    module, correction, _, tw, _ = experiment
    correction.optimizers = SimpleNamespace(
        optics=SimpleNamespace(goal=lambda tw: False, phase_measurements=object(),
                               settings=corr_optics.DEFAULT_OPTICS_CORR_SETTINGS),
        coupling=SimpleNamespace(settings=corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS),
        tunes=SimpleNamespace(goal=lambda tw: False))
    correction.commissioning_readiness = SimpleNamespace(coupling_goal=lambda *a: True)
    correction.correction_knobs = ['trim']
    correction.goals_met = lambda *a, **kw: False
    correction.log_iteration = lambda *a: None
    gate_checks, tune_attempts = [], []
    def optics_step(state, before, orbits):
        state.line['trim'] += 1.
        return SimpleNamespace(shape_ready=state.fixed_strength_iterations == 2), True
    def gate(opt, measured, *, require_max):
        assert not require_max
        gate_checks.append(measured.shape_ready)
        return measured.shape_ready
    def tune_step(state, opt, measured):
        tune_attempts.append(state.fixed_strength_iterations)
        return measured, False
    monkeypatch.setattr(module, 'guarded_optics_step', optics_step)
    monkeypatch.setattr(corr_phase, 'phase_dispersion_goal', gate)
    monkeypatch.setattr(module, 'guarded_step', tune_step)
    candidates = []
    def on_iteration(measured):
        fresh = SimpleNamespace(shape_ready=measured.shape_ready)
        candidates.append(fresh)
        return fresh
    assert not module.correct_from_threading(correction, startup_iterations=0,
        max_iterations=3, orbit_corrections=[object()], on_iteration=on_iteration)
    assert gate_checks == [False, True, False]
    assert tune_attempts == [2]
    assert len(candidates) == 3
    assert correction.last_accepted_twiss is candidates[-1]


@pytest.mark.parametrize('rms', [25e-6, 50e-6, 51e-6])
def test_endpoint_always_cleans_and_remeasures_with_frozen_penalty(experiment, monkeypatch, rms):
    module, c, opt, initial, _ = experiment
    c.line['orbit_trim'] = 0.
    c.line.metadata['orbit_cleanup'] = dict(selected_state=dict(penalty=10.))
    initial.bpm_rms, initial.bpm_max = rms, 1e-3
    orbit = [SimpleNamespace(plane='y', knobs=['orbit_trim'], metrics=lambda tw: dict(
        bpm_rms=tw.bpm_rms, bpm_max=tw.bpm_max))]
    penalties=[]
    def cleanup(line, corrections, selected, **kw):
        penalties.append(selected)
        assert kw['max_iterations'] == 15 and 'accept_trial' not in kw
        line['orbit_trim'] = .1
        return kw['initial_twiss'], []
    monkeypatch.setattr(module, 'cleanup_closed_orbit', cleanup)
    fresh = SimpleNamespace(particle_on_co=object(), bpm_rms=25e-6, bpm_max=1e-3)
    measures=[]
    def measure(**kw):
        assert kw['chrom'] is False
        measures.append(True)
        return fresh
    c.twiss=measure
    c.orbit_recovery_budget=module.OrbitRecoveryBudget()
    for _ in range(2):
        event={}
        assert module.recover_trial_orbit(c, orbit, initial, event) is fresh
        assert event['orbit_after_recovery']['y']['bpm_rms'] == 25e-6
        c.line.metadata['orbit_recovery_penalty'] = 100.
    assert penalties == [[10.], [10.]] and len(measures)==2
    assert c.orbit_recovery_budget.successes==2


@pytest.mark.parametrize('failure', ['bounds', 'nan', 'exception', 'interrupt'])
def test_baseline_cleanup_failure_restores_orbit(experiment, monkeypatch, failure):
    module, c, opt, initial, _ = experiment
    prepare=c.prepare_orbit_baseline
    initial.bpm_rms=25e-6
    c.line['orbit_trim']=0.
    orbit=[SimpleNamespace(plane='x', knobs=['orbit_trim'], metrics=lambda tw: dict(
        bpm_rms=tw.bpm_rms, bpm_max=1e-3))]
    def cleanup(line, corrections, penalties, **kw):
        line['orbit_trim']=42.
        if failure=='exception': raise RuntimeError('orbit failed')
        if failure=='interrupt': raise KeyboardInterrupt()
        return initial, []
    monkeypatch.setattr(module, 'cleanup_closed_orbit', cleanup)
    c.twiss=lambda **kw: SimpleNamespace(bpm_rms=np.nan if failure=='nan' else 101e-6)
    c.orbit_recovery_budget=module.OrbitRecoveryBudget()
    if failure=='interrupt':
        with pytest.raises(KeyboardInterrupt): prepare(c, orbit, initial)
    else:
        assert prepare(c, orbit, initial) is None
        assert c.orbit_recovery_budget.failures==1
    assert c.line['orbit_trim']==0. and c.last_accepted_twiss is initial
