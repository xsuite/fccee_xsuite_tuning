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
    initial = SimpleNamespace(value=0., particle_on_co=object())
    correction = SimpleNamespace(line=line, correction_errors=(ValueError, RuntimeError),
                                 last_accepted_twiss=initial, log=lambda *args: None)
    correction.twiss = lambda **kwargs: SimpleNamespace(
        value=line['trim'], particle_on_co=object())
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
    return module, correction, initial, [orbit], measured


def test_coupling_startup_skips_unnecessary_orbit_cleanup(coupling_trial, monkeypatch):
    module, correction, initial, orbits, measured = coupling_trial
    monkeypatch.setattr(module, 'clean_initial_orbit',
                        lambda *a, **kw: pytest.fail('Unnecessary orbit cleanup'))
    result = module.correct_coupling_startup(correction, orbits)
    assert result.value == 1. and len(measured) == 1
    assert correction.line['orbit_trim'] == 0.
    assert correction.coupling_startup_report['stop_reason'] == 'startup_target_met'
    assert not correction.coupling_step_history[0]['trials'][0]['orbit_cleanup_triggered']


@pytest.mark.parametrize('rms,peak,trigger', [(50e-6, 2e-3, False),
                                          (51e-6, 1e-3, True),
                                          (40e-6, 2.1e-3, True)])
def test_coupling_orbit_trigger_and_usable_recovery(coupling_trial, monkeypatch, rms, peak, trigger):
    module, correction, initial, orbits, measured = coupling_trial
    measure = correction.twiss
    def twiss(**kw):
        tw = measure(**kw)
        tw.bpm_rms, tw.bpm_max = rms, peak
        return tw
    correction.twiss = twiss
    calls = []
    def cleanup(line, corrections, *, initial_twiss, **kwargs):
        assert corrections is orbits
        assert 'accept_trial' not in kwargs  # No separate tune guard.
        calls.append(True)
        line['orbit_trim'] = .1
        initial_twiss.bpm_rms, initial_twiss.bpm_max = 75e-6, 1e-3
        return initial_twiss, dict(ready_for_optics=True, target_met=False)
    monkeypatch.setattr(module, 'clean_initial_orbit', cleanup)
    result, accepted = module.guarded_coupling_step(correction, initial, orbits)
    assert accepted and len(calls) == int(trigger)
    assert correction.line['orbit_trim'] == (.1 if trigger else 0.)
    assert result.qx == 194.5  # Large tune shifts are not vetoed here.


@pytest.mark.parametrize('failure', ['not_ready', 'worse_coupling', 'exception'])
def test_coupling_recovery_failure_backtracks_from_complete_baseline(
        coupling_trial, monkeypatch, failure):
    module, correction, initial, orbits, measured = coupling_trial
    measure = correction.twiss
    def twiss(**kw):
        tw = measure(**kw)
        tw.bpm_rms = 60e-6 if correction.line['trim'] > .75 else 40e-6
        return tw
    correction.twiss = twiss
    calls = []
    def cleanup(line, corrections, *, initial_twiss, **kwargs):
        calls.append(True)
        line['orbit_trim'] = 42.
        if failure == 'exception':
            raise RuntimeError('Recovery failed')
        if failure == 'worse_coupling':
            initial_twiss.value = -1.
        return initial_twiss, dict(ready_for_optics=failure != 'not_ready')
    monkeypatch.setattr(module, 'clean_initial_orbit', cleanup)
    result, accepted = module.guarded_coupling_step(correction, initial, orbits)
    assert accepted and result.value == .5
    assert len(calls) == 1
    assert [m['orbit_trim'] for m in measured] == [0., 0.]
    assert correction.line['orbit_trim'] == 0.
    assert correction.last_accepted_twiss is result
    assert correction.line['on_errors'] == correction.line['on_nonlinear'] == 1.


@pytest.mark.parametrize('interrupt', [False, True])
def test_coupling_recovery_stall_or_interrupt_restores_all_controls(coupling_trial, monkeypatch, interrupt):
    module, correction, initial, orbits, measured = coupling_trial
    orbits[0].metrics = lambda tw: dict(bpm_rms=60e-6, bpm_max=1e-3)
    def cleanup(line, corrections, **kw):
        line['orbit_trim'] = 42.
        if interrupt:
            raise KeyboardInterrupt()
        return kw['initial_twiss'], dict(ready_for_optics=False)
    monkeypatch.setattr(module, 'clean_initial_orbit', cleanup)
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
