"""Combined optics/orbit/tune acceptance, measurement reuse and rollback."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt


@pytest.fixture
def problem(monkeypatch, temp_context_default_func):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('corr_optics')
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line.vars.update(quad=1., orbit=0., tune_x=0., tune_y=0.)
    p = SimpleNamespace(line=line, draws=0, orbit_calls=[], direction_inputs=[], variance=.02)

    def snapshot():
        quad, kick, tx, ty = line.get(['quad', 'orbit', 'tune_x', 'tune_y'])
        twiss = SimpleNamespace(quad=quad, kick=kick, tx=tx, ty=ty,
            qx=.31+.02*quad+tx, qy=.32+ty, c_minus=.001, particle_on_co=object(),
            bx=np.zeros(2), by=np.zeros(2))
        return SimpleNamespace(twiss=twiss, draw=p.draws, variance=p.variance)

    def measure(*, co_guess):
        p.draws += 1
        return snapshot()

    def errors(twiss):
        return np.array([twiss.qx-.31, twiss.qy-.32])

    def metrics(measured):
        tw = measured.twiss
        return dict(phase_rms=np.full(2, abs(tw.quad)), phase_max=np.full(2, abs(tw.quad)),
            dx_rms=0., tune_error=errors(tw), objective=tw.quad**2+tw.kick**2+sum(errors(tw)**2),
            objective_variance=measured.variance)

    def direction(measured):
        p.direction_inputs.append(measured)
        return np.array([-2*measured.twiss.quad])

    def clean(*, orbit, corrector_strength_weight):
        assert corrector_strength_weight == 100.
        p.orbit_calls.append(orbit)
        line['orbit'] = .1+.01*float(line['quad'])
        return SimpleNamespace(orbit=snapshot().twiss, report=dict(ready=True))

    p.measurement = SimpleNamespace(run=measure)
    p.optics = SimpleNamespace(vary=[SimpleNamespace(name='quad')], measurement=p.measurement,
        correction_direction=direction, compute_metrics=metrics,
        goal=lambda measured: abs(measured.twiss.quad) < .1 and np.all(abs(errors(measured.twiss)) < 1e-5))
    p.tunes = SimpleNamespace(vary=[SimpleNamespace(name=key) for key in ('tune_x', 'tune_y')],
        goal=lambda tw: np.all(abs(errors(tw)) < 1e-5),
        compute_metrics=lambda tw: dict(tune_error=errors(tw)),
        correction_direction=lambda tw: -errors(tw))
    p.cleanup = SimpleNamespace(knob_names=['orbit'], correct_orbit_at_fixed_weight=clean,
        measurement=SimpleNamespace(from_twiss=lambda tw: tw),
        settings=SimpleNamespace(max_bpm_rms=100e-6, max_bpm_abs=2e-3))
    p.correction = module.OpticsCorrection(line, optics_optimizer=p.optics, tune_optimizer=p.tunes,
        orbit_correction=p.cleanup, log=lambda *args: None)
    p.snapshot = snapshot
    p.run = lambda **kwargs: p.correction.correct(measured=snapshot(),
        max_iterations=kwargs.get('max_iterations', 3), gains=kwargs.get('gains', (1., .5)),
        tune_gains=(1., .5, .25), noise_margin_sigma=3.,
        alternate_orbit=kwargs.get('alternate_orbit', True), orbit_corrector_strength_weight=100.)
    return p


def test_margin_uses_final_state_and_rejection_restores_all_groups(problem):
    p = problem
    result = p.run()
    first, second = result.report['trials']
    assert not first['accepted'] and second['accepted']
    assert first['after']['objective'] < first['objective_before']  # Insufficient beyond noise.
    assert first['noise_margin'] == pytest.approx(.6)
    assert first['tunes']['status'] == 'accepted'  # Tune changes must also roll back.
    assert p.orbit_calls[2].tx == 0. and p.orbit_calls[2].kick == pytest.approx(.11)
    assert len(p.direction_inputs) == 1 and p.direction_inputs[0].draw == 1
    assert result.measurement.draw == p.draws == 6  # No baseline remeasurement or RNG rewind.
    assert result.report['status'] == 'converged'
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [0., .1, 0., 0.], atol=1e-15)
    assert p.correction.last_trial is second


def test_zero_noise_accepts_any_strict_improvement(problem):
    p = problem
    p.variance = 0.
    result = p.run(max_iterations=1)
    trial, = result.report['trials']
    assert trial['accepted'] and trial['noise_margin'] == 0.
    assert trial['gain'] == 1.


def test_tune_backtracking_has_no_phase_gate(problem):
    p = problem
    p.tunes.correction_direction = lambda tw: -3*np.array([tw.qx-.31, tw.qy-.32])
    p.variance = 0.
    result = p.run(max_iterations=1, gains=(.25,))
    trial, = result.report['trials']
    first, second = trial['tunes']['trials']
    assert not first['accepted'] and second['accepted']
    assert second['gain'] == .5
    assert trial['accepted']
    assert not result.report['optics_target_met']  # Phase errors are still large.


def test_tune_stall_keeps_post_orbit_state_for_combined_acceptance(problem):
    p = problem
    p.variance = 0.
    p.tunes.correction_direction = lambda tw: np.array([tw.qx-.31, tw.qy-.32])
    result = p.run(max_iterations=1, gains=(.25,))
    trial, = result.report['trials']
    assert trial['tunes']['status'] == 'stalled' and trial['accepted']
    assert p.line['quad'] == .5 and p.line['tune_x'] == 0.
    assert result.measurement.draw == 3  # Retain the post-orbit snapshot, not a failed tune trial.
    assert p.draws == 6


def test_final_bpm_check_rejects_a_tune_improvement(problem):
    p = problem
    original = p.measurement.run
    def measured(**kwargs):
        result = original(**kwargs)
        if p.line['tune_x'] != 0.:
            result.twiss.by[:] = 101e-6
        return result
    p.measurement.run = measured
    result = p.run(gains=(.25, .125))
    assert result.report['status'] == 'stalled'
    assert all(t['tunes']['status'] == 'accepted' and not t['accepted'] for t in result.report['trials'])
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [1., .11, 0., 0.])


@pytest.mark.parametrize('failure', [ValueError, KeyboardInterrupt, KeyError])
def test_failure_restores_last_accepted_endpoint(problem, failure):
    p = problem
    p.variance = 0.
    original = p.cleanup.correct_orbit_at_fixed_weight
    def clean(**kwargs):
        if len(p.orbit_calls) >= 2:
            p.line.set(['orbit', 'tune_x'], [99., 99.])
            raise failure('Injected failure')
        return original(**kwargs)
    p.cleanup.correct_orbit_at_fixed_weight = clean
    if failure is KeyError:
        with pytest.raises(KeyError):
            p.run(gains=(.25,))
    else:
        result = p.run(gains=(.25,))
        assert result.report['status'] == ('interrupted' if failure is KeyboardInterrupt else 'stalled')
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [.5, .105, -.01, 0.], atol=1e-15)
    assert p.correction.measured.twiss.quad == .5


def test_skip_goal_and_reset_for_repeated_call(problem):
    p = problem
    p.line['quad'] = 0.
    first = p.run()
    assert first.report['status'] == 'converged'
    assert p.draws == 0 and not p.orbit_calls and not p.direction_inputs
    p.line['quad'] = 1.
    p.variance = 0.
    second = p.run(max_iterations=1, gains=(.25,))
    assert second.report is not first.report
    assert second.report['status'] == 'iteration_limit'
    assert second.report['iterations_attempted'] == 1
    assert first.report['iterations_attempted'] == 0


def test_interruption_inside_retuning_restores_all_groups(problem):
    p = problem
    original = p.measurement.run
    def measured(**kwargs):
        if p.line['tune_x'] != 0.:
            raise KeyboardInterrupt
        return original(**kwargs)
    p.measurement.run = measured
    result = p.run(gains=(.25,))
    assert result.report['status'] == 'interrupted'
    assert result.measurement.draw == 1  # Keep the orbit-cleaned baseline snapshot.
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [1., .11, 0., 0.])


def test_failed_baseline_cleanup_restores_input(problem):
    p = problem
    def fail(**kwargs):
        p.line['orbit'] = 99.
        raise ValueError('No closed orbit')
    p.cleanup.correct_orbit_at_fixed_weight = fail
    result = p.run()
    assert result.report['status'] == 'failed' and result.report['iterations_attempted'] == 0
    assert result.measurement is result.initial_measurement
    np.testing.assert_array_equal(p.line.get(p.correction.knob_names), [1., 0., 0., 0.])


@pytest.mark.parametrize('supply_orbit', [False, True])
def test_optics_without_orbit_alternation_still_retunes(problem, supply_orbit):
    p = problem
    module = importlib.import_module('corr_optics')
    p.correction = module.OpticsCorrection(line=p.line, optics_optimizer=p.optics, tune_optimizer=p.tunes,
        orbit_correction=p.cleanup if supply_orbit else None, log=lambda *args: None)
    p.variance = 0.
    result = p.run(max_iterations=1, gains=(.25,), alternate_orbit=False)
    trial, = result.report['trials']
    assert trial['accepted'] and trial['tunes']['status'] == 'accepted'
    assert 'orbit' not in trial and result.report['orbit_ready'] is None
    assert not p.orbit_calls and p.draws == 2
    np.testing.assert_allclose(p.line.get(['quad', 'orbit', 'tune_x', 'tune_y']),
                               [.5, 0., -.01, 0.], atol=1e-15)


def test_optics_can_run_without_orbit_or_tune_correction(problem):
    p = problem
    module = importlib.import_module('corr_optics')
    correction = module.OpticsCorrection(line=p.line, optics_optimizer=p.optics, log=lambda *args: None)
    result = correction.correct(measured=p.snapshot(), max_iterations=3, gains=(.5,),
                                noise_margin_sigma=3.)
    trial, = result.report['trials']
    assert result.report['status'] == 'converged' and trial['accepted']
    assert 'orbit' not in trial and 'tunes' not in trial
    assert not p.orbit_calls and p.draws == 1
    assert correction.knob_names == ['quad']
    np.testing.assert_array_equal(p.line.get(['quad', 'orbit', 'tune_x', 'tune_y']), [0., 0., 0., 0.])


def test_retuning_defaults_to_main_trial_gains(problem):
    p = problem
    p.variance = 0.
    result = p.correction.correct(measured=p.snapshot(), max_iterations=1, gains=(.25,),
                                  noise_margin_sigma=3.)
    trial, = result.report['trials']
    tune_trial, = trial['tunes']['trials']
    assert trial['accepted'] and tune_trial['accepted']
    assert tune_trial['gain'] == .25
    assert not p.orbit_calls


def test_orbit_alternation_can_be_switched_between_calls(problem):
    p = problem
    p.variance = 0.
    p.run(max_iterations=1, gains=(.25,))
    orbit_calls = len(p.orbit_calls)
    orbit_value = p.line['orbit']
    result = p.run(max_iterations=1, gains=(.25,), alternate_orbit=False)
    assert len(p.orbit_calls) == orbit_calls and p.line['orbit'] == orbit_value
    assert result.report['alternate_orbit'] is False
    assert result.report['trials'][0]['accepted']
    p.run(max_iterations=1, gains=(.25,))
    assert len(p.orbit_calls) == orbit_calls + 2
