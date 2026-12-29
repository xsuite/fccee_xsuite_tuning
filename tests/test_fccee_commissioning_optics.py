"""Independent optics/orbit acceptance, measurement reuse and rollback."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt

from fccee_tuning.corrections.correction import Correction
from measurement_helpers import SyntheticMeasurement, SyntheticOrbitCorrection
from fccee_tuning.corrections.orbit_tune_feedback import GlobalOrbitTuneFeedback


@pytest.fixture
def problem(monkeypatch, temp_context_default_func):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line.vars.update(quad=1., orbit=0., tune_x=0., tune_y=0.)
    p = SimpleNamespace(line=line, draws=0, orbit_calls=[], direction_inputs=[], variance=.02)

    def snapshot():
        quad, kick, tx, ty = line.get(['quad', 'orbit', 'tune_x', 'tune_y'])
        twiss = SimpleNamespace(quad=quad, kick=kick, tx=tx, ty=ty,
            qx=.31+.02*quad+tx, qy=.32+ty, c_minus=.001, particle_on_co=object(),
            bx=np.zeros(2), by=np.zeros(2))
        return p.measurement.snapshot(twiss, draw=p.draws, variance=p.variance)

    def errors(twiss):
        return np.array([twiss.qx-.31, twiss.qy-.32])

    def metrics(measured, **fit_options):
        tw = measured.twiss
        return dict(phase_rms=np.full(2, abs(tw.quad)), phase_max=np.full(2, abs(tw.quad)),
            dx_rms=0., tune_error=errors(tw), objective=tw.quad**2+tw.kick**2+sum(errors(tw)**2),
            objective_variance=measured.variance)

    def direction(measured, **fit_options):
        p.direction_inputs.append(measured)
        return np.array([-2*measured.twiss.quad])

    def clean(*, orbit_reading, corrector_strength_weight, require_ready):
        assert require_ready
        assert corrector_strength_weight == 100.
        p.orbit_calls.append(orbit_reading)
        line['orbit'] = .1+.01*float(line['quad'])
        return SimpleNamespace(orbit_reading=snapshot().twiss, report=dict(ready=True))

    def readout(tw):
        p.draws += 1
        return dict(draw=p.draws, variance=p.variance)
    p.measurement = SyntheticMeasurement(line, readout=readout)
    monkeypatch.setattr(line, 'twiss4d', lambda **kw: snapshot().twiss)
    p.optics = SimpleNamespace(vary=[SimpleNamespace(name='quad')],
        correction_direction=direction, compute_metrics=metrics,
        goal=lambda measured, *, metrics=None: abs(measured.twiss.quad) < .1 and np.all(abs(errors(measured.twiss)) < 1e-5))
    p.cleanup = SyntheticOrbitCorrection(knob_names=['orbit'], correct=clean,
        measurement=SyntheticMeasurement(line),
        settings=SimpleNamespace(max_bpm_rms=100e-6, max_bpm_abs=2e-3))
    p.correction = Correction(line, measurement=p.measurement, optimizer=p.optics)
    p.feedback = GlobalOrbitTuneFeedback(p.measurement, orbit_correction=p.cleanup,
                                         orbit_corrector_strength_weight=100.)
    p.snapshot = snapshot

    def run(*, max_iterations=3, gains=(1., .5), orbit_tune_feedback=p.feedback, **kwargs):
        return p.correction.correct(reading=snapshot(), max_iterations=max_iterations,
            gains=gains, noise_margin_sigma=3., orbit_tune_feedback=orbit_tune_feedback, **kwargs)

    p.run = run
    return p


def test_margin_uses_final_state_and_rejection_restores_all_groups(problem, monkeypatch):
    p = problem
    readings = []
    metrics = p.optics.compute_metrics
    def record(measured, **fit_options):
        readings.append(measured)
        return metrics(measured, **fit_options)
    monkeypatch.setattr(p.optics, 'compute_metrics', record)
    result = p.run()
    first, second = result.report['trials']
    assert not first['accepted'] and second['accepted']
    assert first['after']['objective'] < first['objective_before']  # Insufficient beyond noise.
    assert first['noise_margin'] == pytest.approx(.6)
    assert 'tunes' not in first
    assert p.orbit_calls[2].tx == 0. and p.orbit_calls[2].kick == pytest.approx(.11)
    assert len(p.direction_inputs) == 1 and p.direction_inputs[0].draw == 1
    assert result.retained_reading.draw == p.draws == 5  # No baseline remeasurement or RNG rewind.
    assert len(readings) == 4  # Input, cleaned baseline, two trials.
    assert readings[-1] is result.retained_reading
    assert result.report['status'] == 'converged'
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [0., .1], atol=1e-15)
    assert p.correction.last_trial is p.correction.history[-1]['trials'][-1]
    assert p.correction.last_trial['metrics'] is second['after']
    assert second['after'] is p.correction.retained_metrics
    assert 'metrics' not in second and 'objective' not in second


def test_acceptance_info_describes_the_candidate_before_and_after_a_guard_failure(problem):
    p = problem
    p.run(max_iterations=0)
    start = p.correction.retained_reading
    p.line['quad'] = 0.
    candidate = p.snapshot()
    draws = p.draws
    keep, info = p.correction.is_accepted(candidate, start, return_info=True)
    assert keep and info['objective'] == info['metrics']['objective']
    assert info['objective'] < p.correction.retained_objective
    assert 'after' not in info and 'noise_margin' in info
    # Each acquisition keeps its own BPM reading once checked.
    outside = p.snapshot()
    outside.twiss.by[:] = 101e-6
    keep, rejected = p.correction.is_accepted(outside, start, return_info=True)
    assert not keep and 'outside the BPM bounds' in rejected['error']
    assert rejected['objective'] == rejected['metrics']['objective'] == info['objective']
    assert p.correction.retained_reading is start and p.draws == draws


def test_zero_noise_accepts_any_strict_improvement(problem):
    p = problem
    p.variance = 0.
    result = p.run(max_iterations=1)
    trial, = result.report['trials']
    assert trial['accepted'] and trial['noise_margin'] == 0.
    assert trial['gain'] == 1.


def test_gain_scan_retries_from_retained_trims_after_failed_set(problem, monkeypatch):
    p = problem
    install = p.correction.set
    attempts = []

    def set_trial(values):
        attempts.append(values.copy())
        if len(attempts) == 1:
            p.line.set(['quad', 'orbit'], [8., 9.])
            raise ValueError('Failed to install trial')
        install(values)
        assert p.line['orbit'] == pytest.approx(.11)

    monkeypatch.setattr(p.correction, 'set', set_trial)
    result = p.run()
    first, second = result.report['trials']
    assert first['error'] == 'Failed to install trial'
    assert 'orbit' not in first and not first['accepted']
    assert second['accepted'] and result.report['orbit_failures'] == 0
    np.testing.assert_allclose(attempts, [[-1.], [0.]])
    np.testing.assert_allclose(p.line.get(['quad', 'orbit']), [0., .1])


def test_direct_gain_scan_updates_retained_metrics_and_feedback_report(problem):
    p = problem
    result = p.run(max_iterations=0)
    start = p.correction.retained_reading
    p.correction.retain(p.snapshot())
    assert p.correction.retained_metrics is None
    p.feedback.consecutive_orbit_failures = 2
    accepted, trials = p.correction.scan_gains(np.array([-1.]), gains=(1.,))
    assert accepted and p.correction.retained_reading.twiss.quad == 0.
    assert p.feedback.consecutive_orbit_failures == 0
    trial, = trials
    saved = result.report['trials'][-1]
    assert trial is p.correction.last_trial
    assert saved['objective_before'] == p.optics.compute_metrics(start)['objective']
    assert trial['metrics'] is saved['after'] is p.correction.retained_metrics
    assert trial['accepted'] and trial['error'] is None
    assert trial['objective'] == p.correction.retained_objective
    assert trial['orbit'] is saved['orbit'] and saved['orbit']['ready']


def test_feedback_diagnostics_without_report_or_extra_readouts(problem):
    p = problem
    p.run(max_iterations=0)
    p.correction.report = None
    seen = []
    accepted, trials = p.correction.scan_gains(np.array([-1.]), gains=(1.,),
        diagnostics=lambda trial, values, candidate: seen.append((trial['orbit'], candidate)))
    assert accepted and len(seen) == 1
    assert seen[0][0] is trials[0]['orbit']
    assert seen[0][1] is p.correction.retained_reading
    assert trials[0]['metrics'] is p.correction.retained_metrics
    assert len(p.orbit_calls) == 2  # Baseline and one gain.


@pytest.mark.parametrize('total,consecutive,reason', [
    (2, None, 'orbit_failure_limit'),
    (None, 2, 'consecutive_orbit_failure_limit'),
])
def test_gain_scan_enforces_orbit_limits_without_trial_report(problem, total, consecutive, reason):
    p = problem
    p.run(max_iterations=0, max_orbit_failures=total, max_consecutive_orbit_failures=consecutive)
    correction = p.correction
    correction.report = None
    start = correction.retained_reading
    def fail(**kwargs):
        raise ValueError('No trial orbit')
    p.cleanup.correct = fail
    accepted, trials = correction.scan_gains(np.array([-1.]), gains=(1., .5, .25))
    assert not accepted and len(trials) == 2
    for trial in trials:
        assert not trial['accepted'] and trial['error'] == 'No trial orbit'
        assert trial['objective'] is trial['metrics'] is None
    assert correction.scan_stop_reason == reason
    assert correction.retained_reading is start
    np.testing.assert_array_equal(p.line.get(correction.knob_names), correction.accepted_knob_values)


def test_shared_history_and_result_are_per_direction(problem):
    p = problem
    result = p.run()
    correction = p.correction
    step, = correction.history
    assert len(step['trials']) == len(result.report['trials']) == 2
    for trial, saved in zip(step['trials'], result.report['trials'], strict=True):
        assert trial['metrics'] is saved['after']
        assert trial['objective'] == saved['after']['objective']
        assert trial['accepted'] == saved['accepted']
        assert trial['error'] is None and 'error' not in saved
    assert step['metrics'] is correction.retained_metrics is result.report['after']
    assert step['objective'] == correction.retained_objective == correction.result['objective']
    assert correction.result['initial_objective'] == result.report['baseline']['objective']
    assert correction.result['attempts'] == correction.result['accepted_steps'] == 1
    assert correction.result['stop_reason'] == 'targets_met'
    assert correction.twiss is correction.retained_reading.twiss
    previous = correction.history
    p.run()
    assert correction.history == [] and previous == [step]
    assert correction.result['attempts'] == 0 and correction.last_trial is None


def test_final_bpm_check_rejects_an_optics_improvement(problem):
    p = problem
    original = p.measurement.run
    def measured(**kwargs):
        result = original(**kwargs)
        if p.line['quad'] != 1.:
            result.twiss.by[:] = 101e-6
        return result
    p.measurement.run = measured
    result = p.run(gains=(.25, .125))
    assert result.report['status'] == 'stalled'
    assert all(not t['accepted'] for t in result.report['trials'])
    for trial in result.report['trials']:
        assert 'outside the BPM bounds' in trial['error']
        assert 'after' in trial and 'noise_margin' in trial
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [1., .11])


@pytest.mark.parametrize('failure', [ValueError, KeyboardInterrupt, KeyError])
def test_failure_restores_last_accepted_endpoint(problem, failure):
    p = problem
    p.variance = 0.
    original = p.cleanup.correct
    def clean(**kwargs):
        if len(p.orbit_calls) >= 2:
            p.line['orbit'] = 99.
            raise failure('Injected failure')
        return original(**kwargs)
    p.cleanup.correct = clean
    if failure is KeyError:
        with pytest.raises(KeyError):
            p.run(gains=(.25,))
    else:
        result = p.run(gains=(.25,))
        assert result.report['status'] == ('interrupted' if failure is KeyboardInterrupt else 'stalled')
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [.5, .105], atol=1e-15)
    assert p.correction.retained_reading.twiss.quad == .5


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


def test_interruption_inside_measurement_restores_both_groups(problem):
    p = problem
    original = p.measurement.run
    def measured(**kwargs):
        if p.line['quad'] != 1.:
            raise KeyboardInterrupt
        return original(**kwargs)
    p.measurement.run = measured
    result = p.run(gains=(.25,))
    assert result.report['status'] == 'interrupted'
    assert result.retained_reading.draw == 1  # Keep the orbit-cleaned baseline snapshot.
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [1., .11])


@pytest.mark.parametrize('recovered', [True, False])
def test_optics_checks_orbit_after_baseline_cleanup(problem, monkeypatch, recovered):
    p = problem
    p.line['quad'] = 0.  # Optics already meets its goal, but the orbit still needs cleanup.
    measured = p.snapshot()
    measured.twiss.by[:] = 101e-6

    def readback(**kwargs):
        twiss = p.snapshot().twiss
        twiss.by[:] = 50e-6 if recovered else 101e-6
        return twiss

    monkeypatch.setattr(p.line, 'twiss4d', readback)
    result = p.correction.correct(reading=measured, max_iterations=1, gains=(1.,),
                                  noise_margin_sigma=3., orbit_tune_feedback=p.feedback)
    assert len(p.orbit_calls) == 1 and not p.direction_inputs
    if recovered:
        assert result.report['status'] == 'converged'
        assert result.retained_reading is not measured
        assert p.line['orbit'] == pytest.approx(.1)
    else:
        assert result.report['status'] == 'failed'
        assert 'outside the BPM bounds' in result.report['error']
        assert result.retained_reading is measured
        assert p.line['orbit'] == 0.


def test_failed_baseline_cleanup_restores_input(problem):
    p = problem
    def fail(**kwargs):
        p.line['orbit'] = 99.
        raise ValueError('No closed orbit')
    p.cleanup.correct = fail
    result = p.run()
    assert result.report['status'] == 'failed' and result.report['iterations_attempted'] == 0
    assert p.correction.result['stop_reason'] == 'failed'
    assert p.correction.history == []
    assert result.retained_reading is result.initial_reading
    np.testing.assert_array_equal(p.line.get(p.correction.knob_names), [1., 0.])


def test_optics_without_orbit_alternation_leaves_tune_trims_unchanged(problem):
    p = problem
    p.variance = 0.
    result = p.run(max_iterations=1, gains=(.25,), orbit_tune_feedback=None)
    trial, = result.report['trials']
    assert trial['accepted'] and 'tunes' not in trial
    assert 'orbit' not in trial and result.report['orbit_ready'] is None
    assert not p.orbit_calls and p.draws == 1
    np.testing.assert_allclose(p.line.get(['quad', 'orbit', 'tune_x', 'tune_y']),
                               [.5, 0., 0., 0.], atol=1e-15)


def test_optics_can_run_without_orbit_or_tune_correction(problem):
    p = problem
    correction = Correction(line=p.line, measurement=p.measurement, optimizer=p.optics)
    result = correction.correct(reading=p.snapshot(), max_iterations=3, gains=(.5,),
                                noise_margin_sigma=3.)
    trial, = result.report['trials']
    assert result.report['status'] == 'converged' and trial['accepted']
    assert 'orbit' not in trial and 'tunes' not in trial
    assert not p.orbit_calls and p.draws == 1
    assert correction.knob_names == ['quad']
    np.testing.assert_array_equal(p.line.get(['quad', 'orbit', 'tune_x', 'tune_y']), [0., 0., 0., 0.])


def test_orbit_alternation_can_be_switched_between_calls(problem):
    p = problem
    p.variance = 0.
    p.run(max_iterations=1, gains=(.25,))
    orbit_calls = len(p.orbit_calls)
    orbit_value = p.line['orbit']
    result = p.run(max_iterations=1, gains=(.25,), orbit_tune_feedback=None)
    assert len(p.orbit_calls) == orbit_calls and p.line['orbit'] == orbit_value
    assert result.report['alternate_orbit'] is False
    assert result.report['trials'][0]['accepted']
    p.run(max_iterations=1, gains=(.25,))
    assert len(p.orbit_calls) == orbit_calls + 2


@pytest.mark.parametrize('total_limit, consecutive_limit, trials, status, reason', [
    (6, 3, 3, 'stalled', 'consecutive_orbit_failure_limit'),
    (2, 3, 2, 'failed', 'orbit_failure_limit'),
    (None, None, 9, 'stalled', None),
])
def test_orbit_failure_limits_are_local_to_each_call(
        problem, total_limit, consecutive_limit, trials, status, reason):
    p = problem
    original = p.cleanup.correct
    def clean(**kwargs):
        if p.line['quad'] != 1.:
            raise ValueError('No trial orbit')
        return original(**kwargs)
    p.cleanup.correct = clean
    gains = tuple(2.**-i for i in range(9))
    for _ in range(2):
        result = p.run(max_iterations=1, gains=gains,
            max_orbit_failures=total_limit, max_consecutive_orbit_failures=consecutive_limit)
        assert result.report['status'] == status
        assert result.report['stop_reason'] == reason
        assert result.report['orbit_failures'] == len(result.report['trials']) == trials
        np.testing.assert_allclose(p.line.get(p.correction.knob_names), [1., .11])


def test_successful_cleanup_resets_consecutive_failures_even_when_trial_is_rejected(problem):
    p = problem
    p.variance = 1e6  # Reject objective changes even after successful cleanup.
    original = p.cleanup.correct
    def clean(**kwargs):
        if float(p.line['quad']) not in (1., .5):
            raise ValueError('No trial orbit')
        return original(**kwargs)
    p.cleanup.correct = clean
    result = p.run(max_iterations=1, gains=tuple(2.**-i for i in range(9)),
        max_orbit_failures=6, max_consecutive_orbit_failures=3)
    assert result.report['status'] == 'stalled'
    assert result.report['stop_reason'] == 'consecutive_orbit_failure_limit'
    assert len(result.report['trials']) == 6
    assert result.report['orbit_failures'] == 5
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [1., .11])


def test_objective_rejections_do_not_count_as_orbit_failures(problem):
    result = problem.run(max_iterations=1, gains=(1.,),
        max_orbit_failures=6, max_consecutive_orbit_failures=3)
    assert result.report['status'] == 'stalled'
    assert result.report['orbit_failures'] == 0


def test_measurement_failure_before_cleanup_does_not_count_as_orbit_failure(problem, monkeypatch):
    p = problem
    measure = p.line.twiss4d
    def fail_trial(**kwargs):
        if p.line['quad'] != 1.:
            raise ValueError('Trial full Twiss failed before cleanup')
        return measure(**kwargs)
    monkeypatch.setattr(p.line, 'twiss4d', fail_trial)
    result = p.run(max_iterations=1, gains=tuple(2.**-i for i in range(5)),
        max_orbit_failures=6, max_consecutive_orbit_failures=3)
    assert result.report['status'] == 'stalled'
    assert result.report['orbit_failures'] == 0
    assert len(result.report['trials']) == 5
    assert len(p.orbit_calls) == 1  # Only baseline cleanup was invoked.
