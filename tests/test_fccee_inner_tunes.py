"""Optional tune correction inside a combined trial, using the shared tune stage."""

import importlib
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from fccee_tuning.corrections.correction import Correction
from measurement_helpers import SyntheticMeasurement
from fccee_tuning.corrections.orbit_tune_feedback import FeedbackSettings, GlobalOrbitTuneFeedback

from test_fccee_commissioning_optics import problem


@pytest.fixture
def inner(problem, monkeypatch):
    p = problem
    tune_module = importlib.import_module('fccee_tuning.corrections.corr_tune')
    def errors(tw):
        return np.array([tw.qx-.31, tw.qy-.32])
    p.tunes = SimpleNamespace(vary=[SimpleNamespace(name=name) for name in ('tune_x', 'tune_y')],
        goal=lambda tw, *, metrics=None: np.all(abs(errors(tw)) < 1e-5),
        compute_metrics=lambda tw, **kw: dict(tune_error=errors(tw), objective=sum(errors(tw)**2)),
        correction_direction=lambda tw, **kw: -errors(tw))
    p.tune_correction = Correction(p.line, measurement=tune_module.TuneMeasurement(p.line), optimizer=p.tunes)
    p.combined = GlobalOrbitTuneFeedback(p.measurement, orbit_correction=p.cleanup,
        orbit_corrector_strength_weight=100., tune_correction=p.tune_correction, tune_gains=(1., .5, .25))
    monkeypatch.setattr(p.line, 'twiss4d', lambda **kw: p.snapshot().twiss)
    return p


def test_combined_acceptance_rolls_back_optics_orbit_and_tunes(inner):
    p = inner
    result = p.run(orbit_tune_feedback=p.combined)
    first, second = result.report['trials']
    assert first['tunes']['trials'][0]['accepted'] and not first['accepted']
    assert second['accepted'] and second['tunes']['target_met']
    assert p.orbit_calls[2].tx == 0. and p.orbit_calls[2].kick == pytest.approx(.11)
    assert len(p.orbit_calls) == 3  # No additional orbit cleanup inside the tune helper.
    assert len(p.direction_inputs) == 1 and p.direction_inputs[0].draw == 1
    assert p.draws == result.retained_reading.draw == 6
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [0., .1, 0., 0.], atol=1e-15)


@pytest.mark.parametrize('orbit_limit, solves, draws', [(None, 3, 5), (1e-9, 2, 4)])
def test_global_feedback_can_use_the_ip_stopping_rules(inner, orbit_limit, solves, draws):
    p = inner
    p.variance = 0.
    # The standalone tune stage would already stop at this point.
    p.tunes.goal = lambda tw, *, metrics=None: abs(tw.qx - .31) < .015
    settings = FeedbackSettings(max_tune_steps=5, tune_tolerance=1e-6,
                                orbit_tolerance_m=orbit_limit)
    feedback = GlobalOrbitTuneFeedback(p.measurement, settings=settings,
        orbit_correction=p.cleanup, orbit_corrector_strength_weight=100.,
        tune_correction=p.tune_correction, tune_gains=(1.,))
    result = p.run(max_iterations=1, gains=(.25,), orbit_tune_feedback=feedback)
    assert p.correction.orbit_tune_feedback is feedback
    trial, = result.report['trials']
    assert trial['accepted']
    first, final = trial['feedback']
    assert first['tunes']['target_met']
    assert final['orbit'].get('skipped', False) == settings.joint
    np.testing.assert_allclose(final['tune_error'], [0., 0.], atol=1e-15)
    assert len(p.orbit_calls) == solves
    assert p.draws == result.retained_reading.draw == draws


@pytest.fixture
def tracked_inner(inner, monkeypatch):
    p = inner
    cleanup = p.cleanup.correct
    p.starts = []
    p.cleanup.retained_reading = None

    def clean(**kwargs):
        p.starts.append((p.cleanup.retained_reading, p.tune_correction.retained_reading))
        result = cleanup(**kwargs)
        p.cleanup.retained_reading = result
        return result

    monkeypatch.setattr(p.cleanup, 'correct', clean)
    return p


def test_rejected_trial_restores_inner_endpoints_before_retry(tracked_inner):
    p = tracked_inner
    starts = p.starts
    result = p.run(max_iterations=1, orbit_tune_feedback=p.combined)
    first, second = result.report['trials']
    assert first['tunes']['trials'][0]['accepted'] and not first['accepted']
    assert second['accepted']
    assert starts[1][0] is not None and starts[2][0] is starts[1][0]
    assert starts[2][1] is None
    assert p.tune_correction.twiss is result.twiss
    assert p.tune_correction.report is second['tunes']


def test_restore_earlier_outer_reading_restores_inner_endpoints(tracked_inner):
    p = tracked_inner
    p.variance = 0.

    def step():
        return p.run(max_iterations=1, gains=(.25,), orbit_tune_feedback=p.combined).retained_reading

    first = step()
    tune = p.tune_correction
    first_tune, first_orbit = tune.retained_reading, p.cleanup.retained_reading
    history, result = tune.history, tune.result
    assert first.acquisition is first_tune.acquisition
    first_knobs = p.line.get(p.correction.knob_names)
    second = step()
    assert second is not first and tune.retained_reading is not first_tune
    second_knobs = p.line.get(p.correction.knob_names)
    draws = p.draws

    # Selecting a reading never samples or changes the machine.
    p.correction.retain(first)
    np.testing.assert_array_equal(p.line.get(p.correction.knob_names), second_knobs)
    p.correction.restore()
    assert tune.retained_reading is first_tune and p.cleanup.retained_reading is first_orbit
    assert tune.history is history and tune.result is result
    assert tune.retained_objective == result['objective']
    np.testing.assert_array_equal(p.line.get(p.correction.knob_names), first_knobs)
    np.testing.assert_array_equal(tune.retained_knobs, first_knobs[-2:])
    assert p.draws == draws


def test_interruption_after_inner_success_restores_previous_readings(tracked_inner, monkeypatch):
    p = tracked_inner
    p.variance = 0.
    p.run(max_iterations=1, gains=(.25,), orbit_tune_feedback=p.combined)
    tune = p.tune_correction
    earlier = tune.retained_reading
    earlier_report, earlier_trial = tune.report, tune.last_trial
    previous = p.line.get(p.correction.knob_names)

    def interrupt(*args, **kwargs):
        assert tune.retained_reading is not earlier
        raise KeyboardInterrupt

    monkeypatch.setattr(p.correction, 'is_accepted', interrupt)
    result = p.run(max_iterations=1, gains=(.25,), orbit_tune_feedback=p.combined)
    assert result.report['status'] == 'interrupted'
    assert tune.retained_reading is earlier and p.cleanup.retained_reading is p.starts[-1][0]
    assert tune.report is earlier_report and tune.last_trial is earlier_trial
    np.testing.assert_array_equal(p.line.get(p.correction.knob_names), previous)


def test_inner_tune_backtracking_reuses_tune_correction(inner):
    p = inner
    p.variance = 0.
    p.tunes.correction_direction = lambda tw, **kw: -3*np.array([tw.qx-.31, tw.qy-.32])
    result = p.run(orbit_tune_feedback=p.combined, max_iterations=1, gains=(.25,))
    trial, = result.report['trials']
    first, second = trial['tunes']['trials']
    assert not first['accepted'] and second['accepted'] and second['gain'] == .5
    assert trial['accepted'] and not result.report['target_met']
    assert trial['tunes'] is p.tune_correction.report
    assert not trial['tunes']['alternate_orbit']
    assert p.draws == 4  # Only the retained tune Twiss becomes a phase acquisition.


def test_stalled_tunes_keep_the_post_orbit_measurement(inner):
    p = inner
    p.variance = 0.
    p.tunes.correction_direction = lambda tw, **kw: np.array([tw.qx-.31, tw.qy-.32])
    result = p.run(orbit_tune_feedback=p.combined, max_iterations=1, gains=(.25,))
    trial, = result.report['trials']
    assert trial['tunes']['status'] == 'stalled' and trial['accepted']
    assert result.retained_reading.draw == p.draws == 3
    assert p.line['tune_x'] == 0.


def test_bpm_bounds_are_checked_after_inner_tunes(inner, monkeypatch):
    p = inner
    def measure(**kwargs):
        tw = p.snapshot().twiss
        if p.line['tune_x'] != 0.:
            tw.by[:] = 101e-6
        return tw
    monkeypatch.setattr(p.line, 'twiss4d', measure)
    result = p.run(orbit_tune_feedback=p.combined, gains=(.25, .125))
    assert result.report['status'] == 'stalled'
    assert all(t['tunes']['target_met'] and not t['accepted'] for t in result.report['trials'])
    assert p.tune_correction.retained_reading is None
    assert p.tune_correction.accepted_knob_values is None
    assert p.tune_correction.report is p.tune_correction.last_trial is None
    assert p.tune_correction.iterations_attempted == p.tune_correction.accepted_steps == 0
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [1., .11, 0., 0.])


@pytest.mark.parametrize('failure', [KeyboardInterrupt, KeyError])
def test_inner_tune_interruption_or_error_restores_all_trims(inner, monkeypatch, failure):
    p = inner
    def fail(**kwargs):
        if p.line['quad'] == 1.:
            return p.snapshot().twiss  # Allow the initial orbit cleanup measurement.
        raise failure('Injected tune failure')
    monkeypatch.setattr(p.line, 'twiss4d', fail)
    if failure is KeyError:
        with pytest.raises(KeyError):
            p.run(orbit_tune_feedback=p.combined, gains=(.25,))
    else:
        result = p.run(orbit_tune_feedback=p.combined, gains=(.25,))
        assert result.report['status'] == 'interrupted'
        assert result.retained_reading.draw == 1
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [1., .11, 0., 0.])


def test_failed_tune_direction_rejects_the_parent_trial(inner):
    p = inner
    p.tunes.correction_direction = lambda tw, **kw: np.array([np.nan, 0.])
    result = p.run(orbit_tune_feedback=p.combined, gains=(.25,))
    assert result.report['status'] == 'stalled'
    assert 'Non-finite' in result.report['trials'][0]['error']
    assert p.tune_correction.retained_reading is None
    np.testing.assert_allclose(p.line.get(p.correction.knob_names), [1., .11, 0., 0.])


def test_tune_alternation_can_be_disabled_and_reenabled(inner):
    p = inner
    p.variance = 0.
    result = p.run(max_iterations=1, gains=(.25,))
    assert not result.report['alternate_tunes'] and 'tunes' not in result.report['trials'][0]
    assert p.line['tune_x'] == 0. and p.tune_correction.report is None
    result = p.run(orbit_tune_feedback=p.combined, max_iterations=1, gains=(.25,))
    assert result.report['trials'][0]['tunes']['target_met']
    assert p.line['tune_x'] != 0.


def test_tune_alternation_requires_a_tune_correction(problem):
    with pytest.raises(ValueError, match='require a tune correction'):
        GlobalOrbitTuneFeedback(problem.measurement, tune_gains=(1.,))


def test_reused_feedback_inherits_gains_per_call(inner):
    p = inner
    p.variance = 0.
    feedback = GlobalOrbitTuneFeedback(p.measurement, tune_correction=p.tune_correction)
    for gain in (.25, .125):
        result = p.run(orbit_tune_feedback=feedback, max_iterations=1, gains=(gain,))
        trial, = result.report['trials']
        assert trial['accepted']
        tune_trial, = trial['tunes']['trials']
        assert tune_trial['gain'] == gain
        assert feedback.tune_gains is None


def test_miswired_feedback_fails_before_any_readout(inner):
    p = inner
    feedback = GlobalOrbitTuneFeedback(p.tune_correction.measurement, tune_correction=p.tune_correction)
    with pytest.raises(ValueError, match='correction measurement'):
        p.run(orbit_tune_feedback=feedback)
    with pytest.raises(ValueError, match='own feedback'):
        p.tune_correction.correct(reading=p.tune_correction.measurement.from_twiss(p.snapshot().twiss),
            gains=(1.,), max_iterations=1, orbit_tune_feedback=feedback)
    assert not p.orbit_calls and p.draws == 0
    assert p.line['quad'] == 1. and p.line['tune_x'] == 0.


def test_inner_tunes_can_run_without_orbit_alternation(inner):
    p = inner
    p.variance = 0.
    feedback = GlobalOrbitTuneFeedback(p.measurement, tune_correction=p.tune_correction,
                                       tune_gains=(1., .5, .25))
    result = p.run(orbit_tune_feedback=feedback, max_iterations=1, gains=(.25,))
    trial, = result.report['trials']
    assert trial['accepted'] and trial['tunes']['target_met']
    assert not p.orbit_calls and result.report['orbit_ready'] is None
    assert p.draws == 2
    assert 'orbit' not in p.correction.knob_names
    np.testing.assert_allclose(p.line.get(['quad', 'orbit', 'tune_x', 'tune_y']), [.5, 0., -.01, 0.], atol=1e-15)


def test_coupling_can_use_the_same_inner_tune_correction(inner):
    p = inner
    module = importlib.import_module('fccee_tuning.corrections.corr_coupling')
    measurement = SyntheticMeasurement(p.line, readout=lambda tw: dict(f1001=tw.quad+0j, f1010=0j))
    optimizer = SimpleNamespace(vary=p.optics.vary,
        reference_reading=measurement.from_twiss(p.snapshot().twiss, ideal=True),
        settings=SimpleNamespace(rescale_tunes=True),
        compute_metrics=lambda tw, **kw: dict(c_minus=tw.c_minus, dy_rms=.1,
            coupling_rms=np.array([abs(tw.quad), 0.]), objective=tw.quad**2+tw.kick**2),
        c_minus_tol=.003, dy_rms_tol=np.inf,
        correction_direction=lambda tw, **kw: np.array([-2*tw.quad]))
    optimizer.goal = partial(module.goal, optimizer)
    correction = Correction(p.line, measurement=measurement, optimizer=optimizer,
                            prepare_fit=module.prepare_fit, validate_reading=module.validate_reading,
                            min_iterations=1)
    feedback = GlobalOrbitTuneFeedback(measurement, orbit_correction=p.cleanup,
        orbit_corrector_strength_weight=100., tune_correction=p.tune_correction, tune_gains=(1., .5))
    result = correction.correct(reading=measurement.from_twiss(p.snapshot().twiss),
        max_iterations=1, gains=(.25,), orbit_tune_feedback=feedback)
    trial, = result.report['trials']
    assert trial['accepted'] and trial['tunes']['target_met']
    assert result.twiss is p.tune_correction.twiss
    assert len(p.orbit_calls) == 2 and p.draws == 0
    np.testing.assert_allclose(p.line.get(correction.knob_names), [.5, .105, -.01, 0.], atol=1e-15)
