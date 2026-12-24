"""Independent tune/orbit acceptance and rollback."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from measurement_helpers import SyntheticMeasurement
from orbit_tune_feedback import GlobalOrbitTuneFeedback
import xtrack as xt


@pytest.fixture
def problem(monkeypatch, temp_context_default_func):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('corr_tune')
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line.vars.update(tune_x=1., tune_y=.5, orbit=0., quad=7., skew=3.)
    p = SimpleNamespace(line=line, orbit_calls=[], directions=[], orbit_tune_shift=0.)

    def measure(**kwargs):
        tx, ty, kick = line.get(['tune_x', 'tune_y', 'orbit'])
        return SimpleNamespace(qx=.31+tx+p.orbit_tune_shift*kick, qy=.32+ty,
            particle_on_co=object(), bx=np.zeros(2), by=np.zeros(2))

    def errors(tw):
        return np.array([tw.qx-.31, tw.qy-.32])

    def direction(tw):
        p.directions.append(tw)
        return -errors(tw)

    def clean(*, orbit, corrector_strength_weight, require_ready):
        assert require_ready
        assert corrector_strength_weight == 100.
        p.orbit_calls.append(orbit)
        line['orbit'] = .1+.01*abs(line['tune_x'])
        return SimpleNamespace(orbit=measure(), report=dict(ready=True))

    monkeypatch.setattr(line, 'twiss4d', measure)
    p.optimizer = SimpleNamespace(measurement=module.TuneMeasurement(line), vary=[SimpleNamespace(name=key) for key in ('tune_x', 'tune_y')],
        goal=lambda tw, *, metrics=None: np.all(abs(errors(tw)) < 1e-5),
        compute_metrics=lambda tw: dict(tune_error=errors(tw), objective=sum(errors(tw)**2)), correction_direction=direction)
    p.cleanup = SimpleNamespace(knob_names=['orbit'], correct_orbit_at_fixed_weight=clean,
        measurement=SyntheticMeasurement(line),
        settings=SimpleNamespace(max_bpm_rms=100e-6, max_bpm_abs=2e-3))
    p.correction = module.TuneCorrection(line, tune_optimizer=p.optimizer)
    p.feedback = GlobalOrbitTuneFeedback(p.optimizer.measurement, orbit_correction=p.cleanup,
                                         orbit_corrector_strength_weight=100.)
    p.measure = measure
    p.run = lambda: p.correction.correct(measured=p.optimizer.measurement.from_twiss(measure()),
        max_iterations=1, gains=(1., .5, .25), orbit_tune_feedback=p.feedback)
    return p


def test_tune_acceptance_is_after_orbit_cleanup(problem):
    p = problem
    p.orbit_tune_shift = 1.
    original = p.cleanup.correct_orbit_at_fixed_weight
    def clean(**kwargs):
        result = original(**kwargs)
        if len(p.orbit_calls) == 2:
            p.line['orbit'] = 2.
            result.orbit = p.measure()
        return result
    p.cleanup.correct_orbit_at_fixed_weight = clean
    result = p.run()
    first, second = result.report['trials']
    assert not first['accepted'] and second['accepted']
    assert first['after']['objective'] > first['objective_before']
    assert second['gain'] == .5 and len(p.directions) == 1
    np.testing.assert_allclose(p.line.get(['tune_x', 'tune_y', 'orbit']), [.445, .25, .10445])
    np.testing.assert_array_equal(p.line.get(['quad', 'skew']), [7., 3.])


def test_tune_trials_enforce_bpm_bounds(problem):
    p = problem
    original = p.line.twiss4d
    def measure(**kwargs):
        tw = original(**kwargs)
        if p.line['tune_x'] != 1.:
            tw.by[:] = 101e-6
        return tw
    p.line.twiss4d = measure
    result = p.run()
    assert result.report['status'] == 'stalled'
    assert all(not t['accepted'] for t in result.report['trials'])
    np.testing.assert_array_equal(p.line.get(['tune_x', 'tune_y', 'orbit']), [1., .5, .11])


@pytest.mark.parametrize('failure', [ValueError, KeyboardInterrupt, KeyError])
def test_tune_failure_restores_family_and_orbit_trims(problem, failure):
    p = problem
    original = p.cleanup.correct_orbit_at_fixed_weight
    def clean(**kwargs):
        if p.orbit_calls:
            p.line['orbit'] = 99.
            raise failure('Injected failure')
        return original(**kwargs)
    p.cleanup.correct_orbit_at_fixed_weight = clean
    if failure is KeyError:
        with pytest.raises(KeyError):
            p.run()
    else:
        result = p.run()
        assert result.report['status'] == ('interrupted' if failure is KeyboardInterrupt else 'stalled')
    np.testing.assert_array_equal(p.line.get(['tune_x', 'tune_y', 'orbit']), [1., .5, .11])


def test_tunes_skip_a_satisfied_goal(problem):
    p = problem
    p.line.set(['tune_x', 'tune_y'], [0., 0.])
    result = p.run()
    assert result.report['status'] == 'converged' and not result.report['trials']
    assert not p.orbit_calls and not p.directions


def test_tune_correction_without_orbit(problem):
    p = problem
    module = importlib.import_module('corr_tune')
    correction = module.TuneCorrection(p.line, tune_optimizer=p.optimizer)
    result = correction.correct(measured=p.optimizer.measurement.from_twiss(p.measure()), max_iterations=1, gains=(1.,))
    assert result.report['tune_target_met'] and result.report['orbit_ready'] is None
    assert not p.orbit_calls
    np.testing.assert_allclose(p.line.get(['tune_x', 'tune_y', 'orbit']), [0., 0., 0.], atol=1e-15)
