"""Combined skew/orbit acceptance through CouplingCorrection."""

import importlib
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from measurement_helpers import SyntheticMeasurement, SyntheticOrbitCorrection
from orbit_tune_feedback import GlobalOrbitTuneFeedback
import xtrack as xt


@pytest.fixture
def problem(monkeypatch, temp_context_default_func):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line.vars.update(skew=1., orbit=0., tune_x=0., tune_y=0.,
                     on_errors=1., on_nonlinear=1., on_tune_corr=1.)
    line.metadata.update(commissioning=dict(orbit_recovery_weight=100.),
        correction_knobs=dict(switches=dict(errors='on_errors', nonlinear='on_nonlinear', tunes='on_tune_corr'),
                              tunes=dict(knobs=['tune_x', 'tune_y']),
                              orbit={plane: dict(monitors=['bpm']) for plane in 'xy'}))
    calls, directions = [], []

    def measure(**kwargs):
        assert kwargs.get('chrom', False) is False
        skew, kick = float(line['skew']), float(line['orbit'])
        return SimpleNamespace(skew=skew, kick=kick, qx=.31, qy=.32, f1001=skew+0j, f1010=0j,
            c_minus=.0015-.001*skew, particle_on_co=object(),
            bx=np.zeros(2), by=np.zeros(2), objective=skew**2+kick**2)

    def clean(*, orbit, corrector_strength_weight, require_ready):
        assert require_ready
        assert corrector_strength_weight == 100.
        calls.append(orbit)
        line['orbit'] = .1 + .01 * abs(line['skew'])
        return SimpleNamespace(orbit=measure(), report=dict(ready=True))

    def direction(twiss, **fit_options):
        directions.append(twiss)
        return np.array([-2 * twiss.skew])

    monkeypatch.setattr(line, 'twiss4d', measure)
    measurement = SyntheticMeasurement(line)
    coupling = SimpleNamespace(vary=[SimpleNamespace(name='skew')], response=SimpleNamespace(svd=object()),
        reference_measurement=measurement.from_twiss(measure(), ideal=True),
        correction_direction=direction, objective=lambda tw, **kw: tw.objective,
        compute_metrics=lambda tw: dict(c_minus=tw.c_minus, dy_rms=.1,
                                       coupling_rms=np.array([abs(tw.skew), 0.]), coupling_ip=0., dy_ip=0.),
        c_minus_tol=.003, dy_rms_tol=np.inf)
    coupling.goal = partial(importlib.import_module('corr_coupling').goal, coupling)
    cleanup = SyntheticOrbitCorrection(knob_names=['orbit'], correct=clean,
        measurement=SyntheticMeasurement(line),
        settings=SimpleNamespace(max_bpm_rms=100e-6, max_bpm_abs=2e-3))
    feedback = GlobalOrbitTuneFeedback(measurement, orbit_correction=cleanup,
                                       orbit_corrector_strength_weight=100.)
    kwargs = dict(twiss=measure(), max_iterations=10,
        gains=tuple(2.**-i for i in range(1, 10)), rescale_tunes=True)
    namespace = {}
    def execute():
        correction = importlib.import_module('corr_coupling').CouplingCorrection(
            line=line, measurement=measurement, optimizer=coupling)
        options = {key: kwargs[key] for key in ('max_iterations', 'gains',
            'rescale_tunes')}
        result = correction.correct(measured=measurement.from_twiss(kwargs['twiss']),
                                    orbit_tune_feedback=feedback, **options)
        namespace['correction'] = correction
        assert correction.twiss is result.twiss and correction.report is result.report
        np.testing.assert_array_equal(correction.accepted_knob_values, line.get(correction.knob_names))
        return result

    return SimpleNamespace(execute=execute, line=line, coupling=coupling, cleanup=cleanup, measurement=measurement,
                           calls=calls, directions=directions, kwargs=kwargs, measure=measure,
                           namespace=namespace, feedback=feedback)


def test_acceptance_uses_cleaned_objective_and_rolls_back_both_controls(problem, monkeypatch):
    p = problem
    evaluated = []
    compute = p.coupling.compute_metrics
    def count_metrics(measured):
        evaluated.append(measured)
        return compute(measured)
    monkeypatch.setattr(p.coupling, 'compute_metrics', count_metrics)
    original = p.cleanup.correct
    def clean(**kwargs):
        result = original(**kwargs)
        if len(p.calls) == 2:
            # The first skew trial looks good before orbit cleanup, but bad after.
            p.line['orbit'] = 2.
            result.orbit = p.measure()
        return result
    monkeypatch.setattr(p.cleanup, 'correct', clean)
    result = p.execute()
    assert result.report['status'] == 'converged'
    assert result.report['iterations_attempted'] == 1  # Even though entry C- passes.
    assert len(p.directions) == 1 and len(p.calls) == 3
    assert len(evaluated) == 4  # Input, cleaned baseline, rejected gain, accepted gain.
    assert evaluated[-1] is result.measurement
    correction = p.namespace['correction']
    assert correction.result['initial_objective'] == result.report['baseline']['objective']
    assert result.report['ready'] and result.report['target_met']
    assert 'ready_for_optics' not in result.report and 'coupling_target_met' not in result.report
    correction._goal(result.initial_measurement)
    assert evaluated[-1] is result.initial_measurement
    first, second = result.report['trials']
    assert first['gain'] == .5 and not first['accepted']
    assert second['gain'] == .25 and second['accepted']
    assert p.calls[2].kick == pytest.approx(.11)  # Restored cleaned baseline.
    assert p.calls[2].skew == .5  # Same direction, applied from baseline.
    assert result.twiss.c_minus > p.kwargs['twiss'].c_minus
    assert result.report['after']['dy_rms'] == .1  # Startup has no Dy gate.
    np.testing.assert_allclose(p.line.get(['skew', 'orbit']), [.5, .105])
    np.testing.assert_array_equal(correction.direction, [-2.])
    assert correction.last_trial is correction.history[-1]['trials'][-1]
    assert correction.last_trial['metrics'] is second['after']
    assert p.line['on_errors'] == p.line['on_nonlinear'] == 1.


@pytest.mark.parametrize('interrupt', [False, True])
def test_failed_trials_restore_last_accepted_combined_state(problem, monkeypatch, interrupt):
    p = problem
    p.coupling.c_minus_tol = 0.  # Continue after the first accepted step.
    original = p.cleanup.correct
    def clean(**kwargs):
        if len(p.calls) >= 2:
            p.line['orbit'] = 99.
            if interrupt:
                raise KeyboardInterrupt
            raise ValueError('Orbit search failed')
        return original(**kwargs)
    monkeypatch.setattr(p.cleanup, 'correct', clean)
    result = p.execute()
    assert result.report['status'] == ('interrupted' if interrupt else 'stalled')
    assert result.report['ready']
    np.testing.assert_allclose(p.line.get(['skew', 'orbit']), [0., .1])
    assert result.twiss.skew == 0. and result.twiss.kick == .1
    assert not p.namespace['correction'].last_trial['accepted']
    if not interrupt:
        assert [t['gain'] for t in result.report['trials'][1:]] == list(p.kwargs['gains'])


@pytest.mark.parametrize('failure', ['not_ready', 'exception', 'full_twiss', 'bpm_bounds'])
def test_failed_baseline_cleanup_restores_input(problem, monkeypatch, failure):
    p = problem
    def clean(**kwargs):
        p.line['orbit'] = 99.
        if failure == 'exception':
            raise ValueError('No orbit')
        if failure == 'not_ready' and kwargs['require_ready']:
            raise ValueError('Orbit correction endpoint is outside the BPM bounds')
        return SimpleNamespace(orbit=p.measure(), report=dict(ready=failure != 'not_ready'))
    monkeypatch.setattr(p.cleanup, 'correct', clean)
    original = p.line.twiss4d
    def twiss(**kwargs):
        if p.line['orbit'] != 99.:
            return original(**kwargs)
        if failure == 'full_twiss':
            raise ValueError('Unstable optics')
        tw = original(**kwargs)
        tw.by[:] = 101e-6
        return tw
    monkeypatch.setattr(p.line, 'twiss4d', twiss)
    result = p.execute()
    assert result.report['status'] == 'not_ready'
    assert result.report['orbit_failures'] == (0 if failure == 'bpm_bounds' else 1)
    assert not result.report['ready'] and not p.directions
    np.testing.assert_array_equal(p.line.get(['skew', 'orbit']), [1., 0.])
    assert result.twiss is p.kwargs['twiss']


@pytest.mark.parametrize('failure', ['nonfinite_objective', 'full_twiss'])
def test_bad_trials_are_rejected_without_losing_cleaned_baseline(problem, monkeypatch, failure):
    p = problem
    p.coupling.c_minus_tol = 0.
    if failure == 'nonfinite_objective':
        p.coupling.objective = lambda tw, **kw: tw.objective if tw.skew == 1. else np.nan
    else:
        original = p.line.twiss4d
        def twiss(**kwargs):
            if p.line['skew'] != 1.:
                raise ValueError('Unstable trial optics')
            return original(**kwargs)
        monkeypatch.setattr(p.line, 'twiss4d', twiss)
    result = p.execute()
    assert result.report['status'] == 'stalled' and result.report['ready']
    assert not any(t['accepted'] for t in result.report['trials'])
    assert len(p.directions) == 1
    np.testing.assert_allclose(p.line.get(['skew', 'orbit']), [1., .11])


def test_iteration_limit_retains_endpoint(problem):
    p = problem
    p.coupling.c_minus_tol = 0.
    p.kwargs.update(max_iterations=2)
    p.coupling.correction_direction = lambda tw, **kwargs: np.array([-tw.skew])
    result = p.execute()
    assert result.report['status'] == 'iteration_limit'
    assert result.report['iterations_attempted'] == 2
    assert all(t['accepted'] for t in result.report['trials'])
    np.testing.assert_allclose(p.line.get(['skew', 'orbit']), [.25, .1025])


def test_repeated_call_resets_stage_state_and_uses_supplied_machine(problem, monkeypatch):
    p = problem
    first = p.execute()
    correction = p.namespace['correction']
    p.line.set(['skew', 'orbit'], [.8, .2])
    current = p.measure()
    def fail(**kwargs):
        p.line['orbit'] = 99.
        raise ValueError('No orbit on the changed machine')
    monkeypatch.setattr(p.cleanup, 'correct', fail)
    second = correction.correct(
        measured=p.measurement.from_twiss(current), max_iterations=2, gains=(.5, .25),
        rescale_tunes=True, orbit_tune_feedback=p.feedback)
    assert first.report['status'] == 'converged'
    assert second.report['status'] == 'not_ready' and second.report is correction.report
    assert correction.direction is None and correction.last_trial is None
    assert correction.twiss is current and second.initial_measurement.twiss is current
    assert second.report['trials'] == [] and second.report['iterations_attempted'] == 0
    np.testing.assert_array_equal(correction.accepted_knob_values, [.8, .2])
    np.testing.assert_array_equal(p.line.get(correction.knob_names), [.8, .2])


def test_orbit_alternation_is_optional_and_off_by_default(problem):
    p = problem
    module = importlib.import_module('corr_coupling')
    correction = module.CouplingCorrection(line=p.line, measurement=p.measurement, optimizer=p.coupling)
    result = correction.correct(measured=p.measurement.from_twiss(p.measure()), max_iterations=3, gains=(.5, .25),
        rescale_tunes=True)
    assert result.report['status'] == 'converged'
    assert result.report['iterations_attempted'] == 1
    assert result.report['alternate_orbit'] is False
    assert result.report['orbit_ready'] is None
    assert result.report['orbit_corrector_strength_weight'] is None
    assert not p.calls and len(p.directions) == 1
    assert 'orbit' not in result.report['trials'][0]
    np.testing.assert_array_equal(p.line.get(['skew', 'orbit']), [0., 0.])


def test_alternation_requires_orbit_correction_and_weight(problem):
    p = problem
    for orbit, weight in [(None, 100.), (p.cleanup, None)]:
        with pytest.raises(ValueError, match='requires an orbit correction and a fixed weight'):
            GlobalOrbitTuneFeedback(p.measurement, orbit_correction=orbit,
                                    orbit_corrector_strength_weight=weight)
    np.testing.assert_array_equal(p.line.get(['skew', 'orbit']), [1., 0.])


def test_repeated_coupling_goal_includes_vertical_dispersion(problem):
    p = problem
    module = importlib.import_module('corr_coupling')
    correction = module.CouplingCorrection(p.line, measurement=p.measurement, optimizer=p.coupling)
    p.coupling.dy_rms_tol = .003
    # Entry C- passes, but the repeated loop must still reduce Dy.
    p.coupling.compute_metrics = lambda tw: dict(c_minus=tw.c_minus,
        dy_rms=.01*abs(tw.skew), coupling_rms=np.array([abs(tw.skew), 0.]), coupling_ip=0., dy_ip=0.)
    first = correction.correct(measured=p.measurement.from_twiss(p.measure()), max_iterations=1, gains=(.5,),
        rescale_tunes=True, min_iterations=0)
    assert first.report['iterations_attempted'] == 1 and first.report['target_met']
    second = correction.correct(measured=first.measurement, max_iterations=1, gains=(.5,),
        rescale_tunes=True, min_iterations=0)
    assert second.report['iterations_attempted'] == 0 and not second.report['trials']
    assert second.twiss is first.twiss


def test_orbit_is_cleaned_even_when_coupling_goal_already_passes(problem):
    p = problem
    initial_twiss = p.measure()
    initial_twiss.bx[:] = .003
    correction = importlib.import_module('corr_coupling').CouplingCorrection(
        line=p.line, measurement=p.measurement, optimizer=p.coupling)
    measured = p.measurement.from_twiss(initial_twiss)
    assert p.coupling.goal(measured)
    result = correction.correct(measured=measured, max_iterations=1, gains=(.5,),
        rescale_tunes=True, min_iterations=0, orbit_tune_feedback=p.feedback)
    assert result.report['status'] == 'converged'
    assert result.report['orbit_ready']
    assert len(p.calls) == 1 and not p.directions
    assert p.line['skew'] == 1.
