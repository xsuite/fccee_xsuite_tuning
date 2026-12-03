"""Combined skew/orbit acceptance through CouplingCorrection and 102."""

import importlib
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt


@pytest.fixture
def problem(monkeypatch, temp_context_default_func, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line.vars.update(skew=1., orbit=0., tune_x=0., tune_y=0.,
                     on_errors=1., on_nonlinear=1., on_tune_corr=1.)
    line.metadata.update(commissioning=dict(orbit_recovery_weight=100.),
        correction_knobs=dict(switches=dict(errors='on_errors', nonlinear='on_nonlinear', tunes='on_tune_corr'),
                              tunes=dict(knobs=['tune_x', 'tune_y']),
                              orbit={plane: dict(monitors=['bpm']) for plane in 'xy'}))
    calls, directions, prepared = [], [], []

    class Response:
        def __init__(self, name):
            self.name = name
            self.cached = None

        @property
        def svd(self):
            if self.cached is None:
                prepared.append(self.name)
                self.cached = object()
            return self.cached

    def measure(**kwargs):
        assert kwargs.get('chrom', False) is False
        skew, kick = float(line['skew']), float(line['orbit'])
        return SimpleNamespace(skew=skew, kick=kick, qx=.31, qy=.32,
            c_minus=.0015-.001*skew, particle_on_co=object(),
            bx=np.zeros(2), by=np.zeros(2), objective=skew**2+kick**2)

    def clean(*, orbit, corrector_strength_weight):
        assert corrector_strength_weight == 100.
        calls.append(orbit)
        line['orbit'] = .1 + .01 * abs(line['skew'])
        return SimpleNamespace(orbit=measure(), report=dict(ready=True))

    def direction(twiss, *, rescale_tunes):
        assert rescale_tunes
        directions.append(twiss)
        return np.array([-2 * twiss.skew])

    monkeypatch.setattr(line, 'twiss4d', measure)
    coupling = SimpleNamespace(vary=[SimpleNamespace(name='skew')], response=Response('coupling'),
        correction_direction=direction, objective=lambda tw: tw.objective,
        compute_metrics=lambda tw: dict(c_minus=tw.c_minus, dy_rms=.1,
                                       coupling_rms=np.array([abs(tw.skew), 0.])))
    cleanup = SimpleNamespace(knob_names=['orbit'], correct_orbit_at_fixed_weight=clean,
        optimizers=[SimpleNamespace(response=Response(plane)) for plane in 'xy'],
        measurement=SimpleNamespace(from_twiss=lambda tw: tw, run=measure),
        settings=SimpleNamespace(max_bpm_rms=100e-6, max_bpm_abs=2e-3))
    def run_cleanup():
        assert prepared == ['x', 'y', 'coupling', 'optics', 'tunes']
        assert line['on_errors'] == line['on_nonlinear'] == 1.
        return SimpleNamespace(orbit=measure(), report=dict(ready_for_optics=True,
            selected_state=dict(corrector_strength_weight=100.)))
    cleanup.run = run_cleanup
    kwargs = dict(line=line, coupling=coupling, orbit_cleanup=cleanup, twiss=measure(),
        orbit_corrector_strength_weight=100., c_minus_tol=.003, max_iterations=10,
        gains=tuple(2.**-i for i in range(1, 10)), rescale_tunes=True, log=lambda *args: None)
    monkeypatch.setattr(xt, 'load', lambda path: line)
    monkeypatch.setattr(line, 'build_tracker', lambda: None)
    monkeypatch.setattr(importlib.import_module('corr_coupling'),
                        'build_coupling_corr_optimizer', lambda **kw: coupling)
    monkeypatch.setattr(importlib.import_module('corr_orbit'),
                        'OrbitMeasurement', lambda line: cleanup.measurement)
    monkeypatch.setattr(importlib.import_module('orbit_cleanup'),
                        'OrbitCleanup', lambda **kw: cleanup)
    optics = SimpleNamespace(response=Response('optics'), compute_metrics=lambda measured: {},
                             print_metrics=lambda measured: None)
    monkeypatch.setattr(importlib.import_module('corr_optics'), 'PhaseOpticsMeasurement',
                        lambda **kw: SimpleNamespace(from_twiss=lambda tw: tw))
    monkeypatch.setattr(importlib.import_module('corr_optics'),
                        'build_phase_optics_corr_optimizer', lambda **kw: optics)
    monkeypatch.setattr(importlib.import_module('corr_tune'), 'build_tune_corr_optimizer',
                        lambda **kw: SimpleNamespace(response=Response('tunes')))
    saved = []
    monkeypatch.setattr(importlib.import_module('commissioning_io'),
        'save_orbit_cleanup', lambda *args: None)
    monkeypatch.setattr(importlib.import_module('commissioning_io'),
        'save_initial_coupling', lambda line, reference, coupling, result, directory: saved.append(result))

    namespace = {}
    def execute():
        # Configure a temporary script copy through its ordinary constants.
        source = (root / '102_correct_coupling.py').read_text()
        # Exercise the script through the coupling checkpoint; optics has its own tests.
        source = source.split('# Alternate coupling and optics,')[0]
        source = source.replace('COUPLING_SETTINGS.c_minus_tol = 0.003',
                                f'COUPLING_SETTINGS.c_minus_tol = {kwargs["c_minus_tol"]}')
        source = source.replace('MAX_ITERATIONS = 10', f'MAX_ITERATIONS = {kwargs["max_iterations"]}')
        source = source.replace('SHOW_PLOTS = True', 'SHOW_PLOTS = False')
        script = tmp_path / '102_correct_coupling.py'
        script.write_text(source)
        namespace.update(runpy.run_path(str(script)))
        kwargs['twiss'] = namespace['initial_twiss']
        assert namespace['line'] is line and namespace['coupling'] is coupling
        assert namespace['twiss'] is namespace['result'].twiss
        correction = namespace['correction']
        assert correction.coupling_optimizer is coupling and correction.orbit_correction is cleanup
        assert namespace['orbit_svds'] == [opt.response.svd for opt in cleanup.optimizers]
        assert namespace['coupling_svd'] is coupling.response.svd
        assert namespace['optics_svd'] is optics.response.svd
        assert correction.twiss is namespace['twiss']
        assert correction.report is namespace['report'] is namespace['result'].report
        assert not correction.report['alternate_tunes']
        np.testing.assert_array_equal(correction.accepted_knob_values, line.get(correction.knob_names))
        assert saved[-1] is namespace['result']
        return namespace['result']

    return SimpleNamespace(execute=execute, line=line, coupling=coupling, cleanup=cleanup,
                           calls=calls, directions=directions, kwargs=kwargs, measure=measure,
                           namespace=namespace)


def test_acceptance_uses_cleaned_objective_and_rolls_back_both_controls(problem, monkeypatch):
    p = problem
    original = p.cleanup.correct_orbit_at_fixed_weight
    def clean(**kwargs):
        result = original(**kwargs)
        if len(p.calls) == 2:
            # The first skew trial looks good before orbit cleanup, but bad after.
            p.line['orbit'] = 2.
            result.orbit = p.measure()
        return result
    monkeypatch.setattr(p.cleanup, 'correct_orbit_at_fixed_weight', clean)
    result = p.execute()
    assert result.report['status'] == 'converged'
    assert result.report['iterations_attempted'] == 1  # Even though entry C- passes.
    assert len(p.directions) == 1 and len(p.calls) == 3
    first, second = result.report['trials']
    assert first['gain'] == .5 and not first['accepted']
    assert second['gain'] == .25 and second['accepted']
    assert p.calls[2].kick == pytest.approx(.11)  # Restored cleaned baseline.
    assert p.calls[2].skew == .5  # Same direction, applied from baseline.
    assert result.twiss.c_minus > p.kwargs['twiss'].c_minus
    assert result.report['after']['dy_rms'] == .1  # Startup has no Dy gate.
    np.testing.assert_allclose(p.line.get(['skew', 'orbit']), [.5, .105])
    correction = p.namespace['correction']
    np.testing.assert_array_equal(correction.direction, [-2.])
    assert correction.last_trial is second
    assert p.line['on_errors'] == p.line['on_nonlinear'] == 1.


@pytest.mark.parametrize('interrupt', [False, True])
def test_failed_trials_restore_last_accepted_combined_state(problem, monkeypatch, interrupt):
    p = problem
    p.kwargs['c_minus_tol'] = 0.  # Continue after the first accepted step.
    original = p.cleanup.correct_orbit_at_fixed_weight
    def clean(**kwargs):
        if len(p.calls) >= 2:
            p.line['orbit'] = 99.
            if interrupt:
                raise KeyboardInterrupt
            raise ValueError('Orbit search failed')
        return original(**kwargs)
    monkeypatch.setattr(p.cleanup, 'correct_orbit_at_fixed_weight', clean)
    result = p.execute()
    assert result.report['status'] == ('interrupted' if interrupt else 'stalled')
    assert result.report['ready_for_optics']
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
        return SimpleNamespace(orbit=p.measure(), report=dict(ready=failure != 'not_ready'))
    monkeypatch.setattr(p.cleanup, 'correct_orbit_at_fixed_weight', clean)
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
    assert not result.report['ready_for_optics'] and not p.directions
    np.testing.assert_array_equal(p.line.get(['skew', 'orbit']), [1., 0.])
    assert result.twiss is p.kwargs['twiss']


@pytest.mark.parametrize('failure', ['nonfinite_objective', 'full_twiss'])
def test_bad_trials_are_rejected_without_losing_cleaned_baseline(problem, monkeypatch, failure):
    p = problem
    p.kwargs['c_minus_tol'] = 0.
    if failure == 'nonfinite_objective':
        p.coupling.objective = lambda tw: tw.objective if tw.skew == 1. else np.nan
    else:
        original = p.line.twiss4d
        def twiss(**kwargs):
            if p.line['skew'] != 1.:
                raise ValueError('Unstable trial optics')
            return original(**kwargs)
        monkeypatch.setattr(p.line, 'twiss4d', twiss)
    result = p.execute()
    assert result.report['status'] == 'stalled' and result.report['ready_for_optics']
    assert not any(t['accepted'] for t in result.report['trials'])
    assert len(p.directions) == 1
    np.testing.assert_allclose(p.line.get(['skew', 'orbit']), [1., .11])


def test_iteration_limit_retains_endpoint(problem):
    p = problem
    p.kwargs.update(c_minus_tol=0., max_iterations=2)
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
    monkeypatch.setattr(p.cleanup, 'correct_orbit_at_fixed_weight', fail)
    second = correction.correct(
        twiss=current, max_iterations=2, gains=(.5, .25), c_minus_tol=.003,
        rescale_tunes=True, alternate_orbit=True, orbit_corrector_strength_weight=100.)
    assert first.report['status'] == 'converged'
    assert second.report['status'] == 'not_ready' and second.report is correction.report
    assert correction.direction is None and correction.last_trial is None
    assert correction.twiss is current and second.initial_twiss is current
    assert second.report['trials'] == [] and second.report['iterations_attempted'] == 0
    np.testing.assert_array_equal(correction.accepted_knob_values, [.8, .2])
    np.testing.assert_array_equal(p.line.get(correction.knob_names), [.8, .2])


@pytest.mark.parametrize('supply_orbit', [False, True])
def test_orbit_alternation_is_optional_and_off_by_default(problem, supply_orbit):
    p = problem
    module = importlib.import_module('corr_coupling')
    correction = module.CouplingCorrection(line=p.line, coupling_optimizer=p.coupling,
        orbit_correction=p.cleanup if supply_orbit else None, log=lambda *args: None)
    result = correction.correct(twiss=p.measure(), max_iterations=3, gains=(.5, .25),
        c_minus_tol=.003, rescale_tunes=True)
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
    module = importlib.import_module('corr_coupling')
    for orbit, weight in [(None, 100.), (p.cleanup, None)]:
        correction = module.CouplingCorrection(line=p.line, coupling_optimizer=p.coupling,
                                               orbit_correction=orbit)
        with pytest.raises(ValueError, match='requires an orbit correction and a fixed weight'):
            correction.correct(twiss=p.measure(), max_iterations=1, gains=(.5,),
                c_minus_tol=.003, rescale_tunes=True, alternate_orbit=True,
                orbit_corrector_strength_weight=weight)
    np.testing.assert_array_equal(p.line.get(['skew', 'orbit']), [1., 0.])


def test_repeated_coupling_goal_includes_vertical_dispersion(problem):
    p = problem
    module = importlib.import_module('corr_coupling')
    correction = module.CouplingCorrection(p.line, coupling_optimizer=p.coupling,
                                           log=lambda *args: None)
    # Entry C- passes, but the repeated loop must still reduce Dy.
    p.coupling.compute_metrics = lambda tw: dict(c_minus=tw.c_minus,
        dy_rms=.01*abs(tw.skew), coupling_rms=np.array([abs(tw.skew), 0.]))
    first = correction.correct(twiss=p.measure(), max_iterations=1, gains=(.5,),
        c_minus_tol=.003, dispersion_rms_tol=.003, rescale_tunes=True, min_iterations=0)
    assert first.report['iterations_attempted'] == 1 and first.report['coupling_target_met']
    second = correction.correct(twiss=first.twiss, max_iterations=1, gains=(.5,),
        c_minus_tol=.003, dispersion_rms_tol=.003, rescale_tunes=True, min_iterations=0)
    assert second.report['iterations_attempted'] == 0 and not second.report['trials']
    assert second.twiss is first.twiss
