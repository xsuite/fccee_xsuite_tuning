"""Combined skew/orbit acceptance through CouplingOrbitCorrection and 102."""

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
    line.vars.update(skew=1., orbit=0., on_errors=1., on_nonlinear=1.)
    line.metadata.update(commissioning=dict(orbit_recovery_weight=100.),
        correction_knobs=dict(switches=dict(errors='on_errors', nonlinear='on_nonlinear'),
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
        assert prepared == ['x', 'y', 'coupling']
        assert line['on_errors'] == line['on_nonlinear'] == 1.
        return SimpleNamespace(orbit=measure(), report=dict(ready_for_optics=True,
            selected_state=dict(corrector_strength_weight=100.)))
    cleanup.run = run_cleanup
    kwargs = dict(line=line, coupling=coupling, orbit_cleanup=cleanup, twiss=measure(),
        corrector_strength_weight=100., c_minus_tol=.003, max_iterations=10,
        gains=tuple(2.**-i for i in range(1, 10)), rescale_tunes=True, log=lambda *args: None)
    monkeypatch.setattr(xt, 'load', lambda path: line)
    monkeypatch.setattr(line, 'build_tracker', lambda: None)
    monkeypatch.setattr(importlib.import_module('corr_coupling'),
                        'build_coupling_corr_optimizer', lambda **kw: coupling)
    monkeypatch.setattr(importlib.import_module('corr_orbit'),
                        'OrbitMeasurement', lambda line: cleanup.measurement)
    monkeypatch.setattr(importlib.import_module('orbit_cleanup'),
                        'OrbitCleanup', lambda **kw: cleanup)
    saved = []
    monkeypatch.setattr(importlib.import_module('commissioning_io'),
        'save_orbit_cleanup', lambda *args: None)
    monkeypatch.setattr(importlib.import_module('commissioning_io'),
        'save_initial_coupling', lambda line, reference, coupling, result, directory: saved.append(result))

    namespace = {}
    def execute():
        # Configure a temporary script copy through its ordinary constants.
        source = (root / '102_correct_coupling.py').read_text()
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
        assert correction.coupling is coupling and correction.orbit_cleanup is cleanup
        assert namespace['orbit_svds'] == [opt.response.svd for opt in cleanup.optimizers]
        assert namespace['coupling_svd'] is coupling.response.svd
        assert correction.twiss is namespace['twiss']
        assert correction.report is namespace['report'] is namespace['result'].report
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
    second = correction.correct_coupling(
        twiss=current, max_iterations=2, gains=(.5, .25), c_minus_tol=.003,
        rescale_tunes=True)
    assert first.report['status'] == 'converged'
    assert second.report['status'] == 'not_ready' and second.report is correction.report
    assert correction.direction is None and correction.last_trial is None
    assert correction.twiss is current and second.initial_twiss is current
    assert second.report['trials'] == [] and second.report['iterations_attempted'] == 0
    np.testing.assert_array_equal(correction.accepted_knob_values, [.8, .2])
    np.testing.assert_array_equal(p.line.get(correction.knob_names), [.8, .2])
