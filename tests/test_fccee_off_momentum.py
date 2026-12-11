"""Response validation, rejected steps, and isolation from the live machine."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corr_off_momentum as om


class Line:
    def __init__(self):
        self.values = dict(a=0., b=0., global_knob=0., untouched=17.)
        self.config = {'radiation': 'mean'}

    def __getitem__(self, key):
        return self.values[key]

    def __setitem__(self, key, value):
        self.values[key] = value

    def set(self, keys, values=None):
        self.values.update(keys if isinstance(keys, dict) else zip(keys, values))

    def get(self, keys):
        return [self.values[key] for key in keys]

    def to_json(self, path):
        Path(path).write_text(json.dumps(self.values))


@pytest.mark.parametrize('failure', [None, RuntimeError, KeyboardInterrupt])
def test_transfer_only_successful_knobs(tmp_path, monkeypatch, failure):
    live, analysis = Line(), Line()
    events = []
    monkeypatch.setattr(om, 'publish', lambda event, **data: events.append((event, data)))
    monkeypatch.setattr(om.xt, 'load', lambda *a, **kw: analysis)

    class Problem:
        def __init__(self, line, settings, report, save):
            assert line is analysis
            self.initial, self.v0, self.knobs = {}, np.array([1.]), ['a']
            self.report = report

        def solve(self, folder):
            analysis.set(dict(a=2., untouched=100.))
            analysis.config.clear()
            if failure:
                raise failure('test failure')
            self.report.update(accepted_iterations=1, final={'0.0': {}}, final_objective=.5)
            return ['a'], [2.]

    monkeypatch.setattr(om, 'OffMomentumProblem', Problem)
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            om.run_off_momentum_correction(live, tmp_path)
    else:
        om.run_off_momentum_correction(live, tmp_path)
    report = json.loads((tmp_path/'summary.json').read_text())
    assert report['status'] == {None: 'completed', RuntimeError: 'failed', KeyboardInterrupt: 'interrupted'}[failure]
    assert live['a'] == (0. if failure else 2.)
    assert live['untouched'] == 17. and live.config == {'radiation': 'mean'}
    assert json.loads((tmp_path/'before_machine.json.gz').read_text())['a'] == 0.
    assert events[-1][0] == 'off_momentum_finished'
    assert 'iterations' not in events[-1][1]['result']


def test_incomplete_correction_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(om.xt, 'load', lambda *a, **kw: pytest.fail('Unexpected load'))
    result = om.run_off_momentum_correction(Line(), tmp_path, correction_status='polishing_incomplete')
    assert result['status'] == 'skipped' and not result['applied']
    assert not (tmp_path/'before_machine.json.gz').exists()


@pytest.mark.parametrize('broken', ['wrong', 'nonfinite', 'exception', None])
def test_hybrid_fallback_is_per_momentum_and_restores_probes(monkeypatch, broken):
    problem = object.__new__(om.OffMomentumProblem)
    problem.line = Line()
    problem.settings = replace(om.OffMomentumSettings(), offsets=(-.01, 0., .01))
    problem.knobs, problem.original, problem.scales = ['a', 'b', 'global_knob'], np.zeros(3), np.ones(3)
    problem.nq = 2
    ds = problem.settings.offsets
    problem.slices = {d: slice(2*i, 2*i+2) for i, d in enumerate(ds)}
    problem.constraints_slice = slice(6, None)
    matrices = {d: np.array([[1.+d, 2., 3.], [3., -2.+d, 1.]]) for d in ds}
    problem.base = {d: np.ones(2) for d in ds}
    problem.core = lambda t, d: t
    problem.vector = lambda tws: np.r_[np.concatenate([tws[d] for d in ds]), tws[0.][0]]
    problem.v0 = problem.vector(problem.base)
    problem.report = {'response_checks': []}
    problem.save = lambda: None
    problem.progress = lambda *a, **kw: None
    monkeypatch.setattr(om, 'twiss_at', lambda line, d, seed=None: np.ones(2)+matrices[d]@np.array(line.get(problem.knobs)))

    def analytic(d):
        if d < 0 and broken:
            if broken == 'exception':
                raise ValueError('unavailable analytic block')
            return matrices[d][:, :2]*(2. if broken == 'wrong' else np.nan)
        return matrices[d][:, :2]

    problem.analytic_core = analytic
    response = problem.calibrate()
    expected = np.vstack([*(matrices[d] for d in ds), matrices[0.][0]])
    np.testing.assert_allclose(response, expected, atol=1e-12)
    assert problem.report['response_modes']['-0.01'] == ('numerical_fallback' if broken else 'analytical')
    assert problem.report['response_modes']['0.01'] == 'analytical'
    assert problem.line.get(problem.knobs) == [0., 0., 0.]
    json.dumps(problem.report, allow_nan=False)


def test_solver_retains_last_accepted_step_after_guard_rejections(tmp_path, monkeypatch):
    problem = object.__new__(om.OffMomentumProblem)
    problem.line = Line()
    problem.settings = replace(om.OffMomentumSettings(), offsets=(0.,), gains=(1., .5), max_iterations=5)
    problem.knobs, problem.original, problem.scales = ['a'], np.zeros(1), np.ones(1)
    problem.base = {0.: 0.}
    problem.v0 = np.array([-3.])
    problem.report = {'iterations': []}
    problem.save = lambda: None
    problem.progress = lambda *a, **kw: None
    problem.calibrate = lambda: np.ones((1, 1))
    problem.vector = lambda tws: np.array([tws[0.]-3.])
    problem.metrics = lambda tws: dict(value=tws[0.])
    problem.violations = lambda metrics: ['on-momentum guard'] if metrics['value'] > 2. else []
    monkeypatch.setattr(om, 'twiss_at', lambda line, *a: line['a'])
    knobs, values = problem.solve(tmp_path)
    assert knobs == ['a'] and values[0] == problem.line['a'] == 2.
    assert problem.report['accepted_iterations'] == 2
    assert problem.report['stop_reason'] == 'no_acceptable_step'
    assert problem.report['final_objective'] == 1.
    trials = problem.report['iterations'][-1]['trials']
    assert all(t['objective'] < 1. and t['failed_guards'] for t in trials)


@pytest.mark.parametrize('options', [dict(response_mode='unknown'), dict(offsets=(0., .01)),
                                    dict(response_step=0.), dict(gains=(2.,))])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        replace(om.OffMomentumSettings(), **options).validate()


@pytest.mark.parametrize('failure', [RuntimeError, KeyboardInterrupt, OSError])
def test_failed_transfer_or_final_save_restores_input(tmp_path, monkeypatch, failure):
    live = Line()
    original_set = live.set
    failed_once = False
    def interrupted_set(keys, values=None):
        nonlocal failed_once
        original_set(keys, values)
        if not failed_once and failure is not OSError:
            failed_once = True
            raise failure('Partial transfer')
    live.set = interrupted_set
    monkeypatch.setattr(om.xt, 'load', lambda *a, **kw: Line())

    class Problem:
        def __init__(self, line, settings, report, save):
            self.initial, self.v0, self.knobs = {'baseline': 1.}, np.array([2.]), ['a']
            self.report = report
            report.update(initial=self.initial, initial_knobs=[0.], initial_objective=4.)
        def solve(self, folder):
            self.report.update(accepted_iterations=1, final={'candidate': 2.}, final_knobs=[2.], final_objective=1.)
            return ['a'], [2.]

    monkeypatch.setattr(om, 'OffMomentumProblem', Problem)
    original_save = om.save_report
    def failing_save(path, report):
        if failure is OSError and report['status'] == 'completed':
            raise OSError('Disk full')
        original_save(path, report)
    monkeypatch.setattr(om, 'save_report', failing_save)
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            om.run_off_momentum_correction(live, tmp_path)
        report = json.loads((tmp_path/'summary.json').read_text())
    else:
        report = om.run_off_momentum_correction(live, tmp_path)
    assert live['a'] == 0.
    assert not report['applied']
    assert report['final'] == {'baseline': 1.} and report['final_objective'] == 4.
    assert report['status'] == ('interrupted' if failure is KeyboardInterrupt else 'failed')
