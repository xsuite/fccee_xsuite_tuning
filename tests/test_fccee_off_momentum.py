"""Response validation, rejected steps, and isolation from the live machine."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corr_off_momentum as om
from test_fccee_optics_response import optics_problem


def test_initial_closed_orbit_search_retries_at_analysis_start():
    calls = []
    expected = dict(qx=.17, qy=.20, c_minus=.0002, dqx=4., dqy=5., ddqx=0., ddqy=0.)
    def twiss4d(**kwargs):
        calls.append(kwargs)
        if kwargs.get('co_search_at') == 'ipd':
            raise om.xt.twiss.ClosedOrbitSearchError()
        return expected
    result = om.twiss_at(SimpleNamespace(twiss4d=twiss4d), 0.)
    assert result is expected
    assert [kw['co_search_at'] for kw in calls] == ['ipd', None]
    assert {k:v for k,v in calls[0].items() if k != 'co_search_at'} == {
        k:v for k,v in calls[1].items() if k != 'co_search_at'}


def test_seeded_closed_orbit_failure_does_not_restart_the_branch():
    calls = []
    def twiss4d(**kwargs):
        calls.append(kwargs)
        raise om.xt.twiss.ClosedOrbitSearchError()
    orbit = object()
    with pytest.raises(om.xt.twiss.ClosedOrbitSearchError):
        om.twiss_at(SimpleNamespace(twiss4d=twiss4d), .01,
                    SimpleNamespace(particle_on_co=orbit))
    assert len(calls) == 1
    assert calls[0]['co_guess'] is orbit


def test_tune_metrics_use_clean_reference_at_each_momentum():
    class Twiss(dict):
        __getattr__ = dict.__getitem__

    def twiss(qx, qy):
        t = Twiss(qx=qx, qy=qy, c_minus=.001, dqx=0., dqy=0., ddqx=0., ddqy=0.)
        for p in 'xy':
            t.update({p: np.zeros(2), 'd'+p: np.zeros(2),
                      'bet'+p: np.ones(2), 'mu'+p: np.array([0., .1])})
        return t

    problem = object.__new__(om.OffMomentumProblem)
    problem.all_idx = np.array([0, 1])
    problem.settings = replace(om.OffMomentumSettings(), ips=())
    problem.refs = {0.: twiss(170.16, 138.20), .01: twiss(170.19, 138.23)}
    problem.base = {0.: twiss(170.16, 138.20), .01: twiss(170.192, 138.227)}
    metrics = problem.metrics(problem.base)
    assert metrics['0.0']['tune_error_x'] == 0.
    assert metrics['0.0']['tune_error_y'] == 0.
    assert metrics['0.01']['tune_error_x'] == pytest.approx(.002)
    assert metrics['0.01']['tune_error_y'] == pytest.approx(-.003)
    # Keep absolute tunes for the existing protection checks and saved reports.
    assert metrics['0.01']['qx'] == 170.192
    assert metrics['0.01']['qy'] == 138.227


def test_off_momentum_targets_exclude_beta_but_nominal_constraints_retain_it():
    class Twiss(dict):
        __getattr__ = dict.__getitem__

    reference = Twiss(mux=np.array([0., .1, .2]), muy=np.array([0., .2, .4]),
                      qx=.3, qy=.6, dx=np.ones(3), betx=np.ones(3), bety=np.ones(3))
    changed = Twiss({key: np.copy(value) for key, value in reference.items()})
    problem = object.__new__(om.OffMomentumProblem)
    problem.idx = problem.all_idx = np.array([0, 2])
    problem.ip_idx = np.array([1])
    problem.refs = {0.: reference, .01: reference}
    changed.betx[:] *= 2
    changed.bety[:] *= 3
    np.testing.assert_array_equal(problem.core(changed, .01), np.zeros(8))
    assert np.linalg.norm(problem.core(changed, 0.)) > 0
    changed.mux += 7  # Absolute phase origin must not enter the objective.
    changed.muy -= 3
    np.testing.assert_allclose(problem.core(changed, .01), 0., atol=1e-12)
    changed['qx'] += .005
    changed['qy'] -= .01
    changed.dx[:] += .01
    # A tune change also changes the last-to-first BPM phase advance.
    expected = [0., .005/(.002*np.sqrt(2)), 0., -.01/(.002*np.sqrt(2)),
                1/np.sqrt(2), 1/np.sqrt(2), 1., -2.]
    np.testing.assert_allclose(problem.core(changed, .01), expected, atol=1e-12)


@pytest.mark.parametrize('delta', [-.01, .01])
def test_off_momentum_weighted_response_matches_twiss(optics_problem, delta):
    module, line, _ = optics_problem
    module.install_optics_knobs(line)
    reference = line.twiss4d(delta0=delta)
    problem = object.__new__(om.OffMomentumProblem)
    problem.line = line
    problem.refs = problem.base = {delta: reference}
    problem.idx = reference.rows.indices[['qf0', 'driftf1', 'qf3', 'qd5']]
    problem.quads = ['qf0', 'qd3', 'qd7']
    problem.nq = len(problem.quads)
    problem.scales = np.array([.2, .3, .4, 1.])  # Extra global knob is not in this block.
    matrix = problem.analytic_core(delta)
    assert matrix.shape == (3*len(problem.idx)+2, problem.nq)
    for col, magnet in enumerate(problem.quads):
        knob = 'dk1_corr_optimics_' + magnet
        step = 1e-6
        try:
            line[knob] = step*problem.scales[col]
            plus = problem.core(line.twiss4d(delta0=delta), delta)
            line[knob] = -step*problem.scales[col]
            minus = problem.core(line.twiss4d(delta0=delta), delta)
        finally:
            line[knob] = 0.
        numerical = (plus-minus)/(2*step)
        # The uncoupled analytical model is approximate off momentum.
        for rows in (slice(0, 4), slice(4, 8), slice(8, 12), slice(12, 14)):
            error = np.linalg.norm(matrix[rows, col]-numerical[rows])
            assert error/np.linalg.norm(numerical[rows]) < .03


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
