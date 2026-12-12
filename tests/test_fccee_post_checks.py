"""Check criteria, physics initialization, and failure isolation after correction."""
import json
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xtrack as xt

import post_correction_checks as checks


def test_cooling_uses_final_window_and_rejects_loss_or_missing_data():
    settings = checks.CheckSettings(num_turns=100, final_average_turns=10)
    turns = np.arange(101)
    vertical = np.full(101, .5e-12)
    vertical[-10:] = .4e-12
    counts = np.full(101, 50)
    result = checks.cooling_result(turns, vertical, counts, .5e-12, settings)
    assert result['status'] == 'passed'
    assert result['shrinkage'] == pytest.approx(.2)
    vertical[-10:] = .45e-12
    assert checks.cooling_result(turns, vertical, counts, .5e-12, settings)['status'] == 'not_met'
    vertical[-10:] = .1e-12
    counts[-1] = 49
    assert checks.cooling_result(turns, vertical, counts, .5e-12, settings)['passed'] is None
    counts[-1] = 50
    vertical[-2] = np.nan
    assert checks.cooling_result(turns, vertical, counts, .5e-12, settings)['status'] == 'invalid'
    assert checks.cooling_result(turns[:-10], vertical[:-10], counts[:-10], .5e-12, settings)['status'] == 'invalid'


def test_cooling_bunch_controls_initial_covariance():
    line = xt.Line(elements=[xt.LineSegmentMap(length=100, qx=.31, qy=.32,
        qs=.02, bets=10, betx=3, bety=5, dx=.7, dy=.2)],
        particle_ref=xt.Particles(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV))
    tw0 = line.twiss(chrom=False)
    tw = SimpleNamespace(W_matrix=tw0.W_matrix, particle_on_co=tw0.particle_on_co,
                         eq_gemitt_x=.71e-9, eq_gemitt_zeta=1e-6)
    settings = checks.CheckSettings()
    particles, emittances = checks.cooling_bunch(line, tw, settings)
    np.testing.assert_allclose(emittances, [.71e-9, .5e-12, 1e-6], rtol=1e-6)
    for key in ('x', 'px', 'y', 'py', 'zeta', 'pzeta'):
        assert np.mean(getattr(particles, key)) == pytest.approx(getattr(tw.particle_on_co, key)[0], abs=1e-14)


def test_momentum_failure_is_a_gap_and_other_branch_continues(tmp_path, monkeypatch):
    calls, events = [], []
    def twiss4d(delta0, **kwargs):
        calls.append(delta0)
        if delta0 >= .0006:
            raise ValueError('Unstable')
        return SimpleNamespace(delta=[delta0], particle_on_co=delta0,
                               qx=1.1 + delta0, qy=2.2 + delta0, c_minus=.001)
    line = SimpleNamespace(twiss_default={}, cycle=lambda **kw: None,
        configure_radiation=lambda **kw: None, build_tracker=lambda: None,
        tracker=SimpleNamespace(track_flags=SimpleNamespace()), twiss4d=twiss4d)
    monkeypatch.setattr(xt, 'load', lambda *a, **kw: line)
    monkeypatch.setattr(checks, 'save_figure', lambda fig, *args: plt.close(fig))
    result = checks.momentum_check('unused', tmp_path,
                                  checks.CheckSettings(delta_max=.002, momentum_points=5), events.append)
    assert result['status'] == 'incomplete' and result['valid_points'] == 3
    assert result['points'][0]['delta'] == -.002 and not result['points'][0]['error']
    assert result['points'][-1]['qx'] is None
    assert result['points'][-1]['error'].startswith('Not reached')
    assert min(calls) == -.002 and max(calls) <= .001
    assert events[-1]['completed'] == events[-1]['total'] == 5
    data = np.load(tmp_path/'momentum_scan.npz')
    assert np.isnan(data['qx'][-2:]).all()


def test_runner_saves_failures_and_continues_other_checks(tmp_path, monkeypatch):
    source = tmp_path/'machine.json'
    source.write_text('original machine')
    events, calls = [], []
    monkeypatch.setattr(checks, 'publish', lambda event, data: events.append((event, data)))
    def fail(*args, **kwargs):
        raise ValueError('Optics failed')
    monkeypatch.setattr(checks, 'momentum_check', fail)
    monkeypatch.setattr(checks, 'emittance_check', lambda *args: dict(status='not_met', shrinkage=.1))
    def injection(*args, **kwargs):
        calls.append(kwargs['seed'])
        return dict(status='completed', efficiency=.84)
    monkeypatch.setattr(checks, 'injection_check', injection)
    report = checks.run_checks(source, tmp_path/'checks', seed=1977, correction_status='polishing_incomplete')
    assert source.read_text() == 'original machine' and calls == [1977]
    assert report['status'] == 'needs_attention'
    assert report['correction_status'] == 'polishing_incomplete'
    assert report['checks']['momentum_scan']['status'] == 'failed'
    assert report['checks']['injection_efficiency']['efficiency'] == .84
    saved = json.loads((tmp_path/'checks/summary.json').read_text())
    assert saved == report
    assert events[-1][0] == 'checks_finished'


def test_interrupt_is_published_and_propagates(tmp_path, monkeypatch):
    source = tmp_path/'machine.json'
    source.write_text('{}')
    events = []
    monkeypatch.setattr(checks, 'publish', lambda event, data: events.append((event, data)))
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()
    monkeypatch.setattr(checks, 'injection_check', interrupt)
    with pytest.raises(KeyboardInterrupt):
        checks.run_checks(source, tmp_path/'checks')
    assert events[-1] == ('checks_finished', dict(status='interrupted', correction_status='completed'))
    assert json.loads((tmp_path/'checks/summary.json').read_text())['status'] == 'interrupted'


def test_momentum_initial_orbit_retries_at_analysis_start(tmp_path, monkeypatch):
    starts = []
    def twiss4d(delta0, **kwargs):
        if 'co_search_at' in kwargs:
            starts.append(kwargs['co_search_at'])
        if kwargs.get('co_search_at') == 'ipd':
            raise xt.twiss.ClosedOrbitSearchError()
        return SimpleNamespace(delta=[delta0], particle_on_co=delta0,
                               qx=1.1+delta0, qy=2.2+delta0, c_minus=.001)
    line = SimpleNamespace(twiss_default={}, cycle=lambda **kw: None,
        configure_radiation=lambda **kw: None, build_tracker=lambda: None,
        tracker=SimpleNamespace(track_flags=SimpleNamespace()), twiss4d=twiss4d)
    monkeypatch.setattr(xt, 'load', lambda *a, **kw: line)
    monkeypatch.setattr(checks, 'save_figure', lambda fig, *args: plt.close(fig))
    result = checks.momentum_check('unused', tmp_path,
        checks.CheckSettings(delta_max=.001, momentum_points=3), lambda data: None)
    assert result['status'] == 'completed'
    assert starts == ['ipd', None]


def test_injection_runner_forwards_nominal_reference(tmp_path, monkeypatch):
    captured = {}
    def run_path(path, init_globals):
        captured.update(init_globals['CHECK_CONFIG'])
        return {'summary': dict(surviving_particles=49, efficiency=.98,
                                launch_optics_source='nominal')}
    monkeypatch.setattr(checks.runpy, 'run_path', run_path)
    settings = checks.CheckSettings(injection_nominal_input=str(tmp_path/'nominal.json'))
    result = checks.injection_check(tmp_path/'machine.json', tmp_path/'output', settings,
                                    lambda data: None, seed=42)
    assert captured['nominal_input'] == str(tmp_path/'nominal.json')
    assert captured['num_particles'] == 50 and captured['num_turns'] == 1000
    assert captured['aperture_radius'] == .025
    assert captured['seed'] == 42
    assert result['launch_optics_source'] == 'nominal' and result['status'] == 'completed'
