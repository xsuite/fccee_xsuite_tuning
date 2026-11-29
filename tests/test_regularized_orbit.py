"""Total-strength ridge solve, SVD reuse, and measured-orbit acceptance."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xdeps as xd


class StubLine(dict):
    def set(self, values):
        self.update(values)


@pytest.fixture
def problem(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('corr_orbit')

    def build(matrix, *, bpm_scale=1., kick_scale=1.):
        matrix = np.asarray(matrix, dtype=float)
        m, n = matrix.shape
        line = StubLine({f'k{i}': 0. for i in range(n)})
        line.env = line
        monitors = [f'b{i}' for i in range(m)]
        alignment = {}
        for name in monitors:
            alignment[name] = {}
            for field in ('shift_x', 'shift_y', 'rot_s_rad'):
                variable = f'{name}_{field}'
                line[variable] = 0.
                alignment[name][field] = variable
        line.metadata = dict(
            correction_knobs={'orbit': {'x': dict(monitors=monitors,
                knobs=[f'k{i}' for i in range(n)], correctors=[f'c{i}' for i in range(n)])}},
            tuning_errors=dict(bpm_alignment_variables=alignment))
        reference = xd.Table(dict(name=np.array(monitors)), col_names=['name'])
        monkeypatch.setattr(module, 'orbit_response', lambda *args: matrix.copy())
        correction = module.RegularizedOrbitCorrection(
            line, reference, plane='x', bpm_scale=bpm_scale, kick_scale=kick_scale)
        tw = SimpleNamespace(x=np.zeros(m), y=np.zeros(m), particle_on_co=object())
        return module, line, correction, tw

    return build


def test_ridge_matches_augmented_lstsq_and_reuses_svd(problem, monkeypatch):
    rng = np.random.default_rng(9)
    matrix = rng.normal(size=(4, 6))
    bpm_scale = np.array([1., 2., .5, 3.])
    kick_scale = np.array([1., .4, 2., .7, 3., 1.2])
    calls = []
    real_svd = np.linalg.svd

    def count_svd(*args, **kwargs):
        calls.append(args[0].shape)
        return real_svd(*args, **kwargs)

    monkeypatch.setattr(np.linalg, 'svd', count_svd)
    _, line, correction, tw = problem(matrix, bpm_scale=bpm_scale, kick_scale=kick_scale)
    scaled = matrix * kick_scale[None, :] / bpm_scale[:, None]
    for penalty in [.001, .1, 1., 100.]:
        old = rng.normal(size=6)
        line.set(dict(zip(correction.knobs, old)))
        tw.x = rng.normal(size=4)
        rhs = scaled @ (old / kick_scale) - tw.x / bpm_scale
        augmented = np.vstack([scaled, np.sqrt(penalty) * np.eye(6)])
        expected = kick_scale * np.linalg.lstsq(
            augmented, np.r_[rhs, np.zeros(6)], rcond=None)[0]
        np.testing.assert_allclose(old + correction.correction(tw, penalty),
                                   expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(correction.strengths(), old)
    assert len(calls) == correction.svd_count == 1


def test_inherited_null_space_kicks_are_removed(problem):
    _, line, correction, tw = problem([[1., 1., 0.]])
    old = np.array([2., -2., 3.])
    line.set(dict(zip(correction.knobs, old)))
    np.testing.assert_allclose(correction.correction(tw, .1), -old, atol=1e-14)


def test_penalty_scan_reduces_total_strength_with_measured_acceptance(problem):
    module, line, correction, tw = problem([[1., 1., 0.]])
    line.set(dict(zip(correction.knobs, [2., -1., 8.])))

    def measure(**kwargs):
        return SimpleNamespace(x=np.array([line['k0'] + line['k1'] - 1.]),
                               y=np.zeros(1), particle_on_co=object())

    line.twiss4d = measure
    after, history = module.cleanup_closed_orbit(
        line, [correction], [.01, .1, 1.], initial_twiss=tw,
        max_bpm_rms=10., max_bpm_abs=10., log=lambda _: None)
    assert len(history) == 3
    assert line['k2'] == pytest.approx(0.)
    np.testing.assert_allclose([line['k0'], line['k1']], [1/3, 1/3], atol=1e-12)
    np.testing.assert_allclose(after.x, [-1/3], atol=1e-12)
    assert all(it['objective_after'] < it['objective_before']
               for stage in history for it in stage['iterations'])
    assert correction.svd_count == 1


@pytest.mark.parametrize('failure', ['twiss', 'bpm_bound', 'optics_guard'])
def test_rejected_cleanup_restores_every_knob(problem, failure):
    module, line, correction, tw = problem([[1., 1., 0.]])
    old = np.array([2., -2., 3.])
    line.set(dict(zip(correction.knobs, old)))

    def reject(**kwargs):
        if failure == 'twiss':
            raise ValueError('Unstable one-turn matrix')
        # Objective and RMS bound pass, but the individual BPM bound fails.
        return SimpleNamespace(x=np.array([.01 if failure == 'bpm_bound' else 0.]),
                               y=np.zeros(1), particle_on_co=object())

    line.twiss4d = reject
    after, history = module.cleanup_closed_orbit(
        line, [correction], [.1], initial_twiss=tw, min_step=.125,
        max_bpm_rms=1., max_bpm_abs=2e-3,
        accept_trial=(lambda before, after: False) if failure == 'optics_guard' else None,
        log=lambda _: None)
    assert after is tw
    np.testing.assert_array_equal(correction.strengths(), old)
    assert history[0]['iterations'] == []
    assert history[0]['stop_reason'] == 'no_acceptable_step'


def test_cleanup_acceptance_does_not_use_true_orbit_away_from_bpms(problem):
    module, line, correction, tw = problem([[1., 1., 0.]])
    line.set(dict(zip(correction.knobs, [2., -2., 3.])))
    # Only row zero is a BPM. The large true orbit in row one is unobserved.
    trial = SimpleNamespace(x=np.array([0., 10.]), y=np.array([0., -10.]),
                            particle_on_co=object())
    line.twiss4d = lambda **kwargs: trial
    after, history = module.cleanup_closed_orbit(
        line, [correction], [.1], initial_twiss=tw, log=lambda _: None)
    assert after is trial
    assert history[0]['iterations']
    assert correction.metrics(after)['bpm_max'] == 0.


@pytest.mark.parametrize('reading_exceeds_bound', [False, True])
def test_peak_bound_uses_bpm_offset_and_roll(problem, reading_exceeds_bound):
    module, line, correction, tw = problem([[1., 1., 0.]])
    line.set(dict(zip(correction.knobs, [2., -2., 3.])))
    line['b0_rot_s_rad'] = np.pi/2
    line['b0_shift_y'] = .01
    # Horizontal BPM reads laboratory y minus its offset after a 90-degree roll.
    # Either true coordinates are zero but the reading is too large, or true
    # y is large and the reading is zero. Acceptance must follow the reading.
    trial = SimpleNamespace(x=np.zeros(1),
        y=np.array([0. if reading_exceeds_bound else .01]), particle_on_co=object())
    line.twiss4d = lambda **kwargs: trial
    after, history = module.cleanup_closed_orbit(
        line, [correction], [.1], initial_twiss=tw,
        max_bpm_rms=1., max_bpm_abs=.002, log=lambda _: None)
    assert bool(history[0]['iterations']) is not reading_exceeds_bound
    assert after is (tw if reading_exceeds_bound else trial)


@pytest.mark.parametrize('scale', [0., -1., np.nan, np.inf])
def test_invalid_scales_rejected(problem, scale):
    with pytest.raises(ValueError, match='scales'):
        problem([[1.]], kick_scale=scale)


def test_injected_bpm_alignment_changes_readings_not_response(problem, monkeypatch):
    module, line, initial, tw = problem([[1., 2.], [3., 5.]])
    reference = xd.Table(dict(name=np.array(initial.monitor_names)), col_names=['name'])
    line['b0_rot_s_rad'] = .4
    line['b0_shift_x'] = .2
    line['b1_rot_s_rad'] = -.3
    # Response construction must not even read the simulated alignment values.
    with monkeypatch.context() as patch:
        patch.setattr(module, 'monitor_alignment', lambda _: pytest.fail('Alignment leaked into response'))
        rebuilt = module.RegularizedOrbitCorrection(line, reference, plane='x', bpm_scale=1., kick_scale=1.)
    np.testing.assert_array_equal(rebuilt.response, initial.response)
    np.testing.assert_array_equal(rebuilt.singular_values, initial.singular_values)
    tw.x, tw.y = np.array([.7, .8]), np.array([.9, 1.])
    np.testing.assert_allclose(module.orbit_error(rebuilt, tw),
        [(.7-.2)*np.cos(.4)+.9*np.sin(.4), .8*np.cos(-.3)+np.sin(-.3)])


@pytest.mark.parametrize('max_penalty_trials', [4, 12])
def test_adaptive_cleanup_selects_target_state_and_reuses_svd(problem, monkeypatch, max_penalty_trials):
    module, line, correction, tw = problem([[1., 1., 0.]])
    line.set(dict(zip(correction.knobs, [2., -1., 8.])))
    def measure(**kwargs):
        return SimpleNamespace(x=np.array([line['k0']+line['k1']-1.]),
                               y=np.zeros(1), particle_on_co=object())
    line.twiss4d = measure
    monkeypatch.setattr(np.linalg, 'svd', lambda *a, **kw: pytest.fail('Repeated SVD'))
    after, report = module.clean_initial_orbit(
        line, [correction], initial_twiss=measure(), target_bpm_rms=.1,
        max_bpm_rms=.5, max_bpm_abs=1., max_penalty_trials=max_penalty_trials,
        log=lambda _: None)
    assert report['ready_for_optics'] and report['target_met']
    assert report['stop_reason'] == ('penalty_budget' if max_penalty_trials == 4
                                     else 'penalty_bracket_converged')
    assert abs(after.x[0]) <= .1
    assert line['k2'] == pytest.approx(0.)
    # Exact constrained minimum is k0=k1=.45, norm^2=.405.
    assert .405 <= report['total_trim_squared'] <= (.46 if max_penalty_trials == 4 else .42)
    np.testing.assert_allclose(after.x, measure().x)
    if max_penalty_trials == 4:
        assert report['selected_state']['stage'] < len(report['history'])-1
    assert correction.svd_count == 1
    assert report['iterations_attempted'] <= 90
    assert len(report['history']) <= 12


@pytest.mark.parametrize('initial_rms,ready,target', [(.02, True, True),
                                                     (.075, True, False),
                                                     (.2, False, False)])
def test_stalled_cleanup_restores_input_and_classifies_readiness(problem, initial_rms, ready, target):
    module, line, correction, tw = problem([[1., 0.]])
    line.set({'k0': 1., 'k1': 2.})
    tw.x[:] = initial_rms
    def reject(**kwargs):
        raise ValueError('Unstable trial')
    line.twiss4d = reject
    after, report = module.clean_initial_orbit(
        line, [correction], initial_twiss=tw, target_bpm_rms=.05,
        max_bpm_rms=.1, max_bpm_abs=1., min_step=.5, log=lambda _: None)
    assert report['ready_for_optics'] is ready
    assert report['target_met'] is target
    assert report['selected_state']['stage'] == 'input'
    assert all(s['stop_reason'] == 'no_acceptable_step' for s in report['history'])
    assert after is tw
    np.testing.assert_array_equal(correction.strengths(), [1., 2.])


def test_cleanup_retains_intermediate_state_before_endpoint_misses_target(problem):
    module, line, correction, tw = problem([[1.]])
    line['k0'] = 1.
    tw.x[:] = .01
    measurements = iter([.04, .075])
    # Controlled nonlinear mismatch: both trials improve the penalized objective,
    # but only the first meets the tighter target.
    line.twiss4d = lambda **kw: SimpleNamespace(
        x=np.array([next(measurements)]), y=np.zeros(1), particle_on_co=object())
    after, report = module.clean_initial_orbit(
        line, [correction], initial_twiss=tw, target_bpm_rms=.05,
        max_bpm_rms=.1, max_bpm_abs=1., penalty_min=1., penalty_max=1.,
        max_iterations=2, max_total_iterations=2, log=lambda _: None)
    assert report['stop_reason'] == 'iteration_budget'
    assert report['target_met']
    assert report['selected_state']['iteration'] == 0
    assert after.x[0] == pytest.approx(.04)
    assert line['k0'] == pytest.approx(.495)


def test_cleanup_no_target_selects_best_usable_orbit(problem):
    module, line, correction, tw = problem([[1.]])
    line['k0'] = 1.
    tw.x[:] = .09
    measurements = iter([.06, .08])
    line.twiss4d = lambda **kw: SimpleNamespace(
        x=np.array([next(measurements)]), y=np.zeros(1), particle_on_co=object())
    after, report = module.clean_initial_orbit(
        line, [correction], initial_twiss=tw, target_bpm_rms=.05,
        max_bpm_rms=.1, max_bpm_abs=1., penalty_min=1., penalty_max=1.,
        max_iterations=2, max_total_iterations=2, log=lambda _: None)
    assert report['ready_for_optics'] and not report['target_met']
    assert after.x[0] == pytest.approx(.06)
    assert line['k0'] == pytest.approx(.455)


def test_cleanup_budget_exhaustion_without_usable_state_is_controlled(problem):
    module, line, correction, tw = problem([[1.]])
    line['k0'] = 1.
    tw.x[:] = .2
    line.twiss4d = lambda **kw: SimpleNamespace(x=np.array([.2]), y=np.zeros(1),
                                              particle_on_co=object())
    after, report = module.clean_initial_orbit(
        line, [correction], initial_twiss=tw, target_bpm_rms=.05,
        max_bpm_rms=.1, max_bpm_abs=1., max_total_iterations=1, log=lambda _: None)
    assert report['status'] == 'not_ready'
    assert report['stop_reason'] == 'iteration_budget'
    assert after is tw and line['k0'] == 1.


@pytest.mark.parametrize('preferred,fast', [(.1, True), (100., False)])
def test_recovery_preferred_penalty_checks_target_and_falls_back(problem, monkeypatch, preferred, fast):
    module, line, correction, _ = problem([[1., 1., 0.]])
    line.set({'k0': 2., 'k1': -1.5, 'k2': 8.})
    def measure(**kw):
        return SimpleNamespace(x=np.array([line['k0']+line['k1']-1.]),
                               y=np.zeros(1), particle_on_co=object())
    line.twiss4d = measure
    monkeypatch.setattr(np.linalg, 'svd', lambda *a, **kw: pytest.fail('Repeated SVD'))
    after, report = module.clean_initial_orbit(
        line, [correction], initial_twiss=measure(), target_bpm_rms=.1,
        max_bpm_rms=.5, max_bpm_abs=1., preferred_penalty=preferred, log=lambda _: None)
    assert report['target_met'] and report['ready_for_optics']
    assert report['preferred_penalty_accepted'] is fast
    assert report['history'][0]['penalty'] == preferred
    if fast:
        assert len(report['history']) == 1
        assert report['stop_reason'] == 'preferred_penalty_target_met'
    else:
        assert report['history'][1]['penalty'] == .001
    assert abs(after.x[0]) <= .1
    np.testing.assert_allclose(after.x, measure().x)
    assert line['k2'] == pytest.approx(0.)
    assert report['iterations_attempted'] <= 90
    assert len(report['history']) <= 12


def test_failed_preferred_penalty_respects_total_budget(problem):
    module, line, correction, tw = problem([[1.]])
    tw.x[:] = .2
    line['k0'] = 1.
    line.twiss4d = lambda **kw: SimpleNamespace(
        x=np.array([.2]), y=np.zeros(1), particle_on_co=object())
    after, report = module.clean_initial_orbit(
        line, [correction], initial_twiss=tw, target_bpm_rms=.05,
        max_bpm_rms=.1, max_bpm_abs=1., preferred_penalty=100.,
        max_total_iterations=1, log=lambda _: None)
    assert report['stop_reason'] == 'iteration_budget'
    assert not report['ready_for_optics']
    assert len(report['history']) == 1
    assert after is tw and line['k0'] == 1.
