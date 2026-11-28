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
        max_bpm_rms=10., max_orbit=10., log=lambda _: None)
    assert len(history) == 3
    assert line['k2'] == pytest.approx(0.)
    np.testing.assert_allclose([line['k0'], line['k1']], [1/3, 1/3], atol=1e-12)
    np.testing.assert_allclose(after.x, [-1/3], atol=1e-12)
    assert all(it['objective_after'] < it['objective_before']
               for stage in history for it in stage['iterations'])
    assert correction.svd_count == 1


@pytest.mark.parametrize('failure', ['twiss', 'orbit_bound', 'optics_guard'])
def test_rejected_cleanup_restores_every_knob(problem, failure):
    module, line, correction, tw = problem([[1., 1., 0.]])
    old = np.array([2., -2., 3.])
    line.set(dict(zip(correction.knobs, old)))

    def reject(**kwargs):
        if failure == 'twiss':
            raise ValueError('Unstable one-turn matrix')
        # The BPM residual and penalty improve, but the orbit elsewhere is bad.
        return SimpleNamespace(x=np.array([0., 10. if failure == 'orbit_bound' else 0.]),
                               y=np.zeros(2), particle_on_co=object())

    line.twiss4d = reject
    after, history = module.cleanup_closed_orbit(
        line, [correction], [.1], initial_twiss=tw, min_step=.125,
        accept_trial=(lambda before, after: False) if failure == 'optics_guard' else None,
        log=lambda _: None)
    assert after is tw
    np.testing.assert_array_equal(correction.strengths(), old)
    assert history[0]['iterations'] == []
    assert history[0]['stop_reason'] == 'no_acceptable_step'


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
