"""Single-pass response physics, cached solves and rejected-step restoration."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt


@pytest.fixture
def problem(monkeypatch, temp_context_default_func):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('corr_orbit')
    env = xt.Environment(particle_ref=xt.Particles(p0c=10e9))
    names = []
    for i in range(6):
        for name, kind, kwargs in [
            (f'h{i}', xt.Multipole, dict(knl=[0.])),
            (f'v{i}', xt.Multipole, dict(ksl=[0.])),
            (f'q{i}', xt.Quadrupole, dict(length=.2, k1=.3*(-1)**i)),
            (f'd{i}', xt.Drift, dict(length=1.)),
            (f'b{i}', xt.Marker, {}),
        ]:
            env.new(name, kind, **kwargs)
            names.append(name)
        env[f'kx{i}'] = env[f'ky{i}'] = 0.
        env.ref[f'h{i}'].knl[0] = -env.ref[f'kx{i}']
        env.ref[f'v{i}'].ksl[0] = env.ref[f'ky{i}']
    line = env.new_line(components=names)
    alignment = {}
    for i in range(6):
        alignment[f'b{i}'] = {}
        for coord, value in [('shift_x', 2e-5), ('shift_y', -1e-5), ('rot_s_rad', .003)]:
            name = f'b{i}_{coord}'
            line[name] = value
            alignment[f'b{i}'][coord] = name
    line.metadata['tuning_errors'] = dict(bpm_alignment_variables=alignment)
    line.metadata['correction_knobs'] = {'orbit': {
        plane: dict(monitors=[f'b{i}' for i in range(6)],
                    correctors=[f'{prefix}{i}' for i in range(6)],
                    knobs=[f'k{plane}{i}' for i in range(6)])
        for plane, prefix in [('x', 'h'), ('y', 'v')]}}
    init = xt.TwissInit(element_name='h0', betx=2., bety=3.)
    reference = line.twiss4d(start='h0', end='b5', init=init, chrom=False)
    return module, line, reference, init


@pytest.mark.parametrize('plane', ['x', 'y'])
@pytest.mark.parametrize('momentum', [False, True])
def test_single_pass_response_against_tracking(problem, plane, momentum):
    module, line, reference, init = problem
    circuit = line.metadata['correction_knobs']['orbit'][plane]
    # Mixed order checks causality by longitudinal order rather than list order.
    monitors = circuit['monitors'][::-1]
    response = module.single_pass_orbit_response(
        reference, monitors, circuit['correctors'], plane, momentum=momentum)
    for j, knob in enumerate(circuit['knobs']):
        trajectories = []
        for value in [1e-7, -1e-7]:
            line[knob] = value
            tw = line.twiss4d(start='h0', end='b5', init=init,
                              only_orbit=True, chrom=False)
            trajectories.append(tw.rows[monitors]['p' + plane if momentum else plane])
        line[knob] = 0.
        np.testing.assert_allclose(response[:, j],
            (trajectories[0] - trajectories[1]) / 2e-7, atol=1e-7, rtol=1e-6)
    assert response[-1, -1] == 0  # Last corrector cannot move first BPM.


def test_correction_reuses_svd_and_live_bpm_offsets(problem, monkeypatch):
    module, line, reference, init = problem
    init = xt.TwissInit(element_name='h0', betx=2., bety=3., x=1e-4, y=-2e-4)
    settings = SimpleNamespace(orbit_tol=1e-9, rcond=1e-8)
    optimizers = [module.build_single_pass_corr_optimizer(
        line, reference, plane=p, start='h0', end='b5', init=init, settings=settings)
        for p in 'xy']
    real_svd = np.linalg.svd
    calls = []

    def count_svd(*args, **kwargs):
        calls.append(args[0].shape)
        return real_svd(*args, **kwargs)

    monkeypatch.setattr(np.linalg, 'svd', count_svd)
    for offset in [2e-5, 3e-5]:
        line['b3_shift_x'] = offset
        tw, success = module.correct_single_pass(
            line, optimizers, start='h0', end='b5', init=init)
        assert success
        assert all(opt.goal(tw) for opt in optimizers)
    assert len(calls) == 2  # One decomposition per plane across both corrections.


def test_endpoint_targets_close_positions_and_momenta(problem, monkeypatch):
    module, line, reference, init = problem
    init = xt.TwissInit(element_name='h0', betx=2., bety=3.,
                        x=1e-4, px=2e-5, y=-2e-4, py=-3e-5)
    settings = SimpleNamespace(orbit_tol=5e-5, rcond=1e-10)
    endpoint = dict(x=0., px=0., y=0., py=0.)
    optimizers = [module.build_single_pass_corr_optimizer(
        line, reference, plane=p, start='h0', end='b5', init=init,
        settings=settings, endpoint_targets=endpoint) for p in 'xy']
    real_svd = np.linalg.svd
    calls = []

    def count_svd(*args, **kwargs):
        calls.append(args[0].shape)
        return real_svd(*args, **kwargs)

    monkeypatch.setattr(np.linalg, 'svd', count_svd)
    tw, success = module.correct_single_pass(
        line, optimizers, start='h0', end='b5', init=init)
    assert success
    for key in ('x', 'y'):
        assert abs(tw[key, 'b5']) < 1e-8
        assert abs(tw['p' + key, 'b5']) < 1e-9
    assert len(calls) == 2


def test_rejected_trajectory_steps_restore_knobs(problem, monkeypatch):
    module, line, reference, init = problem
    optimizers = [module.build_single_pass_corr_optimizer(
        line, reference, plane=p, start='h0', end='b5', init=init) for p in 'xy']
    original = line.twiss4d
    count = 0

    def fail_trials(**kwargs):
        nonlocal count
        count += 1
        if count > 1:
            raise ValueError('Lost trial trajectory')
        return original(**kwargs)

    monkeypatch.setattr(line, 'twiss4d', fail_trials)
    _, success = module.correct_single_pass(
        line, optimizers, start='h0', end='b5', init=init, min_step=.25)
    assert not success
    assert all(line[v.name] == 0. for opt in optimizers for v in opt.vary)


@pytest.mark.parametrize('plane', ['x', 'y'])
def test_single_pass_response_does_not_know_bpm_alignment(problem, plane):
    module, line, reference, init = problem
    def build():
        return module.build_single_pass_corr_optimizer(
            line, reference, plane=plane, start='h0', end='b5', init=init)
    before = build()
    for name in before.monitor_names:
        line[f'{name}_rot_s_rad'] = .4
        line[f'{name}_shift_x'] = 2e-3
        line[f'{name}_shift_y'] = -3e-3
    after = build()
    np.testing.assert_array_equal(after.response.matrix, before.response.matrix)
    expected = module.single_pass_orbit_response(
        reference, after.monitor_names, line.metadata['correction_knobs']['orbit'][plane]['correctors'], plane)
    np.testing.assert_array_equal(after.response.matrix, expected)
    # The measurement still sees the offset and roll; the model cannot undo them.
    reading = after.targets[0].eval({after.targets[0].action: reference})
    x, y = reference['x', 'b0']-2e-3, reference['y', 'b0']+3e-3
    assert reading == pytest.approx(x*np.cos(.4)+y*np.sin(.4) if plane=='x'
                                   else -x*np.sin(.4)+y*np.cos(.4))
