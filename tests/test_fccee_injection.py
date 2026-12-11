"""Off-energy bunch matching, continuation, and loss identity for script 113."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt


@pytest.fixture
def analysis():
    path = Path(__file__).resolve().parents[1] / '113_injection_efficiency.py'
    tree = ast.parse(path.read_text())
    for i, node in enumerate(tree.body):
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == 'started'):
            tree.body = tree.body[:i]
            break
    namespace = {'__file__': str(path)}
    exec(compile(tree, str(path), 'exec'), namespace)
    return SimpleNamespace(**namespace)


def test_launch_uses_off_energy_modes_and_booster_spreads(analysis):
    line = xt.Line(elements=[xt.LineSegmentMap(length=100, qx=.31, qy=.32,
        qs=.02, bets=10, betx=3, bety=5, dx=.7, dy=.2,
        x_ref=1e-3, y_ref=-2e-3, dqx=2, dqy=3)],
        particle_ref=xt.Particles(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV))
    tw = line.twiss(method='5d', delta0=-.0117, chrom=False)
    p = analysis.make_injected_bunch(line, tw, tw)
    draws = np.random.default_rng(analysis.BUNCH_SEED).standard_normal((6, 50))
    np.testing.assert_allclose(p.delta, tw.delta[0] + analysis.SIGMA_DELTA * draws[5],
                               atol=1e-14, rtol=0)
    np.testing.assert_allclose(p.zeta, tw.zeta[0] + analysis.SIGMA_ZETA * draws[4],
                               atol=1e-14, rtol=0)
    keys = ('x', 'px', 'y', 'py', 'zeta', 'pzeta')
    relative = np.array([np.asarray(getattr(p, k)) - getattr(tw.particle_on_co, k)[0]
                         for k in keys])
    normal = np.linalg.solve(tw.W_matrix[0], relative)
    expected = draws[:4] * np.sqrt([analysis.GEMITT_X] * 2 + [analysis.GEMITT_Y] * 2)[:, None]
    np.testing.assert_allclose(normal[:4], expected, atol=1e-14, rtol=1e-9)
    # Repeating a launch is deterministic without changing the reference orbit.
    other = analysis.make_injected_bunch(line, tw, tw)
    for key in keys:
        np.testing.assert_array_equal(getattr(p, key), getattr(other, key))
    assert tw.delta[0] == pytest.approx(-.0117)


def test_nominal_launch_offsets_do_not_depend_on_machine_optics(analysis):
    nominal = xt.Line(elements=[xt.LineSegmentMap(length=100, qx=.31, qy=.32,
        qs=.02, bets=10, betx=3, bety=5, dx=.7, dy=.2)],
        particle_ref=xt.Particles(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV))
    machine = xt.Line(elements=[xt.LineSegmentMap(length=100, qx=.27, qy=.34,
        qs=.03, bets=20, betx=30, bety=50, dx=2., dy=.8,
        x_ref=.005, y_ref=-.002)], particle_ref=nominal.particle_ref.copy())
    reference = nominal.twiss(method='5d', delta0=-.0117, chrom=False)
    actual = machine.twiss(method='5d', delta0=-.01172, chrom=False)
    first = analysis.make_injected_bunch(nominal, reference, reference)
    second = analysis.make_injected_bunch(machine, actual, reference)
    for key in analysis.COORDINATES:
        np.testing.assert_allclose(
            getattr(first, key)-getattr(reference.particle_on_co, key)[0],
            getattr(second, key)-getattr(actual.particle_on_co, key)[0], atol=1e-14, rtol=0)
    actual.W_matrix[:] = np.nan  # The machine W must not define the beam shape.
    third = analysis.make_injected_bunch(machine, actual, reference)
    for key in analysis.COORDINATES:
        np.testing.assert_array_equal(getattr(second, key), getattr(third, key))
    assert reference.delta[0] == pytest.approx(-.0117)
    expected = xt.Particles(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV, delta=second.delta)
    np.testing.assert_allclose(second.ptau, expected.ptau, atol=1e-14, rtol=0)


def test_launch_rejects_different_reference_energy(analysis):
    nominal = xt.Line(elements=[xt.LineSegmentMap(length=100, qx=.31, qy=.32,
        qs=.02, bets=10, betx=3, bety=5)],
        particle_ref=xt.Particles(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV))
    tw = nominal.twiss(method='5d', delta0=-.0117, chrom=False)
    wrong = SimpleNamespace(particle_ref=xt.Particles(p0c=80e9, mass0=xt.ELECTRON_MASS_EV))
    with pytest.raises(AssertionError, match='reference particles differ'):
        analysis.make_injected_bunch(wrong, tw, tw)


@pytest.mark.parametrize('fail', [False, True])
def test_continuation_keeps_requested_offset_and_does_not_jump_failure(analysis, fail):
    calls = []
    def twiss(**kwargs):
        assert kwargs['method'] == '5d'
        assert kwargs['radiation_method'] == 'full'
        delta = kwargs['delta0']
        calls.append(delta)
        if fail and delta < -.0003:
            raise ValueError('Unstable orbit')
        return SimpleNamespace(delta=[delta], particle_on_co=delta, qx=.31, qy=.32, qs=.02)
    line = SimpleNamespace(twiss=twiss)
    tw0 = SimpleNamespace(delta=[.0002], particle_on_co=.0002)
    if fail:
        with pytest.raises(RuntimeError, match='last reached'):
            analysis.injection_optics(line, tw0, -.002)
        assert min(calls) >= -.0008 - 1e-14
    else:
        tw, reached = analysis.injection_optics(line, tw0, -.002)
        assert tw.delta[0] == pytest.approx(-.0018)
        assert reached[0] == .0002
        assert np.all(np.diff(reached) < 0)
        assert np.max(np.abs(np.diff(reached))) <= analysis.MAX_CONTINUATION_STEP + 1e-14


def test_snapshot_retains_loss_coordinates_in_launch_order(analysis):
    p = SimpleNamespace(particle_id=np.array([2, 0, 1]), state=np.array([1, -1, -2]),
                        at_turn=np.array([500, 0, 27]), at_element=np.array([0, 3, 12]))
    for key in analysis.COORDINATES:
        setattr(p, key, np.array([2., 0., 1.]))
    result = analysis.snapshot(p)
    np.testing.assert_array_equal(result['state'], [-1, -2, 1])
    np.testing.assert_array_equal(result['at_turn'], [0, 27, 500])
    np.testing.assert_array_equal(result['at_element'], [3, 12, 0])
    np.testing.assert_array_equal(result['x'], [0., 1., 2.])
