"""Off-energy bunch matching, continuation, and loss identity for transmission."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt


@pytest.fixture
def analysis():
    import radiation_tools
    return radiation_tools


def test_nominal_gaussian_map_preserves_uncoupled_coordinates(analysis):
    line = xt.Line(elements=[xt.LineSegmentMap(length=100, qx=.31, qy=.32,
        qs=.02, bets=10, betx=3, bety=5, dx=.7, dy=.2)],
        particle_ref=xt.Particles(p0c=45.6e9, mass0=xt.ELECTRON_MASS_EV))
    tw = line.twiss(chrom=False)
    settings=dict(gemitt_x=.12e-9,gemitt_y=10e-12,sigma_delta=.00038,sigma_zeta=.00243)
    matrix=analysis.gaussian_launch_map(line,tw,settings)
    zero=analysis.replace_horizontal_dispersion(matrix,np.zeros(2),settings['sigma_delta'])
    np.testing.assert_array_equal(zero[:2,5],0.)
    np.testing.assert_array_equal(zero[2:],matrix[2:])
    np.testing.assert_array_equal(zero[:2,:5],matrix[:2,:5])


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
