"""Physical radial losses at the entrance and on subsequent turns."""
import numpy as np
import pytest
import xtrack as xt

from tracking_aperture import APERTURE_NAME, install_start_aperture


def test_circle_rejects_diagonal_and_checks_every_turn():
    line = xt.Line(elements=[xt.Marker(), xt.Drift(length=1.)],
                   element_names=['septum.p', 'drift'])
    meta = install_start_aperture(line, start='septum.p')
    assert line.element_names[0] == APERTURE_NAME
    assert meta['radius_m'] == .025
    p = xt.Particles(p0c=1e9, x=[.024, .026, .018, 0.],
                     y=[0., 0., .018, 0.], px=[0., 0., 0., .03])
    line.track(p, num_turns=2)
    order = np.argsort(p.particle_id)
    np.testing.assert_array_equal(np.asarray(p.state)[order] > 0, [True, False, False, False])
    np.testing.assert_array_equal(np.asarray(p.at_turn)[order][1:], [0, 0, 1])
    np.testing.assert_array_equal(np.asarray(p.at_element)[order][1:], [0, 0, 0])


@pytest.mark.parametrize('radius', [0., -.025, np.nan, np.inf])
def test_invalid_aperture_radius(radius):
    line = xt.Line(elements=[xt.Drift(length=1.)])
    with pytest.raises(ValueError, match='finite and positive'):
        install_start_aperture(line, radius, start='septum.p')
