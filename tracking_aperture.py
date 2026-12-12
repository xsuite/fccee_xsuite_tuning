"""Common physical aperture for particle-tracking diagnostics."""
import math
import xtrack as xt

DEFAULT_APERTURE_RADIUS = .025  # Metres; centred on the design orbit.
APERTURE_NAME = 'tracking_start_aperture'


def install_start_aperture(line, radius=DEFAULT_APERTURE_RADIUS, *, start):
    """Insert a circular limit at the already-cycled line's entrance.

    The limit is first in tracking order, including on the first turn. Existing
    apertures are retained. The caller builds its tracker after insertion.
    """
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Tracking aperture radius must be finite and positive')
    if APERTURE_NAME in line.element_names:
        raise ValueError(f'{APERTURE_NAME} already exists in the analysis line')
    line.insert(APERTURE_NAME, xt.LimitEllipse(a=radius, b=radius), at=0)
    line.cycle(name_first_element=APERTURE_NAME, inplace=True)
    return dict(element=APERTURE_NAME, location=start, radius_m=float(radius),
                center_x_m=0., center_y_m=0., shape='circle',
                loss_condition='x**2 + y**2 > radius_m**2')
