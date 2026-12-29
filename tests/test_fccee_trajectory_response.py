"""Single-pass response signs, ordering and agreement with particle tracking."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import xtrack as xt


@pytest.mark.parametrize('plane', ['x', 'y'])
def test_trajectory_response_matches_tracking(plane, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    response_builder = importlib.import_module('fccee_tuning.responses.response_builders').trajectory_response
    measurement_class = importlib.import_module('fccee_tuning.corrections.corr_threading').TrajectoryMeasurement
    line = xt.Line(elements={
        'bpm0': xt.Marker(),
        'cor0': xt.Multipole(knl=[0.], ksl=[0.]),
        'drift0': xt.Drift(length=1.),
        'qf': xt.Quadrupole(length=.4, k1=.5),
        'bpm1': xt.Marker(),
        'cor1': xt.Multipole(knl=[0.], ksl=[0.]),
        'drift1': xt.Drift(length=1.7),
        'qd': xt.Quadrupole(length=.4, k1=-.5),
        'bpm2': xt.Marker(),
        'cor2': xt.Multipole(knl=[0.], ksl=[0.]),
        'drift2': xt.Drift(length=.8),
        'bpm3': xt.Marker(),
    })
    line.particle_ref = xt.Particles(p0c=1e9)
    line.build_tracker()
    reference = line.twiss4d(
        init=xt.TwissInit(betx=2., alfx=.3, bety=3., alfy=-.2), chrom=False)
    # Include upstream observations and a corrector entrance; deliberately use
    # different orders for rows, columns and tracking.
    monitors = ['bpm3', 'bpm0', 'bpm2', 'cor1', 'bpm1']
    correctors = ['cor1', 'cor2', 'cor0']
    response = response_builder(reference, monitors, correctors, plane)
    line['bpm_zero'] = 0.
    line.metadata['tuning_errors'] = dict(bpm_alignment_variables={
        name: dict(shift_x='bpm_zero', shift_y='bpm_zero', rot_s_rad='bpm_zero')
        for name in monitors})
    measurement = measurement_class(line, monitors)
    field, sign = ('knl', -1.) if plane == 'x' else ('ksl', 1.)
    step = 1e-7
    measured = np.zeros_like(response)
    for column, name in enumerate(correctors):
        kicks = getattr(line[name], field)
        kicks[0] = sign * step
        plus = measurement.run()
        kicks[0] = -sign * step
        minus = measurement.run()
        kicks[0] = 0.
        assert plus.valid.all() and minus.valid.all()
        measured[:, column] = (plus[plane] - minus[plane]) / (2 * step)

    # Small kicks probe the linear map; residual differences include floating
    # point tracking and the numerical Twiss calculation.
    np.testing.assert_allclose(response, measured, rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(response[1], 0.)  # Before every corrector.
    np.testing.assert_array_equal(response[3, :2], 0.)  # At/before kick entrance.
    assert response[0, 1] == pytest.approx(.8, rel=1e-6)  # Pure drift, both signs.

    # Caller ordering, including repeated BPM targets, is preserved.
    repeated = response_builder(reference, ['bpm1', 'bpm3', 'bpm1'],
                                ['cor0'], plane)
    np.testing.assert_array_equal(repeated[:, 0], response[[4, 0, 4], 2])
    with pytest.raises(ValueError, match='plane'):
        response_builder(reference, monitors, correctors, 'z')
