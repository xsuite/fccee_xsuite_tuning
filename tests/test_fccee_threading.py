"""Tracking continuity, loss handling and BPM coordinate conventions."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import xtrack as xt


@pytest.fixture
def threading(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module('corr_threading')


def test_trajectory_turns_apertures_and_rf(threading):
    line = xt.Line(elements={
        'septum': xt.Marker(),
        'rf': xt.Cavity(voltage=1e6, frequency=400e6, phase=np.pi / 2),
        'kick': xt.Multipole(knl=[-1e-4]),
        'drift1': xt.Drift(length=1.),
        'bpm1': xt.Marker(),
        'aperture': xt.LimitRect(min_x=-1e-5, max_x=1e-5),
        'drift2': xt.Drift(length=1.),
        'bpm2': xt.Marker(),
    })
    line.particle_ref = xt.Particles(p0c=1e9)
    line.build_tracker()
    bpms = ['bpm1', 'bpm2']

    trajectory, particle = threading.TrajectoryMeasurement(
        line, bpms, end='aperture', num_turns=2).run()
    assert trajectory.name.tolist() == ['bpm1', 'bpm2', 'bpm1']
    np.testing.assert_array_equal(trajectory.turn, [0, 0, 1])
    np.testing.assert_allclose(trajectory.s, [1., 2., 3.])
    np.testing.assert_allclose(trajectory.x, [1e-4, 2e-4, 4e-4], rtol=1e-6)
    assert trajectory.valid.all() and particle.state[0] > 0
    assert particle.px[0] == pytest.approx(2e-4)
    np.testing.assert_array_equal(trajectory.delta, 0.)
    assert line['rf'].voltage == 1e6

    trajectory, particle = threading.TrajectoryMeasurement(
        line, bpms, enable_apertures=True).run()
    assert particle.state[0] <= 0
    assert particle.at_element[0] == line.element_names.index('aperture')
    np.testing.assert_array_equal(trajectory.valid, [True, False])
    assert trajectory.x[0] == pytest.approx(1e-4)
    assert np.isnan(trajectory.x[1]) and np.isnan(trajectory.y[1])

    # A new call starts from zero and resets the aperture policy explicitly.
    trajectory, particle = threading.TrajectoryMeasurement(line, bpms).run()
    np.testing.assert_allclose(trajectory.x, [1e-4, 2e-4], rtol=1e-6)
    assert trajectory.valid.all() and particle.state[0] > 0
    line['drift1'].length = 2e4  # Exceed the default global aperture before BPM1.
    trajectory, particle = threading.TrajectoryMeasurement(
        line, bpms, enable_apertures=True).run()
    assert particle.state[0] <= 0
    assert not trajectory.valid.any()
    trajectory, particle = threading.TrajectoryMeasurement(line, bpms).run()
    assert particle.state[0] > 0 and trajectory.valid.all()


def test_bpm_offsets_rolls_and_missing_readings(threading):
    line = xt.Line(elements={'bpm': xt.Marker()})
    line.particle_ref = xt.Particles(p0c=1e9)
    line.build_tracker()
    line.vars.update({'dx': 1e-3, 'dy': -2e-3, 'roll': np.pi / 2})
    line.metadata['tuning_errors'] = dict(bpm_alignment_variables={
        'bpm': dict(shift_x='dx', shift_y='dy', rot_s_rad='roll')})
    measurement = threading.TrajectoryMeasurement(line, ['bpm'], num_turns=2)
    trajectory = xt.Table(dict(name=np.array(['bpm', 'bpm']),
                               x=np.array([4e-3, np.nan]),
                               y=np.array([5e-3, np.nan])))
    bx, by = measurement.bpm_readings(trajectory)
    assert bx[0] == pytest.approx(7e-3)
    assert by[0] == pytest.approx(-3e-3)
    assert np.isnan(bx[1]) and np.isnan(by[1])
    line['roll'] = 0.
    bx, by = measurement.bpm_readings(trajectory)
    assert bx[0] == pytest.approx(3e-3)
    assert by[0] == pytest.approx(7e-3)


def test_reusable_measurement_resets_launch_preserves_results_and_reads_live_values(threading, monkeypatch):
    line = xt.Line(elements={
        'septum': xt.Marker(), 'kick': xt.Multipole(knl=[-1e-4]),
        'drift': xt.Drift(length=1.), 'bpm1': xt.Marker(),
        'aperture': xt.LimitRect(min_x=-1e-5, max_x=1e-5),
        'drift2': xt.Drift(length=1.), 'bpm2': xt.Marker()})
    line.particle_ref = xt.Particles(p0c=1e9)
    line.vars.update({'dx': 1e-3, 'dy': -2e-3, 'roll': 0., 'scale': 1.})
    line['bpm_roll'] = line.ref['scale'] * line.ref['roll']
    line.metadata['tuning_errors'] = dict(bpm_alignment_variables={
        name: dict(shift_x='dx', shift_y='dy', rot_s_rad='bpm_roll')
        for name in ('bpm1', 'bpm2')})
    line.build_tracker()
    measurement = threading.TrajectoryMeasurement(
        line, ['bpm2', 'bpm1'], end='aperture', num_turns=2)
    baseline, first_particle = measurement.run()
    assert baseline.name.tolist() == ['bpm2', 'bpm1', 'bpm1']
    np.testing.assert_allclose(baseline.x, [2e-4, 1e-4, 4e-4], rtol=1e-6)
    saved = {name: baseline[name].copy() for name in ('x', 'y', 's', 'valid', 'name')}
    bx, by = measurement.bpm_readings(baseline)
    np.testing.assert_allclose(bx, baseline.x-1e-3)
    np.testing.assert_allclose(by, baseline.y+2e-3)

    def unexpected(*args, **kwargs):
        pytest.fail('Repeated measurements must not rebuild geometry or the launch')
    monkeypatch.setattr(line, 'get_table', unexpected)
    monkeypatch.setattr(line, 'get_length', unexpected)
    monkeypatch.setattr(line, 'build_particles', unexpected)
    line['kick'].knl[0] = -2e-4
    line['roll'] = np.pi/2
    changed, second_particle = measurement.run()
    assert first_particle is not second_particle
    np.testing.assert_allclose(changed.x, 2*baseline.x, rtol=1e-6)
    bx, by = measurement.bpm_readings(changed)
    np.testing.assert_allclose(bx, changed.y+2e-3)
    np.testing.assert_allclose(by, -(changed.x-1e-3))
    line['scale'] = 0.
    bx, by = measurement.bpm_readings(changed)
    np.testing.assert_allclose(bx, changed.x-1e-3)
    np.testing.assert_allclose(by, changed.y+2e-3)

    measurement.enable_apertures = True
    lost, particle = measurement.run()
    assert particle.state[0] <= 0
    np.testing.assert_array_equal(lost.valid, [False, True, False])
    assert np.isnan(lost.x[[0, 2]]).all()
    bx, by = measurement.bpm_readings(lost)
    assert np.isnan(bx[[0, 2]]).all() and np.isnan(by[[0, 2]]).all()
    measurement.enable_apertures = False
    recovered, particle = measurement.run()
    np.testing.assert_array_equal(recovered.x, changed.x)
    assert recovered.valid.all()
    for name, values in saved.items():
        np.testing.assert_array_equal(baseline[name], values)
    recovered.s[:] = 0.
    assert measurement.run()[0].s[-1] == 3.


def test_rebuild_after_geometry_or_tracker_change(threading):
    line = xt.Line(elements={'start': xt.Marker(), 'drift': xt.Drift(length=1.),
                             'bpm': xt.Marker()})
    line.particle_ref = xt.Particles(p0c=1e9)
    line.build_tracker()
    original = threading.TrajectoryMeasurement(line, ['bpm'])
    assert original.run()[0].s[0] == 1.
    line.discard_tracker()
    line['drift'].length = 2.
    line.build_tracker()
    with pytest.raises(ValueError, match='rebuild'):
        original.run()
    rebuilt = threading.TrajectoryMeasurement(line, ['bpm'])
    assert rebuilt.run()[0].s[0] == 2.
