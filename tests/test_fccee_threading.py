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


def install_zero_bpm_alignment(line, names):
    line['bpm_zero'] = 0.
    line.metadata['tuning_errors'] = dict(bpm_alignment_variables={
        name: dict(shift_x='bpm_zero', shift_y='bpm_zero', rot_s_rad='bpm_zero')
        for name in names})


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
    install_zero_bpm_alignment(line, bpms)

    trajectory = threading.TrajectoryMeasurement(
        line, bpms, end='aperture', num_turns=2).run()
    assert trajectory.name.tolist() == ['bpm1', 'bpm2', 'bpm1']
    np.testing.assert_array_equal(trajectory.turn, [0, 0, 1])
    np.testing.assert_allclose(trajectory.s, [1., 2., 3.])
    np.testing.assert_allclose(trajectory.x, [1e-4, 2e-4, 4e-4], rtol=1e-6)
    assert trajectory.valid.all() and trajectory.particle.state[0] > 0
    assert trajectory.particle.px[0] == pytest.approx(2e-4)
    np.testing.assert_array_equal(trajectory.delta, 0.)
    assert line['rf'].voltage == 1e6

    trajectory = threading.TrajectoryMeasurement(
        line, bpms, enable_apertures=True).run()
    assert trajectory.particle.state[0] <= 0
    assert trajectory.particle.at_element[0] == line.element_names.index('aperture')
    np.testing.assert_array_equal(trajectory.valid, [True, False])
    assert trajectory.x[0] == pytest.approx(1e-4)
    assert np.isnan(trajectory.x[1]) and np.isnan(trajectory.y[1])

    # A new call starts from zero and resets the aperture policy explicitly.
    trajectory = threading.TrajectoryMeasurement(line, bpms).run()
    np.testing.assert_allclose(trajectory.x, [1e-4, 2e-4], rtol=1e-6)
    assert trajectory.valid.all() and trajectory.particle.state[0] > 0
    line['drift1'].length = 2e4  # Exceed the default global aperture before BPM1.
    trajectory = threading.TrajectoryMeasurement(
        line, bpms, enable_apertures=True).run()
    assert trajectory.particle.state[0] <= 0
    assert not trajectory.valid.any()
    trajectory = threading.TrajectoryMeasurement(line, bpms).run()
    assert trajectory.particle.state[0] > 0 and trajectory.valid.all()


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
    baseline = measurement.run()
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
    changed = measurement.run()
    assert baseline.particle is not changed.particle
    np.testing.assert_allclose(changed.x, 2*baseline.x, rtol=1e-6)
    bx, by = measurement.bpm_readings(changed)
    np.testing.assert_allclose(bx, changed.y+2e-3)
    np.testing.assert_allclose(by, -(changed.x-1e-3))
    line['scale'] = 0.
    bx, by = measurement.bpm_readings(changed)
    np.testing.assert_allclose(bx, changed.x-1e-3)
    np.testing.assert_allclose(by, changed.y+2e-3)

    measurement.enable_apertures = True
    lost = measurement.run()
    assert lost.particle.state[0] <= 0
    np.testing.assert_array_equal(lost.valid, [False, True, False])
    assert np.isnan(lost.x[[0, 2]]).all()
    bx, by = measurement.bpm_readings(lost)
    assert np.isnan(bx[[0, 2]]).all() and np.isnan(by[[0, 2]]).all()
    measurement.enable_apertures = False
    recovered = measurement.run()
    np.testing.assert_array_equal(recovered.x, changed.x)
    assert recovered.valid.all()
    for name, values in saved.items():
        np.testing.assert_array_equal(baseline[name], values)
    recovered.s[:] = 0.
    assert measurement.run().s[-1] == 3.


def test_rebuild_after_geometry_or_tracker_change(threading):
    line = xt.Line(elements={'start': xt.Marker(), 'drift': xt.Drift(length=1.),
                             'bpm': xt.Marker()})
    line.particle_ref = xt.Particles(p0c=1e9)
    line.build_tracker()
    install_zero_bpm_alignment(line, ['bpm'])
    original = threading.TrajectoryMeasurement(line, ['bpm'])
    assert original.run().s[0] == 1.
    line.discard_tracker()
    line['drift'].length = 2.
    line.build_tracker()
    with pytest.raises(ValueError, match='rebuild'):
        original.run()
    rebuilt = threading.TrajectoryMeasurement(line, ['bpm'])
    assert rebuilt.run().s[0] == 2.


@pytest.fixture
def trajectory_problem(threading, temp_context_default_func):
    line = xt.Line(elements={
        'h0': xt.Multipole(knl=[0.]), 'v0': xt.Multipole(ksl=[0.]),
        'd0': xt.Drift(length=1.), 'bpm0': xt.Marker(),
        'h1': xt.Multipole(knl=[0.]), 'v1': xt.Multipole(ksl=[0.]),
        'd1': xt.Drift(length=2.), 'bpm1': xt.Marker(),
        'h2': xt.Multipole(knl=[0.]), 'v2': xt.Multipole(ksl=[0.])})
    line.particle_ref = xt.Particles(p0c=1e9)
    line.metadata['correction_knobs'] = dict(orbit={})
    for plane, prefix, field, sign in [('x', 'h', 'knl', -1.), ('y', 'v', 'ksl', 1.)]:
        names = [prefix + str(i) for i in range(3)]
        knobs = ['trim_' + name for name in names]
        line.metadata['correction_knobs']['orbit'][plane] = dict(
            correctors=names, knobs=knobs)
        for name, knob in zip(names, knobs):
            line[knob] = 0.
            getattr(line.ref[name], field)[0] = sign * line.ref[knob]
    line.vars.update({'dx': 1e-4, 'dy': -2e-4, 'roll': .03})
    line.metadata['tuning_errors'] = dict(bpm_alignment_variables={
        name: dict(shift_x='dx', shift_y='dy', rot_s_rad='roll')
        for name in ('bpm0', 'bpm1')})
    line.build_tracker()
    reference = line.twiss4d(init=xt.TwissInit(betx=2., bety=3.), chrom=False)
    line.vars.update({'trim_h0': 3e-4, 'trim_v0': -4e-4,
                      'trim_h2': 2e-4, 'trim_v2': -1e-4})
    measurement = threading.TrajectoryMeasurement(line, ['bpm1', 'bpm0'])
    return line, reference, measurement


def test_trajectory_optimizers_share_acquisition_and_reuse_svd(
        threading, trajectory_problem, monkeypatch):
    line, reference, measurement = trajectory_problem
    calls = dict(track=0, svd=0)
    track, svd = line.track, np.linalg.svd

    def counted_track(*args, **kwargs):
        calls['track'] += 1
        return track(*args, **kwargs)

    def counted_svd(*args, **kwargs):
        calls['svd'] += 1
        return svd(*args, **kwargs)

    monkeypatch.setattr(line, 'track', counted_track)
    monkeypatch.setattr(np.linalg, 'svd', counted_svd)
    monkeypatch.setattr(line, 'twiss', lambda **kw: pytest.fail('Unexpected Twiss'))
    initial = measurement.run()
    assert isinstance(measurement, xt.Action)
    assert 'particle' not in initial._col_names
    np.testing.assert_allclose(initial.bx,
                               (initial.x - line['dx']) * np.cos(line['roll'])
                               + (initial.y - line['dy']) * np.sin(line['roll']))
    optimizers = [threading.build_trajectory_corr_optimizer(
        measurement, reference, initial, plane=plane, bpm_tol=1e-6) for plane in 'xy']
    assert calls == dict(track=1, svd=0)
    for plane, prefix, opt in zip('xy', ('h', 'v'), optimizers):
        assert opt.action_twiss is None
        assert opt.rcond == 1e-6
        assert [vary.name for vary in opt.vary] == [f'trim_{prefix}0', f'trim_{prefix}1']
        assert [target.tar for target in opt.targets] == [('b' + plane, 'bpm1'),
                                                        ('b' + plane, 'bpm0')]
        assert all(target.action is measurement and target.value == 0.
                   and target.weight == 1. for target in opt.targets)
        # The clean lab-frame response contains neither the real rolls nor offsets.
        np.testing.assert_allclose(opt.response.matrix, [[3., 2.], [1., 0.]], atol=1e-12)

    results = {measurement: initial}
    for opt in optimizers:
        opt.run_lstsq(action_results=results)
    assert calls == dict(track=1, svd=2)
    first = measurement.run()
    for opt in optimizers:
        assert opt.compute_metrics(first)['bpm_rms'] < .04 * opt.compute_metrics(initial)['bpm_rms']
    decompositions = [opt.solver._last_jac_svd for opt in optimizers]
    for opt in optimizers:
        opt.run_lstsq(action_results={measurement: first})
    assert calls == dict(track=2, svd=2)
    assert all(opt.solver._last_jac_svd is cached
               for opt, cached in zip(optimizers, decompositions))
    final = measurement.run()
    assert all(opt.goal(final) for opt in optimizers)
    np.testing.assert_array_equal(line.get(['trim_h2', 'trim_v2']), [2e-4, -1e-4])


def test_trajectory_optimizer_rejects_missing_readings_and_multiple_turns(
        threading, trajectory_problem):
    line, reference, measurement = trajectory_problem
    trajectory = measurement.run()
    opt = threading.build_trajectory_corr_optimizer(
        measurement, reference, trajectory, plane='x', bpm_tol=1e-6)
    before = line.get(['trim_h0', 'trim_h1'])
    trajectory.bx[0] = np.nan
    trajectory.valid[0] = False
    assert not opt.goal(trajectory)
    with pytest.raises(ValueError, match='non-finite'):
        opt.run_lstsq(action_results={measurement: trajectory})
    np.testing.assert_array_equal(line.get(['trim_h0', 'trim_h1']), before)
    two_turns = threading.TrajectoryMeasurement(line, ['bpm0'], num_turns=2)
    with pytest.raises(ValueError, match='one turn'):
        threading.build_trajectory_corr_optimizer(
            two_turns, reference, two_turns.run(), plane='x', bpm_tol=1e-6)
