"""Tracking continuity, loss handling and BPM coordinate conventions."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import xtrack as xt


@pytest.fixture
def threading(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module('fccee_tuning.corrections.corr_threading')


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


def test_radiating_trajectory_uses_nominal_launch_and_keeps_rf(threading):
    line = xt.Line(elements={'bpm': xt.Marker(),
        'rf': xt.Cavity(voltage=1e6, frequency=400e6, phase=np.pi/2),
        'drift': xt.Drift(length=1.)})
    line.particle_ref = xt.Particles(p0c=1e9)
    line.build_tracker()
    line.configure_radiation(model='mean')
    install_zero_bpm_alignment(line, ['bpm'])
    ref = dict(x=[2e-5], px=[3e-6], y=[-4e-5], py=[-2e-6], zeta=[.001], delta=[.002])
    with pytest.raises(ValueError, match='synchronous reference'):
        threading.TrajectoryMeasurement(line, ['bpm'])
    measurement = threading.TrajectoryMeasurement(line, ['bpm'], reference_twiss=ref, num_turns=2)
    trajectory = measurement.run()
    for key in ref:
        assert trajectory[key][0] == pytest.approx(ref[key][0])
    assert trajectory.bx[0] == pytest.approx(ref['x'][0])
    assert trajectory.delta[1] > trajectory.delta[0]
    change = threading._one_turn_change(measurement, trajectory)
    assert change['ddelta'] == pytest.approx(np.diff(trajectory.delta)[0])
    assert change['dzeta'] == pytest.approx(np.diff(trajectory.zeta)[0])
    np.testing.assert_array_equal(measurement.run().delta, trajectory.delta)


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
        'bpm_start': xt.Marker(),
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
            correctors=names, knobs=knobs, monitors=['bpm_start', 'bpm0', 'bpm1'])
        for name, knob in zip(names, knobs):
            line[knob] = 0.
            getattr(line.ref[name], field)[0] = sign * line.ref[knob]
    line.vars.update({'dx': 1e-4, 'dy': -2e-4, 'roll': .03})
    line.metadata['tuning_errors'] = dict(bpm_alignment_variables={
        name: dict(shift_x='dx', shift_y='dy', rot_s_rad='roll')
        for name in ('bpm_start', 'bpm0', 'bpm1')})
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
    three_turns = threading.TrajectoryMeasurement(line, ['bpm0'], num_turns=3)
    with pytest.raises(ValueError, match='one or two turns'):
        threading.build_trajectory_corr_optimizer(
            three_turns, reference, three_turns.run(), plane='x', bpm_tol=1e-6)


def test_section_corrects_and_stops_at_rms_goal(threading, trajectory_problem):
    line, reference, measurement = trajectory_problem
    line['on_errors'], line['on_nonlinear'] = 1., 1.
    result = threading.correct_trajectory_section(measurement, reference)
    assert result.converged and result.status == 'converged'
    assert result.iterations == 1
    assert all(optimizer.goal(result.trajectory) for optimizer in result.optimizers)
    assert line['on_errors'] == line['on_nonlinear'] == 1.
    np.testing.assert_array_equal(line.get(['trim_h2', 'trim_v2']), [2e-4, -1e-4])
    repeated = threading.correct_trajectory_section(measurement, reference)
    assert repeated.converged and repeated.iterations == 0
    assert repeated.history == []


def test_section_backtracks_from_baseline_and_continues_at_iteration_limit(
        threading, trajectory_problem, monkeypatch):
    line, reference, measurement = trajectory_problem
    line['roll'] = 0.
    build = threading.build_trajectory_corr_optimizer

    def inaccurate_response(*args, **kwargs):
        optimizer = build(*args, **kwargs)
        # A model response five times too small proposes a fivefold overshoot.
        optimizer.set_response(.2 * optimizer.response.matrix)
        return optimizer

    monkeypatch.setattr(threading, 'build_trajectory_corr_optimizer', inaccurate_response)
    knobs = ['trim_h0', 'trim_h1', 'trim_v0', 'trim_v1']
    acquisitions = []
    run = measurement.run

    def acquire():
        acquisitions.append(np.array(line.get(knobs)))
        return run()

    monkeypatch.setattr(measurement, 'run', acquire)
    svd_calls = []
    svd = np.linalg.svd

    def counted_svd(*args, **kwargs):
        svd_calls.append(1)
        return svd(*args, **kwargs)

    monkeypatch.setattr(np.linalg, 'svd', counted_svd)
    result = threading.correct_trajectory_section(
        measurement, reference, bpm_tol=1e-12)
    assert not result.converged and result.status == 'iteration_limit'
    assert result.iterations == 5 and len(svd_calls) == 2
    assert [trial['gain'] for trial in result.history] == [1., .5, .25] * 5
    assert [trial['accepted'] for trial in result.history] == [False, False, True] * 5
    baseline = acquisitions[0]
    for iteration in range(5):
        full, half, quarter = acquisitions[1 + 3*iteration:4 + 3*iteration]
        np.testing.assert_allclose(half, baseline + .5 * (full - baseline), atol=1e-18)
        np.testing.assert_allclose(quarter, baseline + .25 * (full - baseline), atol=1e-18)
        baseline = quarter
    np.testing.assert_array_equal(line.get(knobs), acquisitions[-1])
    accepted = [trial for trial in result.history if trial['accepted']]
    objectives = [trial['rms_x']**2 + trial['rms_y']**2 for trial in accepted]
    assert np.all(np.diff(objectives) < 0.)


def test_section_stall_restores_baseline_without_raising(threading, trajectory_problem, monkeypatch):
    line, reference, measurement = trajectory_problem
    build = threading.build_trajectory_corr_optimizer

    def wrong_sign_response(*args, **kwargs):
        optimizer = build(*args, **kwargs)
        optimizer.set_response(-optimizer.response.matrix)
        return optimizer

    monkeypatch.setattr(threading, 'build_trajectory_corr_optimizer', wrong_sign_response)
    knobs = ['trim_h0', 'trim_h1', 'trim_v0', 'trim_v1']
    baseline = line.get(knobs)
    result = threading.correct_trajectory_section(measurement, reference)
    assert not result.converged and result.status == 'stalled'
    assert result.iterations == 1 and len(result.history) == 5
    assert not any(trial['accepted'] for trial in result.history)
    assert result.trajectory is result.initial_trajectory
    np.testing.assert_array_equal(line.get(knobs), baseline)


@pytest.mark.parametrize('failed_acquisition', [1, 2])
@pytest.mark.parametrize('failure', ['invalid', 'missing'])
def test_section_missing_readings_are_fatal_and_restore_baseline(
        threading, trajectory_problem, monkeypatch, failed_acquisition, failure):
    line, reference, measurement = trajectory_problem
    run = measurement.run
    calls = []

    def acquire():
        calls.append(1)
        trajectory = run()
        if len(calls) == failed_acquisition:
            if failure == 'missing':
                return trajectory.rows[[1]]
            trajectory.valid[0] = False
            trajectory.bx[0] = np.nan
        return trajectory

    monkeypatch.setattr(measurement, 'run', acquire)
    knobs = ['trim_h0', 'trim_h1', 'trim_v0', 'trim_v1']
    baseline = line.get(knobs)
    with pytest.raises(RuntimeError, match=r'Threading section.*bpm1'):
        threading.correct_trajectory_section(measurement, reference)
    assert len(calls) == failed_acquisition  # Fatal trials are not retried.
    np.testing.assert_array_equal(line.get(knobs), baseline)


def test_section_excludes_zero_response_bpm_but_reports_its_reading(
        threading, trajectory_problem):
    line, reference, _ = trajectory_problem
    line['dx_start'], line['dy_start'] = .002, -.003
    alignment = line.metadata['tuning_errors']['bpm_alignment_variables']['bpm_start']
    alignment.update(shift_x='dx_start', shift_y='dy_start')
    measurement = threading.TrajectoryMeasurement(line, ['bpm1', 'bpm_start', 'bpm0'])
    result = threading.correct_trajectory_section(measurement, reference)
    assert result.converged and result.iterations == 1
    for plane, opt in zip('xy', result.optimizers):
        np.testing.assert_array_equal(opt.mask_correctable, [True, False, True])
        assert [target.tar for target in opt.targets] == [('b' + plane, 'bpm1'),
                                                        ('b' + plane, 'bpm0')]
        assert opt.response.matrix.shape == (2, 2)
        metrics = opt.compute_metrics(result.trajectory)
        assert metrics['all_valid']
        assert metrics['bpm_rms'] < 50e-6
        assert metrics['bpm_rms_all'] > 1e-3
        assert result.trajectory['b' + plane, 'bpm_start'] == result.initial_trajectory[
            'b' + plane, 'bpm_start']
    assert result.history[0]['rms_all_x'] > result.history[0]['rms_x']
    assert result.history[0]['rms_all_y'] > result.history[0]['rms_y']


def test_correctable_bpm_selection_is_separate_for_each_plane(threading, trajectory_problem):
    line, reference, measurement = trajectory_problem
    # This vertical circuit has no corrector before bpm0; horizontal still does.
    line.metadata['correction_knobs']['orbit']['y'] = dict(
        correctors=['v1', 'v2'], knobs=['trim_v1', 'trim_v2'])
    trajectory = measurement.run()
    horizontal, vertical = [threading.build_trajectory_corr_optimizer(
        measurement, reference, trajectory, plane=plane, bpm_tol=50e-6) for plane in 'xy']
    np.testing.assert_array_equal(horizontal.mask_correctable, [True, True])
    np.testing.assert_array_equal(vertical.mask_correctable, [True, False])
    assert [target.tar for target in vertical.targets] == [('by', 'bpm1')]
    assert vertical.compute_metrics(trajectory)['bpm_rms'] == abs(trajectory['by', 'bpm1'])


@pytest.mark.parametrize('failed_acquisition', [1, 2])
@pytest.mark.parametrize('failure', ['invalid', 'missing'])
def test_excluded_bpm_readings_remain_fatal(
        threading, trajectory_problem, monkeypatch, failed_acquisition, failure):
    line, reference, _ = trajectory_problem
    measurement = threading.TrajectoryMeasurement(line, ['bpm1', 'bpm_start', 'bpm0'])
    run = measurement.run
    calls = []

    def acquire():
        calls.append(1)
        trajectory = run()
        if len(calls) == failed_acquisition:
            if failure == 'missing':
                return trajectory.rows[[0, 2]]
            trajectory.valid[1] = False
            trajectory.bx[1] = np.nan
        return trajectory

    monkeypatch.setattr(measurement, 'run', acquire)
    knobs = ['trim_h0', 'trim_h1', 'trim_v0', 'trim_v1']
    baseline = line.get(knobs)
    with pytest.raises(RuntimeError, match=r'Threading section.*bpm_start'):
        threading.correct_trajectory_section(measurement, reference)
    assert len(calls) == failed_acquisition
    np.testing.assert_array_equal(line.get(knobs), baseline)


def test_threading_keeps_upstream_fixed_and_uses_unused_boundary_correctors(
        threading, trajectory_problem, monkeypatch):
    line, reference, _ = trajectory_problem
    section_results = []
    correct_section = threading.correct_trajectory_section

    def correct(*args, **kwargs):
        result = correct_section(*args, **kwargs)
        section_results.append((result, line.get(['trim_h0', 'trim_v0'])))
        return result

    monkeypatch.setattr(threading, 'correct_trajectory_section', correct)
    track = line.track
    launches = []

    def track_from_injection(particle, **kwargs):
        np.testing.assert_array_equal(
            [particle.x[0], particle.px[0], particle.y[0], particle.py[0],
             particle.zeta[0], particle.delta[0], particle.at_element[0], particle.at_turn[0]], 0.)
        launches.append(kwargs['ele_stop'])
        return track(particle, **kwargs)

    monkeypatch.setattr(line, 'track', track_from_injection)
    result = threading.thread_trajectory(line, reference, section_length=1.5)
    assert result.status == 'completed' and result.converged
    assert len(result.sections) == len(section_results) == 2
    assert result.sections[0]['corrector_knobs'] == ['trim_h0', 'trim_v0']
    assert result.sections[1]['corrector_knobs'] == ['trim_h1', 'trim_v1']
    # h1/v1 are before the old tracking endpoint but after its last BPM.
    assert line.element_names.index('h1') < result.sections[0]['stop']
    assert result.sections[1]['corrector_start'] == line.element_names.index('bpm0') + 1
    np.testing.assert_array_equal(section_results[0][1], section_results[1][1])
    for coordinate in ('x', 'px', 'y', 'py', 'bx', 'by'):
        np.testing.assert_array_equal(result.trajectory[coordinate][:2],
                                      section_results[0][0].trajectory[coordinate])
    assert result.trajectory.name.tolist() == ['bpm_start', 'bpm0', 'bpm1']
    assert result.trajectory.particle.at_turn[0] == 1
    assert launches[-1] == len(line.element_names)
    np.testing.assert_array_equal(result.before_bx[:2], section_results[0][0].initial_trajectory.bx)
    assert result.before_bx[2] == section_results[1][0].initial_trajectory.bx[2]
    np.testing.assert_array_equal(result.mask_correctable['x'], [False, True, True])
    np.testing.assert_array_equal(line.get(['trim_h2', 'trim_v2']), [2e-4, -1e-4])


def test_threading_continues_after_unmet_section_goals(threading, trajectory_problem):
    line, reference, _ = trajectory_problem
    result = threading.thread_trajectory(
        line, reference, section_length=1.5, max_iterations=0)
    assert result.status == 'completed' and not result.converged
    assert len(result.sections) == 2
    assert all(section['status'] == 'iteration_limit' for section in result.sections)
    assert result.trajectory.particle.at_turn[0] == 1


def test_threading_tracks_final_range_without_new_bpms(threading, trajectory_problem):
    line, reference, _ = trajectory_problem
    for plane in 'xy':
        line.metadata['correction_knobs']['orbit'][plane]['monitors'] = ['bpm_start', 'bpm0']
    result = threading.thread_trajectory(
        line, reference, section_length=1.5)
    assert len(result.sections) == 1
    assert result.sections[0]['stop'] < len(line.element_names)
    assert result.trajectory.name.tolist() == ['bpm_start', 'bpm0']
    assert result.trajectory.particle.at_turn[0] == 1


def test_threading_propagates_fatal_section_failure(threading, trajectory_problem, monkeypatch):
    line, reference, _ = trajectory_problem
    correct_section = threading.correct_trajectory_section
    completed = []

    def correct(*args, **kwargs):
        if completed:
            raise RuntimeError('Invalid BPM in second section')
        result = correct_section(*args, **kwargs)
        completed.append(line.get(['trim_h0', 'trim_v0']))
        return result

    monkeypatch.setattr(threading, 'correct_trajectory_section', correct)
    with pytest.raises(RuntimeError, match='Invalid BPM in second section'):
        threading.thread_trajectory(line, reference, section_length=1.5)
    np.testing.assert_array_equal(line.get(['trim_h0', 'trim_v0']), completed[0])


def test_trajectory_noise_preserves_truth_and_invalid_readings(threading, temp_context_default_func):
    line = xt.Line(elements={
        'kick': xt.Multipole(knl=[-1e-4]), 'drift': xt.Drift(length=1.),
        'bpm1': xt.Marker(), 'aperture': xt.LimitRect(min_x=-1e-5, max_x=1e-5),
        'bpm2': xt.Marker()})
    line.particle_ref = xt.Particles(p0c=1e9)
    line.build_tracker()
    bpms = ['bpm1', 'bpm2']
    install_zero_bpm_alignment(line, bpms)
    noiseless = threading.TrajectoryMeasurement(line, bpms, enable_apertures=True).run()
    measured = threading.TrajectoryMeasurement(line, bpms, enable_apertures=True,
        noise_std=1e-6, rng=np.random.default_rng(42)).run()
    np.testing.assert_array_equal(measured.x, noiseless.x)
    np.testing.assert_array_equal(measured.valid, [True, False])
    noise = np.random.default_rng(42).normal(scale=1e-6, size=(2, 2))
    assert measured.bx[0] - noiseless.bx[0] == pytest.approx(noise[0, 0])
    assert measured.by[0] - noiseless.by[0] == pytest.approx(noise[1, 0])
    assert np.isnan(measured.bx[1]) and np.isnan(measured.by[1])
