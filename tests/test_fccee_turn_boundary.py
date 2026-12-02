"""Two-turn response, BPM visit targets and closure with fixed upstream trims."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import xtrack as xt


@pytest.fixture
def boundary_problem(monkeypatch, temp_context_default_func):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    threading = importlib.import_module('corr_threading')
    elements = {}
    for i in range(8):
        elements.update({
            f'h{i}': xt.Multipole(knl=[0.]), f'v{i}': xt.Multipole(ksl=[0.]),
            f'qf{i}': xt.Quadrupole(length=.4, k1=.5),
            f'df{i}': xt.Drift(length=1.), f'bpm{i}': xt.Marker(),
            f'qd{i}': xt.Quadrupole(length=.4, k1=-.45),
            f'dd{i}': xt.Drift(length=1.)})
    elements.update(h_end=xt.Multipole(knl=[0.]), v_end=xt.Multipole(ksl=[0.]),
                    tail=xt.Drift(length=.3))
    line = xt.Line(elements=elements)
    line.particle_ref = xt.Particles(p0c=1e9)
    bpms = [f'bpm{i}' for i in range(8)]
    line['bpm_zero'] = 0.
    line.metadata['tuning_errors'] = dict(bpm_alignment_variables={
        name: dict(shift_x='bpm_zero', shift_y='bpm_zero', rot_s_rad='bpm_zero') for name in bpms})
    line.metadata['correction_knobs'] = dict(orbit={})
    for plane, prefix, field, sign in [('x', 'h', 'knl', -1.), ('y', 'v', 'ksl', 1.)]:
        correctors = [prefix + str(i) for i in range(8)] + [prefix + '_end']
        knobs = ['trim_' + name for name in correctors]
        line.metadata['correction_knobs']['orbit'][plane] = dict(
            correctors=correctors, knobs=knobs, monitors=bpms)
        for name, knob in zip(correctors, knobs):
            line[knob] = 0.
            getattr(line.ref[name], field)[0] = sign * line.ref[knob]
    line.build_tracker()
    reference = line.twiss4d(chrom=False)
    return threading, line, reference, bpms


@pytest.mark.parametrize('plane', ['x', 'y'])
def test_second_turn_response_matches_repeated_kicks(boundary_problem, plane):
    threading, line, reference, bpms = boundary_problem
    builder = importlib.import_module('response_builders').trajectory_response
    measurement = threading.TrajectoryMeasurement(line, bpms, num_turns=2, end='h2')
    trajectory = measurement.run()
    prefix = 'h' if plane == 'x' else 'v'
    correctors = [prefix + '0', prefix + '7', prefix + '_end']
    response = builder(reference, trajectory.name, correctors, plane, turns=trajectory.turn)
    measured = np.empty_like(response)
    step = 1e-7
    for column, name in enumerate(correctors):
        line['trim_' + name] = step
        plus = measurement.run()
        line['trim_' + name] = -step
        minus = measurement.run()
        line['trim_' + name] = 0.
        measured[:, column] = (plus[plane] - minus[plane]) / (2 * step)
    # Includes a corrector revisited on turn two and the final corrector after
    # the last first-turn BPM, whose response exists only on the second turn.
    np.testing.assert_allclose(response, measured, rtol=1e-6, atol=1e-8)
    np.testing.assert_array_equal(response[trajectory.turn == 0, -1], 0.)
    assert np.any(response[trajectory.turn == 1, -1] != 0.)


def test_turn_boundary_corrects_only_final_window_and_uses_distinct_visits(boundary_problem):
    threading, line, reference, _ = boundary_problem
    line.vars.update({'trim_h0': 1e-8, 'trim_v0': -2e-8,
                      'trim_h6': 3e-5, 'trim_v6': -4e-5,
                      'trim_h_end': -2e-5, 'trim_v_end': 1e-5})
    upstream = ['trim_h' + str(i) for i in range(6)] + ['trim_v' + str(i) for i in range(6)]
    before = line.get(upstream)
    result = threading.close_trajectory(line, reference, window_length=7., bpm_tol=1e-6,
                                       log=lambda msg: None)
    assert result.converged and result.iterations <= 2
    assert np.all(result.window_rms <= 1e-6)
    np.testing.assert_array_equal(line.get(upstream), before)
    assert result.trajectory.particle.at_turn[0] == 1
    assert not line.tracker.track_flags.XS_FLAG_IGNORE_LOCAL_APERTURE
    assert not line.tracker.track_flags.XS_FLAG_IGNORE_GLOBAL_APERTURE
    for plane, prefix, opt in zip('xy', ('h', 'v'), result.optimizers):
        assert [vary.name for vary in opt.vary] == [f'trim_{prefix}6', f'trim_{prefix}7',
                                                   f'trim_{prefix}_end']
        assert all(target.action is opt.measurement and target.value == 0.
                   and target.weight == 1. for target in opt.targets)
        assert opt.rcond == 1e-10
        target_values = [target.eval({opt.measurement: result.trajectory}) for target in opt.targets]
        np.testing.assert_array_equal(target_values, result.trajectory['b' + plane][opt.mask_correctable])
        assert ('b' + plane, ('bpm0', 1)) in [target.tar for target in opt.targets]
        assert ('b' + plane, ('bpm0', 0)) not in [target.tar for target in opt.targets]
    assert threading._boundary_objective(result.optimizers, result.trajectory) < threading._boundary_objective(
        result.optimizers, result.initial_trajectory)


def test_boundary_objective_weights_readings_equally(boundary_problem):
    threading, line, reference, _ = boundary_problem
    result = threading.close_trajectory(line, reference, window_length=7., log=lambda msg: None)
    trajectory = result.trajectory
    trajectory.bx[:] = 2e-4
    trajectory.by[:] = 3e-4
    expected = sum(np.count_nonzero(opt.mask_correctable) * amplitude**2
                   for opt, amplitude in zip(result.optimizers, (2e-4, 3e-4)))
    assert threading._boundary_objective(result.optimizers, trajectory) == pytest.approx(expected)


def test_turn_boundary_invalid_reading_outside_target_windows_is_fatal(
        boundary_problem, monkeypatch):
    threading, line, reference, _ = boundary_problem
    line['trim_h6'] = 3e-5
    baseline = line.get(['trim_h6', 'trim_h7', 'trim_h_end', 'trim_v6', 'trim_v7', 'trim_v_end'])
    run = threading.TrajectoryMeasurement.run
    calls = []

    def acquire(self, **kwargs):
        trajectory = run(self, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            trajectory.valid[0] = False  # bpm0 on turn one is not a target.
            trajectory.bx[0] = np.nan
        return trajectory

    monkeypatch.setattr(threading.TrajectoryMeasurement, 'run', acquire)
    with pytest.raises(RuntimeError, match='bpm0'):
        threading.close_trajectory(line, reference, window_length=7., bpm_tol=1e-6,
                                   log=lambda msg: None)
    assert len(calls) == 2
    np.testing.assert_array_equal(
        line.get(['trim_h6', 'trim_h7', 'trim_h_end', 'trim_v6', 'trim_v7', 'trim_v_end']), baseline)
