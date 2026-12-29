"""Response reuse and orbit/tune feedback must retain the requested physical state."""
from types import SimpleNamespace
import numpy as np
import pytest
from measurement_helpers import SyntheticIPFeedback
import xtrack as xt

from fccee_tuning.corrections.orbit_tune_feedback import (
    CHROMATIC_FEEDBACK, IPFeedbackSettings, IPOrbitTuneFeedback)
from fccee_tuning.commissioning.commissioning_settings import IPSettings
from fccee_tuning.corrections import corr_waist
from fccee_tuning.corrections.correction_optimizer import CorrectionOptimizer
from fccee_tuning.responses import response_cache as cache
from fccee_tuning.responses.ip_references import measure_chromatic_columns


def waist_problem(monkeypatch, *, settings=None):
    knobs = ['left', 'right']
    initial = np.array([0.003, -0.002])
    scales = np.array([1e-5, 3e-6])
    magnets = ['qd0al.1.p', 'qf1br.1.p']
    line = xt.Line(elements={name: xt.Quadrupole(length=1e-3/scale)
                             for name, scale in zip(magnets, scales)})
    line.metadata['correction_knobs'] = dict(optics=dict(knobs=knobs, quadrupoles=magnets))
    line.set(knobs, initial)
    line.set(['orbit', 'tune'], [0., 0.])
    line.metadata['commissioning'] = dict(fixed_taper_sha256='fixed')
    names = [*magnets, 'c', 'ip']
    readings = []

    def twiss(left, right):
        data = {k: np.zeros(4) for k in ('x', 'y', 'dx', 'dy', 'alfx', 'alfy', 'px')}
        data.update(qx=3., qy=4., qs=.01, name=np.array(names),
                    mux=np.arange(4.) + 50*left, muy=np.arange(4.),
                    betx=np.r_[np.full(3, 1+.01*left), 1.], bety=np.ones(4))
        data['alfx'][-1] = .01*(left-1)
        data['alfy'][-1] = .02*right
        data['px'][-1] = 2*left
        return xt.Table(data, col_names=[k for k, v in data.items() if np.ndim(v) == 1])

    def evaluate():
        total = (np.asarray(line.get(knobs)) - initial) / scales
        readings.append(total)
        line.set(['orbit', 'tune'], [len(readings), -len(readings)])
        return twiss(*total), [dict(orbit=dict(after={'x': 0., 'y': 0.}), tune_error=[0., 0.])]

    base = twiss(0., 0.)
    reference = SimpleNamespace(twiss=base, bpm_indices=np.arange(3), ip_indices=np.array([3]),
        bpm_norm=np.sqrt(3), twiss_kwargs=dict(delta0=0., radiation_method='kick_as_co'), reference_dir=None)
    monkeypatch.setattr(corr_waist, 'ip_metrics', lambda reading_or_twiss, reference: dict(
        max_ip_alpha=abs(reading_or_twiss.alfx[-1]), max_ip_beta_relative_error=0.))
    feedback = SyntheticIPFeedback(incoming_twiss=base, names=['orbit', 'tune'],
                               reset=lambda: line.set(['orbit', 'tune'], [0., 0.]), correct=evaluate)
    settings = settings or IPSettings(waist_alpha_tolerance=1e-4, response_workers=1)
    correction = corr_waist.build_waist_correction(
        line, reference, feedback, base, settings=settings, nominal=True)
    return correction, initial, scales, readings


def test_waist_probes_and_metrics_do_not_need_the_parent_correction(monkeypatch):
    import weakref

    correction, initial, scales, readings = waist_problem(monkeypatch)
    measurement, optimizer = correction.measurement, correction.optimizer
    parent = weakref.ref(correction)
    del correction
    assert parent() is None

    measurement.line.set(measurement.knobs, initial + scales * [1., 0.])
    with measurement.ideal_probes():
        measured = measurement.run()
    assert measured.acquisition.ideal
    assert optimizer.goal(measured)
    assert optimizer.compute_metrics(measured)['bpm_beta_change_rms']['betx'] == pytest.approx(.01)
    assert len(readings) == 1


def test_waist_builder_checks_cache_and_reports_physical_trims(monkeypatch):
    nominal, initial, _, readings = waist_problem(monkeypatch)
    response = nominal.measure_response()
    readings.clear()
    reference, feedback = nominal.reference, nominal.feedback
    response_spec = dict(steps=[v.step for v in nominal.optimizer.vary], taper='fixed', **reference.twiss_kwargs)

    def build(**overrides):
        return corr_waist.build_waist_correction(
            nominal.line, reference, feedback, feedback.incoming_twiss, settings=nominal.optimizer.settings,
            response=response, response_spec=dict(response_spec, **overrides))

    with pytest.raises(ValueError, match='requires a prepared response'):
        corr_waist.build_waist_correction(nominal.line, reference, feedback, feedback.incoming_twiss,
                                          settings=nominal.optimizer.settings)
    for mismatch in [dict(steps=[.1, .2]), dict(taper='other'), dict(delta0=.01),
                     dict(radiation_method='full')]:
        with pytest.raises(ValueError, match='waist probe settings'):
            build(**mismatch)
    correction = build()
    assert correction.response_spec == response_spec
    assert not readings
    assert correction.correct()['target_met']
    report = correction.trim_report()
    assert list(report) == correction.knobs
    np.testing.assert_array_equal([v['before'] for v in report.values()], initial)
    np.testing.assert_array_equal([v['after'] for v in report.values()], correction.retained_knobs)


def test_gain_scan_retries_from_the_same_point_and_keeps_first_improvement(monkeypatch):
    correction, initial, scales, readings = waist_problem(monkeypatch)
    total = np.array([.25, 0.])
    correction.set(initial + scales * total)
    correction.retain(correction.measure())
    start = correction.retained_reading.acquisition.knob_values.copy()
    # An unrelated change on the live machine must not shift any trial.
    correction.set(initial - scales)
    correct = correction.feedback.correct

    def feedback():
        result = correct()
        if len(readings) == 2:
            raise RuntimeError('failed feedback')
        return result

    monkeypatch.setattr(correction.feedback, 'correct', feedback)
    dk = np.array([scales[0], 0.])
    accept = correction.is_accepted
    def reject_second(*args, **kwargs):
        accepted, info = accept(*args, **kwargs)
        return accepted and len(readings) != 3, info
    monkeypatch.setattr(correction, 'is_accepted', reject_second)
    accepted, trials = correction.scan_gains(dk)
    assert accepted is True
    assert [t['gain'] for t in trials] == [1., .5, .25]
    for trial in trials:
        assert {'gain', 'accepted', 'objective', 'metrics', 'error'} <= trial.keys()
    assert [t['accepted'] for t in trials] == [False, False, True]
    assert 'failed feedback' in trials[0]['error']
    assert trials[0]['objective'] is trials[0]['metrics'] is None
    assert trials[-1] is correction.last_trial
    assert trials[-1]['metrics'] is correction.retained_metrics
    assert trials[-1]['error'] is None
    assert trials[2]['objective'] == correction.objective(correction.retained_reading)
    np.testing.assert_allclose(np.array(readings)[:, 0], [.25, 1.25, .75, .5])
    np.testing.assert_array_equal(correction.line.get(correction.knobs), start + .25 * dk)
    np.testing.assert_array_equal(correction.retained_reading.acquisition.knob_values, start + .25 * dk)
    np.testing.assert_array_equal(correction.line.get(['orbit', 'tune']), [4., -4.])


def test_gain_scan_override_and_rollback_after_rejection(monkeypatch):
    correction, initial, scales, readings = waist_problem(monkeypatch)
    measured = correction.measure()
    correction.retain(measured)

    accepted, trials = correction.scan_gains(-scales, gains=(.5,))

    assert not accepted
    assert [row['gain'] for row in trials] == [.5]
    np.testing.assert_allclose(readings, [[0., 0.], [-.5, -.5]])
    assert correction.retained_reading is measured
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial)
    np.testing.assert_array_equal(correction.line.get(['orbit', 'tune']), [1., -1.])


def test_gain_scan_rejects_invalid_directions_before_setting_knobs(monkeypatch):
    correction, initial, _, readings = waist_problem(monkeypatch)
    for dk in ([.001], [.001, np.nan], [.001, np.inf]):
        with pytest.raises(ValueError, match='physical increment'):
            correction.scan_gains(dk)
    assert not readings
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial)


def test_waist_limits_the_physical_direction_before_trying_gains(monkeypatch):
    settings = IPSettings(max_iterations=1, waist_alpha_tolerance=1e-4)
    correction, initial, scales, readings = waist_problem(monkeypatch, settings=settings)
    opt = correction.optimizer
    dk = scales * np.array([40., -12.])
    monkeypatch.setattr(opt, 'correction_direction', lambda reading, **kwargs: dk)
    np.testing.assert_allclose(correction.correction_direction(correction.retained_reading), dk / 2)
    result = correction.correct()
    gains = np.array([1., .5, .25, .125, .0625])
    np.testing.assert_allclose(readings[1:], gains[:, None] * [20., -6.])
    # Only the smallest gain lowers the objective, from 1 to about 0.627.
    assert result['accepted_steps'] == 1
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial + dk / 32.)


def test_ip_installation_failure_restores_trims_and_propagates(monkeypatch):
    correction, initial, scales, readings = waist_problem(monkeypatch)
    measured = correction.measure()
    correction.retain(measured)

    def fail(values):
        correction.line.set(correction.knobs, values)
        correction.feedback.reset()
        raise ValueError('Failed to install trial')

    monkeypatch.setattr(correction, 'set', fail)
    with pytest.raises(ValueError, match='Failed to install trial'):
        correction.scan_gains(scales)
    assert len(readings) == 1
    assert correction.retained_reading is measured
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial)
    np.testing.assert_array_equal(correction.line.get(['orbit', 'tune']), [1., -1.])


def test_gain_scan_restores_trims_on_interruption(monkeypatch):
    correction, initial, scales, readings = waist_problem(monkeypatch)
    measured = correction.measure()
    correction.retain(measured)

    def interrupt(row, trial, candidate):
        assert candidate is not None
        np.testing.assert_array_equal(trial, initial + scales)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        correction.scan_gains(scales, diagnostics=interrupt)
    assert correction.retained_reading is measured
    assert len(readings) == 2
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial)
    np.testing.assert_array_equal(correction.line.get(['orbit', 'tune']), [1., -1.])


def test_waist_phase_advances_include_wrap_and_ignore_common_phase(monkeypatch):
    correction, _, _, _ = waist_problem(monkeypatch)
    tw = correction.reference.twiss
    tw.mux[:] = [3., 5., 9., 0.]
    tw.muy[:] = [6., 5., 9., 0.]
    for shift in (0., 7.):
        tw.mux[:] += shift
        tw.muy[:] -= shift
        measured = correction.measurement.from_twiss(tw, ideal=True)
        for key, expected in [('dmux', [2., 4., -3.]), ('dmuy', [-1., 4., 1.])]:
            np.testing.assert_allclose(measured[key][:3], expected)
        assert measured.qx == 3. and measured['alfx', 'ip'] == -.01


def test_waist_targets_use_physical_columns_without_configuring_the_readout(monkeypatch):
    correction, _, _, readings = waist_problem(monkeypatch)
    m = correction.initial_reading
    opt = correction.optimizer
    ref = correction.reference

    # px and BPM beta are available even though the fit never requested them.
    assert 'value' not in m and 'residual' not in m
    assert m['px', 'ip'] == 0.
    np.testing.assert_array_equal(m.betx[ref.bpm_indices], 1.)
    columns = list(m.cols.names)
    targets = corr_waist.build_waist_targets(correction.measurement, ref, m)
    extra = correction.measurement.target('px', at=['ip'], value=0.)
    assert len(targets) == len(opt.targets) == 12
    again = correction.measurement.read(m.acquisition)
    assert list(again.cols.names) == columns
    assert np.shares_memory(m.betx, again.betx)
    np.testing.assert_array_equal(extra.runeval(action_results=[again]), [0.])

    # Exercise the natural log and the very last response row on a new acquisition.
    def perturb_beta(data):
        data.betx[-1] *= np.exp(.005)

    def perturb_dispersion(data):
        data.dy[2] += 2e-4 * ref.bpm_norm

    monkeypatch.setattr(correction.measurement.beta_measurement, '_apply_noise', perturb_beta)
    monkeypatch.setattr(correction.measurement.dispersion_measurement, '_apply_noise', perturb_dispersion)
    other = correction.measurement.from_twiss(m.twiss)
    residual = opt.weighted_residual(other)
    expected = np.zeros(24)
    expected[14] = -1.  # IP alpha x
    expected[16] = 1.   # log(beta x)
    expected[-1] = 2.   # last BPM Dy
    np.testing.assert_allclose(residual, expected, atol=1e-12)
    assert correction.objective(m) == pytest.approx(1.)
    assert other['betx', 'ip'] == pytest.approx(np.exp(.005))
    assert not readings


def test_waist_uses_the_same_retained_reading_for_fit_and_goal(monkeypatch):
    correction, _, _, readings = waist_problem(monkeypatch)
    opt = correction.optimizer
    measurement = correction.measurement
    beta = measurement.beta_measurement
    calls = []

    def offset(data):
        calls.append(True)
        data['alfx'][-1] += .01
        data['uncertainty']['alfx'] = .003
        data['uncertainty']['betx'] = np.full(4, .02)

    monkeypatch.setattr(beta, '_apply_noise', offset)
    opt.set_response(correction.measure_response())
    assert not calls
    readings.clear()
    measured = correction.measure()
    assert measured.twiss.alfx[-1] == -.01
    assert measured['alfx', 'ip'] == 0.
    assert measured.uncertainty['alfx'] == .003
    assert measured.uncertainty['betx'][-1] == .02
    np.testing.assert_allclose(opt.correction_direction(measured), 0.)
    measured.twiss.alfx[-1] = 99.
    correction.retained_reading = None
    assert opt.compute_metrics(measured)['max_ip_alpha'] == 0.
    assert opt.goal(measured)
    assert len(calls) == len(readings) == 1
    assert beta.read(measured.acquisition).alfx[-1] == 0.


def test_waist_optimizer_matches_total_trim_solve_after_partial_step(monkeypatch):
    correction, initial, scales, readings = waist_problem(monkeypatch)
    opt = correction.optimizer
    ev = correction.measurement
    assert isinstance(opt, CorrectionOptimizer)
    assert not readings
    start = opt.get_knob_values()
    matrix = correction.measure_response()
    assert opt.get_knob_values() == start
    assert len(readings) == 4
    readings.clear()
    opt.set_response(matrix)
    assert len(opt.targets) == 12
    assert opt.n_objectives == 24 == len(opt.response.rows)
    assert 'bpm_dmux[c]' in opt.response.rows
    assert 'bpm_log_betx[qd0al.1.p]' not in opt.response.rows
    svd = opt.response.svd
    weights = np.repeat([t.weight for t in opt.targets], [1, 1, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3])
    weighted = matrix * weights[:, None] * scales
    np.testing.assert_allclose(svd.matrix, weighted)
    for total in (np.zeros(2), np.array([0.5, -1.25])):
        correction.set(initial + total * scales)
        measured = ev.run()
        before = opt.get_knob_values()
        step = opt.correction_direction(measured, knob_regularization_weight=.03,
                                        knob_regularization_target=start)
        expected = np.array([1/(1+.03**2), 0.]) - total
        np.testing.assert_allclose(step / scales, expected, atol=1e-12)
        assert opt.get_knob_values() == before
        assert opt.response.svd is svd
    assert len(readings) == 2

    # Reject the full first step so the second solve starts away from the target.
    accept = correction.is_accepted
    def reject_first(*args, **kwargs):
        accepted, info = accept(*args, **kwargs)
        return accepted and len(readings) != 2, info
    monkeypatch.setattr(correction, 'is_accepted', reject_first)
    readings.clear()
    result = correction.correct()
    assert result['accepted_steps'] == 2
    assert result['objective'] == correction.objective(correction.retained_reading)
    np.testing.assert_allclose(readings[2], .5 * readings[1], atol=1e-12)
    np.testing.assert_allclose(ev.line.get(ev.knobs), initial + readings[1] * scales)


def test_waist_probes_reset_feedback_and_rollback_never_runs_it(monkeypatch):
    correction, initial, scales, readings = waist_problem(monkeypatch)
    initial_reading = correction.initial_reading
    assert correction.retained_reading is initial_reading
    assert correction.last_feedback is None
    np.testing.assert_array_equal(initial_reading.acquisition.knob_values, initial)
    resets = []
    reset = correction.feedback.reset

    def record_reset():
        resets.append(len(readings))
        reset()

    monkeypatch.setattr(correction.feedback, 'reset', record_reset)
    correction.set(initial + scales)
    assert not resets
    # A response probe can write the knobs via Xdeps without calling set().
    first = correction.measure(ideal=True)
    second = correction.measure()
    assert resets == [0, 1]
    assert first.acquisition.ideal and not second.acquisition.ideal
    assert correction.retained_reading is initial_reading
    correction.retain(first)
    assert correction.twiss is first.twiss
    np.testing.assert_array_equal(correction.line.get(correction.feedback.names), [2., -2.])
    correction.restore(initial_reading.acquisition)
    assert correction.retained_reading is first
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial)
    np.testing.assert_array_equal(correction.line.get(correction.feedback.names), [0., 0.])
    assert resets == [0, 1] and len(readings) == 2


@pytest.mark.parametrize('orbit, tune', [(1.01e-9, 0.), (0., -1.01e-7)])
def test_waist_feedback_failure_leaves_retained_state_unchanged(monkeypatch, orbit, tune):
    correction, *_ = waist_problem(monkeypatch)
    rows = [dict(orbit=dict(after=dict(x=orbit, y=0.)), tune_error=[0., tune])]
    monkeypatch.setattr(correction.feedback, 'correct', lambda: (None, rows))
    with pytest.raises(RuntimeError, match='Inner correction failed'):
        correction.measure()
    assert correction.retained_reading is correction.initial_reading
    assert correction.twiss is correction.initial_reading.twiss


def test_waist_replays_a_partial_step_without_access_to_the_machine(monkeypatch):
    correction, initial, scales, readings = waist_problem(monkeypatch)
    opt = correction.optimizer
    opt.set_response(correction.measure_response())
    svd = opt.response.svd
    total = np.array([.5, -1.25])
    correction.set(initial + total * scales)
    saved = correction.measure()
    correction.retain(saved)
    metrics = opt.compute_metrics(saved)
    step = correction.correction_direction(saved)
    np.testing.assert_allclose(step / scales, [1/(1+.03**2)-.5, 1.25], atol=1e-12)
    assert not opt.goal(saved)
    correction.set(initial + scales * [1., 0.])
    other = correction.measure()
    assert opt.goal(other)
    assert correction.retained_reading is saved
    assert correction.twiss is saved.twiss
    correction.retain(other)
    count = len(readings)
    with monkeypatch.context() as patch:
        patch.setattr(correction.feedback, 'correct', lambda: pytest.fail('Unexpected feedback'))
        patch.setattr(correction.line, 'get', lambda *_: pytest.fail('Read live line'))
        for vary in opt.vary:
            patch.setattr(vary, 'container', {})
        np.testing.assert_array_equal(correction.correction_direction(saved), step)
        assert correction.objective(saved) == pytest.approx(.5**2 + 2.5**2 + .03**2*(total @ total))
        assert correction.objective(other) == pytest.approx(.03**2)
        prediction = correction.predicted_objective(saved, step)
        assert prediction == pytest.approx(.03**2 / (1 + .03**2))
        assert correction.predicted_objective(saved, step, return_change=True) == pytest.approx(
            prediction - correction.objective(saved))
        assert correction.is_accepted(other, saved) is True
        assert correction.is_accepted(saved, other) is False
        assert correction.is_accepted(saved, saved) is False
        keep, info = correction.is_accepted(other, saved, return_info=True)
        assert keep
        assert info['objective'] == pytest.approx(.03**2)
        assert info['metrics'] == opt.compute_metrics(other)
        np.testing.assert_allclose(info['residual'], 0., atol=1e-10)
        assert opt.compute_metrics(saved) == metrics
        assert not opt.goal(saved)
        assert opt.response.svd is svd
    assert correction.retained_reading is other
    correction.restore(saved.acquisition)
    correction.retain(saved)
    assert len(readings) == count
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial + total * scales)
    np.testing.assert_array_equal(correction.line.get(correction.feedback.names),
                                  saved.acquisition.feedback_values)


def test_waist_beta_change_is_diagnostic(monkeypatch):
    settings = IPSettings(waist_alpha_tolerance=1e-4)
    correction, initial, scales, _ = waist_problem(monkeypatch, settings=settings)
    opt = correction.optimizer
    opt.set_response(correction.measure_response())
    result = correction.correct()
    assert result['target_met']
    assert result['metrics']['bpm_beta_change_rms']['betx'] == pytest.approx(.01/(1+.03**2))


def test_waist_rejection_skips_metrics(monkeypatch):
    correction, _, _, readings = waist_problem(monkeypatch)
    opt = correction.optimizer
    measured = correction.measure()
    monkeypatch.setattr(opt, 'compute_metrics', lambda *_: pytest.fail('Rejected waist point'))
    keep, info = correction.is_accepted(measured, measured, return_info=True)
    assert not keep and info['objective'] == correction.objective(measured)
    assert info['metrics'] is None and len(readings) == 1


def test_waist_rejection_restores_knobs_and_keeps_the_accepted_reading(monkeypatch):
    correction, initial, scales, readings = waist_problem(monkeypatch)
    opt = correction.optimizer
    matrix = correction.measure_response()
    opt.set_response(-matrix)
    calls = []
    readings.clear()
    def noise(data):
        calls.append(data['alfx'][-1])
        data['alfx'][-1] += len(calls)*1e-6
    monkeypatch.setattr(correction.measurement.beta_measurement, '_apply_noise', noise)
    result = correction.correct()
    assert result['stop_reason'] == 'stalled'
    assert result['accepted_steps'] == 0
    assert len(calls) == 6  # Initial reading and five rejected trials.
    assert len(readings) == 6
    np.testing.assert_array_equal(correction.line.get(['orbit', 'tune']), [1., -1.])
    assert correction.twiss is correction.retained_reading.twiss
    assert correction.last_feedback is correction.retained_reading.acquisition.feedback_history[-1]
    assert correction.retained_reading['alfx', 'ip'] == pytest.approx(-.01+1e-6)
    assert result['metrics']['max_ip_alpha'] == pytest.approx(.01-1e-6)
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial)


def test_one_extra_waist_target_reaches_response_cache_and_solve(monkeypatch, tmp_path):
    from fccee_tuning.responses import ip_references
    original = corr_waist.build_waist_targets

    def extra(measurement, reference, initial_reading):
        targets = original(measurement, reference, initial_reading)
        targets.append(measurement.target('px', at=['ip'], value=0., weight=1., tag='ip_px'))
        return targets

    ordinary, *_ = waist_problem(monkeypatch)
    assert ordinary.initial_reading['px', 'ip'] == 0.
    monkeypatch.setattr(corr_waist, 'build_waist_targets', extra)
    monkeypatch.setattr(ip_references, 'ip_directory',
                        lambda *_: (tmp_path, dict(reference_sha256='test')))
    nominal, _, scales, probes = waist_problem(monkeypatch)
    response, response_spec = ip_references.prepare_waist_response(nominal)
    assert len(probes) == 4
    assert response['layout']['rows'][-1] == 'ip_px[ip]'
    np.testing.assert_allclose(response['matrix'][-1]*scales, [2., 0.])
    with pytest.raises(ValueError, match='Response shape'):
        ordinary.optimizer.set_response(response)
    correction, initial, _, readings = waist_problem(monkeypatch)
    opt = correction.optimizer
    cached, loaded_response_spec = ip_references.prepare_waist_response(correction)
    assert not readings and loaded_response_spec == response_spec
    np.testing.assert_array_equal(cached['matrix'], response['matrix'])
    correction.set(initial + scales * [.5, 0.])
    measured = correction.measurement.run()
    assert opt.weighted_residual(measured)[-1] == pytest.approx(1.)
    # Minimize (left - 1)^2 + (2 left)^2. The optimum moves from 1 to .2.
    step = opt.correction_direction(measured)
    np.testing.assert_allclose(step / scales, [-.3, 0.], atol=1e-12)
    assert len(readings) == 1


def test_waist_workers_check_component_order_and_use_full_row_count(monkeypatch):
    from fccee_tuning.responses import ip_references as refs

    settings = IPSettings(response_workers=2)
    c, *_ = waist_problem(monkeypatch, settings=settings)
    expected = c.measure_response()
    monkeypatch.setattr(refs, 'nominal_ip_line', lambda **kwargs: (c.line, c.reference))
    monkeypatch.setattr(refs, 'nominal_feedback', lambda **kwargs: c.feedback)

    def run_workers(worker, directory, settings, rows, probes, *, shape, workers, report):
        assert shape == expected.shape == (24, 2)
        blocks = [worker(slice(j, None, workers), directory, settings, rows, probes)
                  for j in range(workers)]
        # Same declarations, same matrix shape, but different BPM ordering.
        reordered = [(tag, labels[::-1] if tag == 'bpm_x' else labels) for tag, labels in rows]
        with pytest.raises(ValueError, match='Waist worker targets'):
            worker(slice(0, 1), directory, settings, reordered, probes)
        return np.column_stack(blocks)

    monkeypatch.setattr(refs, 'parallel_response', run_workers)
    matrix = refs.prepare_waist_matrix(c, settings, report=None)
    np.testing.assert_allclose(matrix, expected)


def test_waist_failed_probe_restores_knobs_and_feedback(monkeypatch):
    correction, initial, _, _ = waist_problem(monkeypatch)
    opt = correction.optimizer
    feedback = correction.feedback
    resets = []
    feedback.reset = lambda: resets.append(True)
    feedback.correct = lambda: (None, [dict(orbit=dict(after={'x': 1e-6}), tune_error=[0., 0.])])
    with pytest.raises(RuntimeError, match='Inner correction failed'):
        correction.measure_response()
    assert opt.get_knob_values() == dict(zip(correction.knobs, initial))
    assert len(resets) == 2


def test_cache_roundtrip_and_probe_restoration(tmp_path):
    rng=np.random.default_rng(145)
    a=rng.normal(size=(12,4));values=rng.normal(size=4);scales=np.array([.1,.2,.3,.4])
    state=values.copy()
    def setter(v):state[:]=v
    vary = [SimpleNamespace(weight=w, step=.25*w) for w in scales]
    ev = SimpleNamespace(line=SimpleNamespace(get=lambda names: values), knobs=list('abcd'),
                         vary=vary, set=setter, measurement=SimpleNamespace(measure=lambda *, ideal: a@state),
                         optimizer=SimpleNamespace(n_rows=len(a), response_values=lambda m: m))
    jac=measure_chromatic_columns(ev, slice(None), report=lambda _:None)
    np.testing.assert_allclose(jac,a)
    np.testing.assert_array_equal(state,values)
    path = tmp_path/'response.npz'
    response_spec = dict(reference='a', knobs=['a', 'b', 'c', 'd'])
    cache.save_ip_response(path, response_spec, jac)
    response = cache.load_ip_response(path, response_spec)
    with pytest.raises(ValueError, match='mismatch'):
        cache.load_ip_response(path, dict(response_spec, reference='b'))
    np.testing.assert_array_equal(response['matrix'],jac)
    def fail(*, ideal):raise RuntimeError('Twiss failed')
    ev.measurement.measure = fail
    with pytest.raises(RuntimeError):
        measure_chromatic_columns(ev, slice(None))
    np.testing.assert_array_equal(state,values)


def feedback_problem(monkeypatch, settings):
    from fccee_tuning.corrections.corr_orbit import build_orbit_corr_optimizer
    from fccee_tuning.corrections.corr_tune import TuneMeasurement, build_tune_corr_optimizer

    line = xt.Line()
    line.set(dict(h=0., v=0., tx=0., ty=0., skew=0.))
    line.metadata['correction_knobs'] = dict(
        tunes=dict(knobs=['tx', 'ty']),
        orbit={p: dict(monitors=['bpm'], knobs=[k]) for p, k in zip('xy', ['h', 'v'])})

    calls = []
    def twiss(**kw):
        calls.append('orbit' if kw.get('only_orbit') else 'full')
        k = line['skew']
        x, y = line['h'] + 2*k, line['v'] - k
        return xt.Table(dict(name=np.array(['bpm']), x=np.array([x+1e-4]), y=np.array([y-2e-4]),
            qx=.13+line['tx']+.1*k+.2*x, qy=.2+line['ty']+.1*y,
            dy=np.array([3*k+4*y]), particle_on_co=None), col_names=['name', 'x', 'y', 'dy'])

    monkeypatch.setattr(line, 'twiss', twiss)
    baseline = twiss()
    reference = SimpleNamespace(twiss_kwargs={'coupling_edw_teng': True}, twiss=baseline)
    responses = {'orbit_'+p: build_orbit_corr_optimizer(
        line, baseline, plane=p, response=np.eye(1), bpm_weight=2e4, kick_weight=1e-4
        ).response.to_dict(include_svd=True) for p in 'xy'}
    responses['tunes'] = build_tune_corr_optimizer(
        line, baseline, measurement=TuneMeasurement(line), response=np.eye(2)).response.to_dict(include_svd=True)
    monkeypatch.setattr(np.linalg, 'svd', lambda *a, **kw: pytest.fail('Unexpected SVD'))
    feedback = IPOrbitTuneFeedback(line, reference, baseline, responses, settings=settings)
    calls.clear()
    return line, feedback, calls


@pytest.mark.parametrize('settings', [IPFeedbackSettings(), CHROMATIC_FEEDBACK])
def test_feedback_removes_orbit_feeddown_from_probe(monkeypatch, settings):
    from fccee_tuning.corrections.corr_orbit import OrbitCorrection
    from fccee_tuning.corrections.correction import Correction

    line, feedback, calls = feedback_problem(monkeypatch, settings)
    baseline = feedback.incoming_twiss
    orbit, tunes = feedback.orbit_correction, feedback.tune_correction
    assert isinstance(orbit, OrbitCorrection) and type(tunes) is Correction
    assert orbit.knob_regularization_weight == 0.
    assert orbit.objective(orbit.retained_reading) == 0.  # Nonzero incoming orbit.
    line['skew'] = .001
    raw = line.twiss()
    calls.clear()
    corrected, rows = feedback.correct()
    assert calls == ['orbit', 'orbit', 'full'] + (['full'] if settings.joint else ['orbit', 'full'])
    assert rows[0]['orbit']['iterations'] == 1 and len(rows) == 2
    assert rows[1]['orbit'].get('skipped', False) == settings.joint
    assert orbit.retained_reading.acquisition is tunes.retained_reading.acquisition
    assert orbit.retained_reading.orbit_reading.twiss is tunes.twiss is corrected
    np.testing.assert_array_equal(orbit.retained_knobs, line.get(orbit.knobs))
    np.testing.assert_array_equal(tunes.retained_knobs, line.get(tunes.knobs))
    assert raw.dy[0] == pytest.approx(-.001)
    assert corrected.dy[0] == pytest.approx(.003)
    np.testing.assert_allclose([corrected.x, corrected.y], [baseline.x, baseline.y], atol=1e-14)
    np.testing.assert_allclose([corrected.qx, corrected.qy], [baseline.qx, baseline.qy], atol=1e-12)
    assert line['skew'] == .001
    feedback.reset()
    np.testing.assert_array_equal(line.get(feedback.names), np.zeros(4))
    assert orbit.retained_reading.orbit_reading.twiss is tunes.twiss is baseline


def test_rejected_ip_step_restores_both_feedback_readings(monkeypatch):
    from fccee_tuning.corrections.corr_waist import WaistCorrection
    from fccee_tuning.corrections.measurement import Acquisition

    line, feedback, calls = feedback_problem(monkeypatch, CHROMATIC_FEEDBACK)

    class Trial(WaistCorrection):
        def measure(self):
            feedback.reset()
            tw, history = feedback.correct()
            acquisition = Acquisition(tw)
            acquisition.capture_settings(line=line, knobs=self.knobs, feedback=feedback, feedback_history=history)
            return SimpleNamespace(twiss=tw, acquisition=acquisition)

        def is_accepted(self, candidate, measured, *, return_info):
            assert feedback.tune_correction.twiss is candidate.twiss
            assert feedback.orbit_correction.retained_reading.orbit_reading.twiss is candidate.twiss
            return False, {}

    trial = Trial(line, measurement=None, optimizer=SimpleNamespace(vary=[xt.Vary('skew')]))
    trial.orbit_tune_feedback = feedback
    line['skew'] = .001
    trial.retain(trial.measure())
    start = line.get(trial.knob_names)
    orbit = feedback.orbit_correction.retained_reading
    tunes = feedback.tune_correction.retained_reading
    calls.clear()
    accepted, _ = trial.scan_gains([.002], gains=(1.,))
    assert not accepted and calls == ['orbit', 'orbit', 'full', 'full']
    np.testing.assert_array_equal(line.get(trial.knob_names), start)
    assert feedback.orbit_correction.retained_reading is orbit
    assert feedback.tune_correction.retained_reading is tunes
    assert orbit.orbit_reading.twiss is tunes.twiss is trial.retained_reading.twiss


def test_waist_targets_stop_without_calibrating_residual_floor(monkeypatch):
    settings = IPSettings(waist_alpha_tolerance=1e-4)
    correction, initial, scales, _ = waist_problem(monkeypatch, settings=settings)
    opt = correction.optimizer
    opt.set_response(correction.measure_response())
    evaluated = []
    compute = opt.compute_metrics
    def count_metrics(measured):
        evaluated.append(measured)
        return compute(measured)
    monkeypatch.setattr(opt, 'compute_metrics', count_metrics)
    rows = []
    result = correction.correct(report=rows.append)
    assert len(evaluated) == 2  # Initial reading and one accepted step.
    assert result['metrics'] is rows[0]['metrics']
    assert rows[0]['trials'][-1] is correction.last_trial
    assert correction.last_trial['metrics'] is result['metrics']
    assert not correction._goal(evaluated[0])
    assert result['stop_reason'] == 'targets_met'
    assert result['accepted_steps'] == 1
    assert result['objective'] > 0.
    assert rows[-1]['target_met']
    assert correction.result is result
    assert correction.history == rows
    assert result['attempts'] == correction.iterations_attempted == len(rows) == 1
    assert rows[0]['accepted_steps'] == correction.accepted_steps == 1
    assert rows[0]['objective'] == result['objective'] < result['initial_objective']

    # Repeating the call at the goal starts a fresh history at the retained knobs.
    again = correction.correct()
    assert again['stop_reason'] == 'targets_met'
    assert again['attempts'] == again['accepted_steps'] == 0
    assert again['initial_objective'] == again['objective'] == result['objective']
    assert correction.history == [] and len(rows) == 1


def test_waist_targets_require_both_alpha_and_beta():
    settings = IPSettings()
    assert settings.targets_met('waist', dict(max_ip_alpha=.00995,
                                            max_ip_beta_relative_error=.00398))
    assert not settings.targets_met('waist', dict(max_ip_alpha=.011,
                                                max_ip_beta_relative_error=.00398))
    assert not settings.targets_met('waist', dict(max_ip_alpha=.00995,
                                                max_ip_beta_relative_error=.006))


def test_joint_step_preserves_coupling_boundary_instead_of_rejecting_descent():
    from fccee_tuning.corrections.constraints import constrained_step
    # Unconstrained descent would increase the first coordinate above the
    # coupling bound. A useful improvement is still available in coordinate 2.
    matrix=np.eye(3)
    vector=np.array([1.,0.,4.]);target=np.array([3.,0.,0.])
    groups=[dict(indices=np.array([0,1]),center=np.zeros(2),radius=1.,name='coupling')]
    step,result=constrained_step(matrix,vector-target,np.zeros(3),vector,groups,
        ridge=.03, fit=None, bounds=[(-20.,20.)]*3, row_weights=np.ones(3), nonlinear={})
    assert result['success']
    assert np.linalg.norm((vector+step)[:2]) <= 1.+1e-6
    assert abs((vector+step)[2]) < .01
    assert step[0] <= 1e-6


def test_joint_step_repairs_initial_violation_without_relaxing_limit():
    from fccee_tuning.corrections.constraints import constrained_step
    vector=np.array([1.5,0.,4.]);target=np.array([3.,0.,0.])
    groups=[dict(indices=np.array([0,1]),center=np.zeros(2),radius=1.,name='coupling')]
    step,result=constrained_step(np.eye(3),vector-target,np.zeros(3),vector,groups,
        ridge=.03, fit=None, bounds=[(-20.,20.)]*3, row_weights=np.ones(3), nonlinear={})
    assert result['success']
    assert np.linalg.norm((vector+step)[:2]) <= 1.+1e-6


def test_joint_impossible_constraints_report_failure():
    from fccee_tuning.corrections.constraints import constrained_step
    groups=[dict(indices=np.array([0]),center=np.zeros(1),radius=1.,name='coupling')]
    _,result=constrained_step(np.zeros((1,2)),np.array([2.]),np.zeros(2),np.array([2.]),groups,
        ridge=.03, fit=None, bounds=[(-20.,20.)]*2, row_weights=np.ones(1), nonlinear={})
    assert not result['success']


def test_ip_reference_is_shared_by_independent_lines(tmp_path):
    from fccee_tuning.machine.optics import ip_twiss
    from fccee_tuning.responses.ip_references import IPReference

    names = np.array(['bpm1', 'ipj', 'ipd', 'ipa', 'bpm2', 'ipg'])
    reference = IPReference(SimpleNamespace(name=names, delta=[.0017]), tmp_path)
    np.testing.assert_array_equal(reference.ip_indices, [3, 2, 5, 1])
    np.testing.assert_array_equal(reference.bpm_indices, [0, 4])
    for qx in (170.12, 170.13):
        def twiss(**kwargs):
            assert kwargs['method'] == '5d' and kwargs['delta0'] == .0017
            return SimpleNamespace(name=names, qx=qx)
        assert ip_twiss(SimpleNamespace(twiss=twiss), reference).qx == qx

    reordered = SimpleNamespace(twiss=lambda **kw: SimpleNamespace(name=names[::-1]))
    with pytest.raises(ValueError, match='ordering'):
        ip_twiss(reordered, reference)


def test_off_momentum_offsets_follow_local_synchronous_momentum():
    from fccee_tuning.corrections.measurement import MultiMomentumMeasurement
    calls=[]
    def twiss(**kwargs):
        calls.append(kwargs)
        return kwargs['delta0']
    evaluation = object.__new__(MultiMomentumMeasurement)
    evaluation.line = SimpleNamespace(twiss=twiss)
    evaluation.reference = SimpleNamespace(twiss_kwargs=dict(steps_R_matrix={'dx':1e-6}, delta0=.0017, radiation_method='kick_as_co'))
    evaluation.momentum_offsets = IPSettings().momentum_offsets
    sync=SimpleNamespace(delta=np.array([.0019]),particle_on_co=object())
    result=evaluation.off_momentum_twiss(starting_twiss=sync)
    np.testing.assert_allclose(list(result.values()),np.array(evaluation.momentum_offsets)+.0017)
    assert all(call['method']=='5d' and call['co_guess'] is sync.particle_on_co for call in calls)
    assert all(call['radiation_method']=='kick_as_co' for call in calls)


def test_ip_acceptance_does_not_relax_global_coupling():
    metrics=dict(max_ip_alpha=.005,max_ip_beta_relative_error=.002,c_minus=3.4e-4,
                 max_ip_f1001=1e-5,max_ip_f1010=1e-5,max_ip_dy_m=1e-8)
    assert not IPSettings().targets_met('chromatic_dy_and_coupling', metrics)
    metrics['c_minus']=2.9e-4
    assert IPSettings().targets_met('chromatic_dy_and_coupling', metrics)
    metrics['c_minus']=float('nan')
    assert not IPSettings().targets_met('chromatic_dy_and_coupling', metrics)


def test_missing_cache_does_not_build_during_correction(tmp_path, monkeypatch):
    from fccee_tuning.responses import ip_references
    monkeypatch.setattr(ip_references, 'ip_directory', lambda *_: (tmp_path, {}))
    monkeypatch.setattr(ip_references, 'nominal_ip_line', lambda **kwargs: pytest.fail('Unexpected nominal machine'))
    with pytest.raises(FileNotFoundError, match='100c_prepare_ip_responses'):
        ip_references.load_ip_references(tmp_path, IPSettings())


def test_ip_response_preparation_requires_off_momentum_rows(tmp_path):
    from fccee_tuning.responses.ip_references import prepare_ip_responses
    with pytest.raises(ValueError, match='off-momentum'):
        prepare_ip_responses(tmp_path, settings=IPSettings(momentum_offsets=()))
