"""Response reuse and inner feedback must retain the requested physical state."""
from types import SimpleNamespace
import numpy as np
import pytest
import xtrack as xt

from corr_ip import IPFeedbackSettings, IPOrbitTuneFeedback, IPSettings
import corr_waist
from corr_waist import build_waist_corr_optimizer
from correction_optimizer import CorrectionOptimizer
from ip_correction_steps import fit_waist
import ip_response_cache as cache


def waist_problem(monkeypatch, *, settings=None):
    line = xt.Line()
    knobs = ['left', 'right']
    initial = np.array([0.003, -0.002])
    scales = np.array([1e-5, 3e-6])
    line.set(knobs, initial)
    line.set(['orbit', 'tune'], [0., 0.])
    line.metadata['commissioning'] = dict(fixed_taper_sha256='fixed')
    monkeypatch.setattr(corr_waist, 'build_waist_vary', lambda *_: [
        xt.Vary(k, step=.25*s, weight=s) for k, s in zip(knobs, scales)])
    names = ['a', 'b', 'c', 'ip']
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
    model = SimpleNamespace(line=line, ref=base, obs=np.arange(3), ii=np.array([3]), names=names,
        kw=dict(delta0=0., radiation_method='kick_as_co'), reference_dir=None,
        metrics=lambda tw: dict(max_ip_alpha=abs(tw.alfx[-1]), max_ip_beta_relative_error=0.))
    feedback = SimpleNamespace(base=base, names=['orbit', 'tune'],
                               reset=lambda: line.set(['orbit', 'tune'], [0., 0.]), correct=evaluate)
    settings = settings or IPSettings(waist_alpha_tolerance=1e-4, response_workers=1)
    opt = build_waist_corr_optimizer(model, feedback, base, settings=settings)
    return opt, initial, scales, readings


def test_gain_scan_retries_from_the_same_point_and_keeps_first_improvement(monkeypatch):
    opt, initial, scales, readings = waist_problem(monkeypatch)
    correction = opt.correction
    total = np.array([.25, 0.])
    correction.set(initial + scales * total)
    correction.retain(correction.measure())
    start = correction.measured.acquisition.knob_values.copy()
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
    accepted, trials = correction.scan_gains(
        dk,
        trial_guard=lambda tw: ['guard'] if len(readings) == 3 else [])
    assert accepted is True
    assert [t['gain'] for t in trials] == [1., .5, .25]
    assert 'failed feedback' in trials[0]['error']
    assert trials[1]['guard_failures'] == ['guard']
    assert trials[2]['objective'] == correction.objective(correction.measured)
    np.testing.assert_allclose(np.array(readings)[:, 0], [.25, 1.25, .75, .5])
    np.testing.assert_array_equal(correction.line.get(correction.knobs), start + .25 * dk)
    np.testing.assert_array_equal(correction.measured.acquisition.knob_values, start + .25 * dk)
    np.testing.assert_array_equal(correction.line.get(['orbit', 'tune']), [4., -4.])


def test_gain_scan_override_and_rollback_after_rejection(monkeypatch):
    opt, initial, scales, readings = waist_problem(monkeypatch)
    correction = opt.correction
    measured = correction.measure()
    correction.retain(measured)

    accepted, trials = correction.scan_gains(-scales, gains=(.5,))

    assert not accepted
    assert [row['gain'] for row in trials] == [.5]
    np.testing.assert_allclose(readings, [[0., 0.], [-.5, -.5]])
    assert correction.measured is measured
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial)
    np.testing.assert_array_equal(correction.line.get(['orbit', 'tune']), [1., -1.])


def test_gain_scan_rejects_invalid_directions_before_setting_knobs(monkeypatch):
    opt, initial, _, readings = waist_problem(monkeypatch)
    for dk in ([.001], [.001, np.nan], [.001, np.inf]):
        with pytest.raises(ValueError, match='physical increment'):
            opt.correction.scan_gains(dk)
    assert not readings
    np.testing.assert_array_equal(opt.correction.line.get(opt.correction.knobs), initial)


def test_waist_limits_the_physical_direction_before_trying_gains(monkeypatch):
    settings = IPSettings(max_iterations=1, waist_alpha_tolerance=1e-4)
    opt, initial, scales, readings = waist_problem(monkeypatch, settings=settings)
    dk = scales * np.array([40., -12.])
    monkeypatch.setattr(opt, 'correction_direction', lambda measured, **kwargs: dk)
    np.testing.assert_allclose(opt.correction.correction_direction(opt.correction.measured), dk / 2)
    result = fit_waist(opt.correction, initial, scales, settings=opt.settings, measured=False,
                       fallback=None, report=lambda row: None)
    gains = np.array([1., .5, .25, .125, .0625])
    np.testing.assert_allclose(readings[1:], gains[:, None] * [20., -6.])
    # Only the smallest gain lowers the objective, from 1 to about 0.627.
    assert result['accepted_steps'] == 1
    np.testing.assert_allclose(result['u'], [1.25, -.375])
    np.testing.assert_array_equal(opt.correction.line.get(opt.correction.knobs), initial + dk / 32.)


def test_ip_installation_failure_restores_trims_and_propagates(monkeypatch):
    opt, initial, scales, readings = waist_problem(monkeypatch)
    correction = opt.correction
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
    assert correction.measured is measured
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial)
    np.testing.assert_array_equal(correction.line.get(['orbit', 'tune']), [1., -1.])


def test_gain_scan_restores_trims_on_interruption(monkeypatch):
    opt, initial, scales, readings = waist_problem(monkeypatch)
    correction = opt.correction
    measured = correction.measure()
    correction.retain(measured)

    def interrupt(row, trial, candidate):
        assert candidate is not None
        np.testing.assert_array_equal(trial, initial + scales)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        correction.scan_gains(scales, diagnostics=interrupt)
    assert correction.measured is measured
    assert len(readings) == 2
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial)
    np.testing.assert_array_equal(correction.line.get(['orbit', 'tune']), [1., -1.])


def test_waist_phase_advances_include_wrap_and_ignore_common_phase(monkeypatch):
    opt, _, _, _ = waist_problem(monkeypatch)
    tw = opt.measurement.model.ref
    tw.mux[:] = [3., 5., 9., 0.]
    tw.muy[:] = [6., 5., 9., 0.]
    for shift in (0., 7.):
        tw.mux[:] += shift
        tw.muy[:] -= shift
        measured = opt.measurement.read(tw)
        rows = dict(zip(opt.measurement.names, measured, strict=True))
        for key, expected in [('dmux', [2., 4., -3.]), ('dmuy', [-1., 4., 1.])]:
            np.testing.assert_allclose([rows[f'bpm_{key}@{bpm}'] for bpm in 'abc'], expected)
        assert rows['qx'] == 3. and rows['ip_alfx@ip'] == -.01


def test_waist_uses_the_same_retained_reading_for_fit_and_goal(monkeypatch):
    opt, _, _, readings = waist_problem(monkeypatch)
    measurement = opt.measurement
    beta = measurement.optics.beta_measurement
    calls = []

    def offset(data):
        calls.append(True)
        data['alfx'][-1] += .01
        data['uncertainty']['alfx'] = .003
        data['uncertainty']['betx'] = np.full(4, .02)

    monkeypatch.setattr(beta, '_apply_noise', offset)
    opt.set_response(corr_waist.measure_waist_response(opt))
    assert not calls
    readings.clear()
    measured = opt.correction.measure()
    assert measured.twiss.alfx[-1] == -.01
    assert measured['value', 'ip_alfx@ip'] == 0.
    assert measured.uncertainty['value'][measurement.names.index('ip_alfx@ip')] == .003
    assert measured.uncertainty['value'][measurement.names.index('ip_log_betx@ip')] == .02
    np.testing.assert_allclose(opt.correction_direction(measured), 0.)
    measured.twiss.alfx[-1] = 99.
    opt.correction.last_twiss = None
    assert opt.compute_metrics(measured)['max_ip_alpha'] == 0.
    assert opt.goal(measured)
    assert len(calls) == len(readings) == 1
    assert measured.acquisition.get(beta).alfx[-1] == 0.


def test_waist_optimizer_matches_total_trim_solve_after_partial_step(monkeypatch):
    opt, initial, scales, readings = waist_problem(monkeypatch)
    ev = opt.measurement
    assert isinstance(opt, CorrectionOptimizer)
    assert not readings
    start = opt.get_knob_values()
    matrix = corr_waist.measure_waist_response(opt)
    assert opt.get_knob_values() == start
    assert len(readings) == 4
    readings.clear()
    opt.set_response(matrix)
    assert 'bpm_dmux@c' in opt.response.rows
    assert 'bpm_log_betx@a' not in opt.response.rows
    svd = opt.response.svd
    weighted = matrix * np.array([t.weight for t in opt.targets])[:, None] * scales
    np.testing.assert_allclose(svd.matrix, weighted)
    for total in (np.zeros(2), np.array([0.5, -1.25])):
        ev.set(initial + total * scales)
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
    def forbid_old_solve(*args, **kwargs):
        pytest.fail('Waist correction bypassed the optimizer')
    monkeypatch.setattr(cache, 'solve', forbid_old_solve)
    readings.clear()
    result = fit_waist(opt.correction, initial, scales,
        settings=opt.settings, measured=False, fallback=None,
        report=lambda _: None,
        trial_guard=lambda tw: ['retry'] if len(readings) == 2 else [])
    assert result['accepted_steps'] == 2
    assert result['objective'] == opt.correction.objective(opt.correction.measured)
    np.testing.assert_allclose(readings[2], .5 * readings[1], atol=1e-12)
    np.testing.assert_allclose(result['u'], readings[1], atol=1e-12)
    np.testing.assert_allclose(ev.model.line.get(ev.knobs), initial + result['u'] * scales)


def test_waist_probes_reset_feedback_and_rollback_never_runs_it(monkeypatch):
    opt, initial, scales, readings = waist_problem(monkeypatch)
    correction = opt.correction
    entrance = correction.entrance
    assert correction.measured is entrance
    assert correction.last_feedback is None
    np.testing.assert_array_equal(entrance.acquisition.knob_values, initial)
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
    assert correction.measured is entrance
    correction.retain(first)
    assert correction.last_twiss is first.twiss
    np.testing.assert_array_equal(correction.line.get(correction.feedback.names), [2., -2.])
    correction.restore(entrance.acquisition)
    assert correction.measured is first
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial)
    np.testing.assert_array_equal(correction.line.get(correction.feedback.names), [0., 0.])
    assert resets == [0, 1] and len(readings) == 2


@pytest.mark.parametrize('orbit, tune', [(1.01e-9, 0.), (0., -1.01e-7)])
def test_waist_feedback_failure_leaves_retained_state_unchanged(monkeypatch, orbit, tune):
    opt, *_ = waist_problem(monkeypatch)
    correction = opt.correction
    rows = [dict(orbit=dict(after=dict(x=orbit, y=0.)), tune_error=[0., tune])]
    monkeypatch.setattr(correction.feedback, 'correct', lambda: (None, rows))
    with pytest.raises(RuntimeError, match='Inner correction failed'):
        correction.measure()
    assert correction.measured is correction.entrance
    assert correction.last_twiss is correction.entrance.twiss


def test_waist_replays_a_partial_step_without_access_to_the_machine(monkeypatch):
    opt, initial, scales, readings = waist_problem(monkeypatch)
    opt.set_response(corr_waist.measure_waist_response(opt))
    correction = opt.correction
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
    assert correction.measured is saved
    assert correction.last_twiss is saved.twiss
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
        assert correction.is_accepted(other, saved) is True
        assert correction.is_accepted(saved, other) is False
        assert correction.is_accepted(saved, saved) is False
        keep, info = correction.is_accepted(other, saved, trial_guard=lambda tw: ['guard'], return_info=True)
        assert not keep and info['guard_failures'] == ['guard']
        assert info['objective'] == pytest.approx(.03**2)
        np.testing.assert_allclose(info['residual'], 0., atol=1e-10)
        assert opt.compute_metrics(saved) == metrics
        assert not opt.goal(saved)
        assert opt.response.svd is svd
    assert correction.measured is other
    correction.restore(saved.acquisition)
    correction.retain(saved)
    assert len(readings) == count
    np.testing.assert_array_equal(correction.line.get(correction.knobs), initial + total * scales)
    np.testing.assert_array_equal(correction.line.get(correction.feedback.names),
                                  saved.acquisition.feedback_values)


def test_waist_beta_only_diagnostic_even_after_measured_fallback(monkeypatch):
    settings = IPSettings(allow_measured_fallback=True, waist_alpha_tolerance=1e-4)
    opt, initial, scales, _ = waist_problem(monkeypatch, settings=settings)
    jac = corr_waist.measure_waist_response(opt)
    opt.set_response(-jac)
    result = fit_waist(opt.correction, initial, scales,
        settings=settings, measured=False, fallback=lambda *_: {'matrix': jac},
        report=lambda _: None)
    assert result['measured'] and result['target_met']
    assert result['u'][0] == pytest.approx(1/(1+.03**2))
    assert result['metrics']['bpm_beta_change_rms']['betx'] == pytest.approx(.01*result['u'][0])


def test_waist_rejection_restores_knobs_and_keeps_the_accepted_reading(monkeypatch):
    opt, initial, scales, readings = waist_problem(monkeypatch)
    matrix = corr_waist.measure_waist_response(opt)
    opt.set_response(matrix)
    calls = []
    readings.clear()
    def noise(data):
        calls.append(data['alfx'][-1])
        data['alfx'][-1] += len(calls)*1e-6
    monkeypatch.setattr(opt.measurement.optics.beta_measurement, '_apply_noise', noise)
    result = fit_waist(opt.correction, initial, scales,
        settings=opt.settings, measured=False, fallback=None,
        report=lambda _: None, trial_guard=lambda tw: ['reject'])
    assert result['stop_reason'] == 'stalled'
    assert result['accepted_steps'] == 0
    assert len(calls) == 6  # Initial reading and five rejected trials.
    assert len(readings) == 6
    np.testing.assert_array_equal(opt.correction.line.get(['orbit', 'tune']), [1., -1.])
    assert opt.correction.last_twiss is opt.correction.measured.twiss
    assert opt.correction.last_feedback is opt.correction.measured.acquisition.iterations[-1]
    assert opt.correction.measured['value', 'ip_alfx@ip'] == pytest.approx(-.01+1e-6)
    assert result['metrics']['max_ip_alpha'] == pytest.approx(.01-1e-6)
    np.testing.assert_array_equal(opt.correction.model.line.get(opt.correction.knobs), initial)


def test_one_extra_waist_target_reaches_response_cache_and_solve(monkeypatch, tmp_path):
    import ip_references
    original = corr_waist.build_waist_targets
    def extra(m, initial, reference):
        return [*original(m, initial, reference),
                *m.targets('px', at=m.model.ii, value=0., weight=1.)]

    ordinary, *_ = waist_problem(monkeypatch)
    monkeypatch.setattr(corr_waist, 'build_waist_targets', extra)
    monkeypatch.setattr(ip_references, 'ip_directory',
                        lambda *_: (tmp_path, dict(reference_sha256='test')))
    nominal, _, scales, probes = waist_problem(monkeypatch)
    def prepare(opt, build):
        return ip_references.prepare_waist_response(opt, settings=opt.settings,
            allow_build=build, event=lambda *a, **kw: None)

    response, spec = prepare(nominal, True)
    assert len(probes) == 4
    assert response['layout']['rows'][-1] == 'ip_px@ip'
    np.testing.assert_allclose(response['matrix'][-1]*scales, [2., 0.])
    with pytest.raises(ValueError, match='Response shape'):
        ordinary.set_response(response)
    opt, initial, _, readings = waist_problem(monkeypatch)
    cached, loaded_spec = prepare(opt, False)
    assert not readings and loaded_spec == spec
    np.testing.assert_array_equal(cached['matrix'], response['matrix'])
    opt.measurement.set(initial + scales * [.5, 0.])
    measured = opt.measurement.run()
    assert opt.weighted_residual(measured)[-1] == pytest.approx(1.)
    # Minimize (left - 1)^2 + (2 left)^2. The optimum moves from 1 to .2.
    step = opt.correction_direction(measured)
    np.testing.assert_allclose(step / scales, [-.3, 0.], atol=1e-12)
    assert len(readings) == 1


def test_waist_failed_probe_restores_knobs_and_feedback(monkeypatch):
    opt, initial, _, _ = waist_problem(monkeypatch)
    feedback = opt.measurement.feedback
    resets = []
    feedback.reset = lambda: resets.append(True)
    feedback.correct = lambda: (None, [dict(orbit=dict(after={'x': 1e-6}), tune_error=[0., 0.])])
    with pytest.raises(RuntimeError, match='Inner correction failed'):
        corr_waist.measure_waist_response(opt)
    assert opt.get_knob_values() == dict(zip(opt.measurement.knobs, initial))
    assert len(resets) == 2


def test_cache_restoration_and_svd_solve(tmp_path):
    rng=np.random.default_rng(145)
    a=rng.normal(size=(12,4));values=rng.normal(size=4);scales=np.array([.1,.2,.3,.4])
    state=values.copy()
    def setter(v):state[:]=v
    def evaluate():return a@state
    jac=cache.measure(setter,evaluate,values,scales,report=lambda _:None)
    np.testing.assert_allclose(jac,a*scales)
    np.testing.assert_array_equal(state,values)
    assert cache.check(jac,setter,evaluate,values,scales)['passed']
    assert not cache.check(-jac,setter,evaluate,values,scales)['passed']
    path=tmp_path/'response.npz';spec=dict(reference='a',knobs=['a','b','c','d'])
    cache.save(path,spec,jac);response=cache.load(path,spec)
    with pytest.raises(ValueError,match='mismatch'):cache.load(path,dict(spec,reference='b'))
    residual,u=rng.normal(size=12),rng.normal(size=4)
    expected=np.linalg.lstsq(np.vstack([jac,.03*np.eye(4)]),np.r_[-residual,-.03*u],rcond=None)[0]
    np.testing.assert_allclose(cache.solve(response,residual,u),expected,atol=1e-12)
    def fail():raise RuntimeError('Twiss failed')
    for function in [lambda:cache.measure(setter,fail,values,scales),lambda:cache.check(jac,setter,fail,values,scales)]:
        with pytest.raises(RuntimeError):function()
        np.testing.assert_array_equal(state,values)


def test_cached_ridge_keeps_weak_modes_and_removes_null_trim(monkeypatch):
    # The second mode is below the default Xdeps cutoff but still contributes
    # to the regularized solution. The third trim has no effect on the optics.
    s = np.array([1., 1e-15, 0.])
    response = dict(matrix=np.diag(s), U=np.eye(3), s=s, Vh=np.eye(3))
    total = np.array([0.5, 0., 2.])
    residual = np.array([1., -1., 0.])
    monkeypatch.setattr(np.linalg, 'svd', lambda *a, **kw: pytest.fail('Unexpected SVD'))
    for ridge in (0.03, 0.2):
        step = cache.solve(response, residual, total, ridge=ridge)
        expected_total = np.array([-0.5 / (1 + ridge**2), s[1] / (s[1]**2 + ridge**2), 0.])
        np.testing.assert_allclose(total + step, expected_total, atol=0.)


def test_feedback_removes_orbit_feeddown_from_probe(monkeypatch):
    from corr_orbit import build_orbit_corr_optimizer
    from corr_tune import build_tune_corr_optimizer

    line = xt.Line()
    line.set(dict(h=0., v=0., tx=0., ty=0., skew=0.))
    line.metadata['correction_knobs'] = dict(
        tunes=dict(knobs=['tx', 'ty']),
        orbit={p: dict(monitors=['bpm'], knobs=[k]) for p, k in zip('xy', ['h', 'v'])})

    def twiss(**kw):
        k = line['skew']
        x, y = line['h'] + 2*k, line['v'] - k
        return xt.Table(dict(name=np.array(['bpm']), x=np.array([x+1e-4]), y=np.array([y-2e-4]),
            qx=.13+line['tx']+.1*k+.2*x, qy=.2+line['ty']+.1*y,
            dy=np.array([3*k+4*y]), particle_on_co=None), col_names=['name', 'x', 'y', 'dy'])

    monkeypatch.setattr(line, 'twiss', twiss)
    baseline = twiss()
    model = SimpleNamespace(line=line, kw={'coupling_edw_teng': True}, twiss=twiss)
    responses = {'orbit_'+p: build_orbit_corr_optimizer(
        line, baseline, plane=p, response=np.eye(1), bpm_weight=2e4, kick_weight=1e-4
        ).response.to_dict(include_svd=True) for p in 'xy'}
    responses['tunes'] = build_tune_corr_optimizer(
        line, baseline, response=np.eye(2)).response.to_dict(include_svd=True)
    monkeypatch.setattr(np.linalg, 'svd', lambda *a, **kw: pytest.fail('Unexpected SVD'))
    feedback = IPOrbitTuneFeedback(model, baseline, responses)
    line['skew'] = .001
    raw = line.twiss()
    corrected, rows = feedback.correct()
    assert raw.dy[0] == pytest.approx(-.001)
    assert corrected.dy[0] == pytest.approx(.003)
    np.testing.assert_allclose([corrected.x, corrected.y], [baseline.x, baseline.y], atol=1e-14)
    np.testing.assert_allclose([corrected.qx, corrected.qy], [baseline.qx, baseline.qy], atol=1e-12)
    assert line['skew'] == .001
    feedback.reset()
    np.testing.assert_array_equal(line.get(feedback.names),np.zeros(4))

    # Here the weighted unit response has singular value 2. A penalty of
    # the same size halves the full step without rebuilding either SVD.
    settings = IPFeedbackSettings(max_orbit_steps=1, orbit_regularization_weight=2.)
    feedback = IPOrbitTuneFeedback(model, baseline, responses, settings=settings)
    report = feedback.orbit()
    assert report['iterations'] == 1
    np.testing.assert_allclose(line.get(['h', 'v']), [-.001, .0005], atol=1e-15)
    feedback.reset()


def test_waist_targets_stop_without_calibrating_residual_floor(monkeypatch):
    settings = IPSettings(waist_alpha_tolerance=1e-4, allow_measured_fallback=True)
    opt, initial, scales, _ = waist_problem(monkeypatch, settings=settings)
    opt.set_response(corr_waist.measure_waist_response(opt))
    rows = []
    result = fit_waist(opt.correction, initial, scales, settings=settings, measured=False,
                       fallback=lambda *_: pytest.fail('Unnecessary calibration'), report=rows.append)
    assert result['stop_reason'] == 'targets_met'
    assert result['accepted_steps'] == 1
    assert result['objective'] > 0.
    assert not result['measured']
    assert rows[-1]['target_met']


@pytest.mark.parametrize('allow, succeeds', [(False, False), (True, True), (True, False)])
def test_waist_fallback_has_its_own_budget_and_restores_retained_state(monkeypatch, allow, succeeds):
    settings = IPSettings(max_iterations=1, waist_alpha_tolerance=1e-4, allow_measured_fallback=allow)
    opt, initial, scales, _ = waist_problem(monkeypatch, settings=settings)
    matrix = corr_waist.measure_waist_response(opt)
    opt.set_response(-matrix)
    calls, rows = [], []

    def fallback(values, reason):
        calls.append(values.copy())
        return dict(matrix=matrix if succeeds else -matrix)

    result = fit_waist(opt.correction, initial, scales, settings=settings, measured=False,
                       fallback=fallback, report=rows.append)
    assert len(calls) == int(allow)
    if allow:
        np.testing.assert_array_equal(calls[0], initial)
    assert result['measured'] == allow
    assert result['attempts'] == 1 + int(allow)
    assert [row['accepted'] for row in rows] == ([False, succeeds] if allow else [False])
    assert result['target_met'] == succeeds
    if not succeeds:
        assert result['stop_reason'] == 'stalled'
        np.testing.assert_array_equal(opt.correction.line.get(opt.correction.knobs), initial)


def test_waist_targets_require_both_alpha_and_beta():
    settings = IPSettings()
    assert settings.targets_met('waist', dict(max_ip_alpha=.00995,
                                            max_ip_beta_relative_error=.00398))
    assert not settings.targets_met('waist', dict(max_ip_alpha=.011,
                                                max_ip_beta_relative_error=.00398))
    assert not settings.targets_met('waist', dict(max_ip_alpha=.00995,
                                                max_ip_beta_relative_error=.006))


def test_joint_step_preserves_coupling_boundary_instead_of_rejecting_descent():
    from constraints import constrained_step
    # Unconstrained descent would increase the first coordinate above the
    # coupling bound. A useful improvement is still available in coordinate 2.
    matrix=np.eye(3)
    vector=np.array([1.,0.,4.]);target=np.array([3.,0.,0.])
    groups=[dict(indices=np.array([0,1]),center=np.zeros(2),radius=1.,name='coupling')]
    step,result=constrained_step(matrix,vector-target,np.zeros(3),vector,groups)
    assert result['success']
    assert np.linalg.norm((vector+step)[:2]) <= 1.+1e-6
    assert abs((vector+step)[2]) < .01
    assert step[0] <= 1e-6


def test_joint_step_repairs_initial_violation_without_relaxing_limit():
    from constraints import constrained_step
    vector=np.array([1.5,0.,4.]);target=np.array([3.,0.,0.])
    groups=[dict(indices=np.array([0,1]),center=np.zeros(2),radius=1.,name='coupling')]
    step,result=constrained_step(np.eye(3),vector-target,np.zeros(3),vector,groups)
    assert result['success']
    assert np.linalg.norm((vector+step)[:2]) <= 1.+1e-6


def test_joint_impossible_constraints_report_failure():
    from constraints import constrained_step
    groups=[dict(indices=np.array([0]),center=np.zeros(1),radius=1.,name='coupling')]
    _,result=constrained_step(np.zeros((1,2)),np.array([2.]),np.zeros(2),np.array([2.]),groups)
    assert not result['success']


def test_off_momentum_offsets_follow_local_synchronous_momentum():
    from ip_joint_correction import JointEvaluation
    calls=[]
    def twiss(**kwargs):
        calls.append(kwargs)
        return kwargs['delta0']
    evaluation=JointEvaluation.__new__(JointEvaluation)
    evaluation.model=SimpleNamespace(line=SimpleNamespace(twiss=twiss),
        kw=dict(steps_R_matrix={'dx':1e-6}, delta0=.0017, radiation_method='kick_as_co'))
    evaluation.settings=IPSettings()
    sync=SimpleNamespace(delta=np.array([.0019]),particle_on_co=object())
    result=evaluation.off_twiss(sync)
    np.testing.assert_allclose(list(result.values()),np.array(evaluation.settings.momentum_offsets)+.0017)
    assert all(call['method']=='5d' and call['co_guess'] is sync.particle_on_co for call in calls)
    assert all(call['radiation_method']=='kick_as_co' for call in calls)


def test_ip_acceptance_does_not_relax_global_coupling():
    metrics=dict(max_ip_alpha=.005,max_ip_beta_relative_error=.002,c_minus=3.4e-4,
                 max_ip_f1001=1e-5,max_ip_f1010=1e-5,max_ip_dy_m=1e-8)
    assert any('c_minus' in failure for failure in IPSettings().acceptance_failures(metrics))
    metrics['c_minus']=2.9e-4
    assert IPSettings().acceptance_failures(metrics)==[]
    metrics['c_minus']=float('nan')
    assert IPSettings().acceptance_failures(metrics)


def test_missing_cache_does_not_build_during_correction(tmp_path,monkeypatch):
    import corr_ip
    import ip_references
    opt, *_ = waist_problem(monkeypatch)
    model = opt.measurement.model
    model.twiss = lambda: model.ref
    monkeypatch.setattr(corr_ip,'nominal_model',lambda *args:model)
    monkeypatch.setattr(corr_ip,'orbit_response_data',lambda *args:{})
    monkeypatch.setattr(corr_ip,'IPOrbitTuneFeedback',lambda *args:opt.measurement.feedback)
    monkeypatch.setattr(ip_references,'ip_directory',lambda *_:(tmp_path, dict(reference_sha256='test')))
    def forbidden(*args,**kwargs):pytest.fail('Missing caches must not cause on-the-fly preparation')
    monkeypatch.setattr(ip_references,'prepare_waist_matrix',forbidden)
    with pytest.raises(FileNotFoundError,match='100c_prepare_ip_responses'):
        corr_ip.prepare_ip_responses(tmp_path,allow_build=False)


def test_ip_response_preparation_requires_off_momentum_rows(tmp_path):
    from corr_ip import prepare_ip_responses
    with pytest.raises(ValueError, match='off-momentum'):
        prepare_ip_responses(tmp_path, settings=IPSettings(momentum_offsets=()))
