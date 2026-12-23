"""Response reuse and inner feedback must retain the requested physical state."""
from types import SimpleNamespace
import numpy as np
import pytest
import xtrack as xt

from corr_ip import Feedback, IPSettings
from corr_waist import build_waist_corr_optimizer
from correction_optimizer import CorrectionOptimizer
from ip_correction_steps import correct_stage, waist_fit_rows, waist_response
import ip_response_cache as cache


def waist_blocks():
    return [dict(name=name, length=length, scale=scale) for name, length, scale in [
        ('tunes', 2, .01), ('bpm_log_betx', 3, .1), ('bpm_log_bety', 3, .1),
        ('bpm_mux', 3, .02), ('bpm_muy', 3, .04), ('ip_log_betx', 1, .005),
        ('ip_alfx', 1, .01), ('bpm_dx', 3, .001)]]


def test_waist_phase_projection_includes_wrap_and_preserves_other_rows():
    blocks = waist_blocks()
    data = np.r_[2., 4., np.full(6, 99.), 3., 5., 9., 6., 5., 9., 7., 8., 1., 2., 3.]
    expected = np.r_[2., 4., 2., 4., -5., -1., 4., -2., 7., 8., 1., 2., 3.]
    np.testing.assert_allclose(waist_fit_rows(data, blocks), expected)
    # A common phase shift per plane has no effect on any advance.
    shifted = data.copy()
    shifted[8:11] += 7.
    shifted[11:14] -= 3.
    raw = np.column_stack([data, shifted, -data])
    original = raw.copy()
    response = waist_response({'matrix': raw}, blocks)
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_allclose(response['matrix'], np.column_stack([expected, expected, -expected]))
    np.testing.assert_allclose((response['U'] * response['s']) @ response['Vh'],
                               response['matrix'], atol=1e-12)


def test_waist_optimizer_matches_total_trim_solve_after_partial_step(monkeypatch):
    line = xt.Line()
    knobs = ['left', 'right']
    initial = np.array([0.003, -0.002])
    scales = np.array([1e-5, 3e-6])
    line.set(knobs, initial)
    blocks = waist_blocks()
    spec = dict(blocks=blocks, knobs=knobs, ips=['ip'], bpm_names=['a', 'b', 'c'])
    base = dict(betx=np.ones(3), bety=np.ones(3))
    rng = np.random.default_rng(42)
    target = rng.normal(size=19)
    error = rng.normal(size=19)
    response = dict(matrix=rng.normal(size=(19, 2)))
    model = SimpleNamespace(line=line, ref=base, obs=np.arange(3),
                            metrics=lambda tw: dict(alpha=tw['alpha']))
    ev = SimpleNamespace(stage='waist', spec=spec, model=model,
                         feedback=SimpleNamespace(base=base), last_feedback={})
    ev.set = lambda values: line.set(knobs, values)
    readings = []
    def evaluate():
        total = (np.asarray(line.get(knobs)) - initial) / scales
        readings.append(total)
        raw = target + error + response['matrix'] @ total
        ev.last_twiss = dict(base, alpha=raw[15])
        return raw
    ev.evaluate = evaluate
    opt = build_waist_corr_optimizer(ev, response, scales, target,
        settings=IPSettings(), target_met=lambda metrics: False)
    assert isinstance(opt, CorrectionOptimizer)
    assert not readings
    assert 'bpm_dmux@c' in opt.response.rows
    assert 'bpm_log_betx@a' not in opt.response.rows
    old = waist_response(response, blocks)
    svd = opt.response.svd
    np.testing.assert_allclose(svd.matrix, old['matrix'])
    start = opt.get_knob_values()
    for total in (np.zeros(2), np.array([0.5, -1.25])):
        ev.set(initial + total * scales)
        measured = opt.measurement.run()
        before = opt.get_knob_values()
        step = opt.correction_direction(measured, knob_regularization_weight=.03,
                                        knob_regularization_target=start)
        residual = waist_fit_rows(error + response['matrix'] @ total, blocks)
        expected = cache.solve(old, residual, total)
        np.testing.assert_allclose(step / scales, expected, atol=1e-12)
        assert opt.get_knob_values() == before
        assert opt.response.svd is svd
    assert len(readings) == 2

    # Reject the full first step so the second solve starts away from the target.
    def forbid_old_solve(*args, **kwargs):
        pytest.fail('Waist correction bypassed the optimizer')
    monkeypatch.setattr(cache, 'solve', forbid_old_solve)
    readings.clear()
    rows = []
    result = correct_stage(ev, response, initial, scales, target,
        settings=IPSettings(max_iterations=2), measured=False, fallback=None,
        target_met=lambda metrics: False, report=rows.append,
        trial_guard=lambda tw: ['retry'] if len(readings) == 2 else [])
    assert result['accepted_steps'] == 2
    np.testing.assert_allclose(readings[2], .5 * readings[1], atol=1e-12)
    np.testing.assert_allclose(result['u'], readings[1], atol=1e-12)
    np.testing.assert_allclose(line.get(knobs), initial + result['u'] * scales)


def test_waist_beta_only_diagnostic_even_after_measured_fallback():
    blocks = waist_blocks()
    base = dict(betx=np.ones(3), bety=np.ones(3))
    line = xt.Line()
    line['trim'] = 0.
    spec = dict(blocks=blocks, knobs=['trim'], ips=['ip'], bpm_names=['a', 'b', 'c'])
    ev = SimpleNamespace(stage='waist', spec=spec, last_feedback={},
        feedback=SimpleNamespace(base=base), model=SimpleNamespace(
            line=line, ref=base, obs=np.arange(3), metrics=lambda tw: dict(alpha=tw['alpha'])))
    jac = np.zeros((19, 1))
    jac[2:8] = 100.  # A large BPM beta penalty would prevent this correction.
    jac[8:11] = 50.  # Common phase shift.
    jac[15] = 1.
    ev.set = lambda values: line.set(['trim'], values)
    def evaluate():
        value = line['trim']
        ev.last_twiss = dict(betx=base['betx']*(1+.01*value), bety=base['bety'],
                             alpha=value-1.)
        v = jac[:, 0]*value
        v[15] -= 1.
        return v
    ev.evaluate = evaluate
    result = correct_stage(ev, {'matrix': -jac}, np.zeros(1), np.ones(1), np.zeros(19),
        settings=IPSettings(allow_measured_fallback=True), measured=False,
        fallback=lambda *_: {'matrix': jac}, target_met=lambda m: abs(m['alpha']) < .01,
        report=lambda _: None)
    assert result['measured'] and result['target_met']
    assert result['u'][0] == pytest.approx(1/(1+.03**2))
    assert result['metrics']['bpm_beta_change_rms']['betx'] == pytest.approx(.01*result['u'][0])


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


def test_feedback_removes_orbit_feeddown_from_probe(tmp_path):
    class Table(SimpleNamespace):
        def __getitem__(self,key):return getattr(self,key)
    class Line:
        metadata={'correction_knobs':{'tunes':{'knobs':['tx','ty']}}}
        def __init__(self):self.values=dict(h=0.,v=0.,tx=0.,ty=0.,skew=0.)
        def get(self,names):return [self.values[k] for k in names]
        def set(self,names,values):self.values.update(zip(names,values))
        def twiss(self,**kw):
            v=self.values;k=v['skew'];x=v['h']+2*k;y=v['v']-k
            return Table(x=np.array([x]),y=np.array([y]),qx=.13+v['tx']+.1*k+.2*x,
                         qy=.2+v['ty']+.1*y,dy=np.array([3*k+4*y]),particle_on_co=None)
    line=Line();baseline=line.twiss()
    path=tmp_path/'global_responses_5d/optics_000';path.mkdir(parents=True)
    np.save(path/'tunes_matrix.npy',np.eye(2))
    model=SimpleNamespace(line=line,ref=baseline,names=['bpm'],reference_dir=tmp_path,kw={'coupling_edw_teng':True},twiss=line.twiss)
    orbit_data={p:dict(names=['bpm'],knobs=[k],U=np.ones((1,1)),s=np.ones(1),Vh=np.ones((1,1)),
                      target_weights=np.ones(1),knob_weights=np.ones(1)) for p,k in [('x','h'),('y','v')]}
    feedback=Feedback(model,baseline,orbit_data)
    line.values['skew']=.001
    raw=line.twiss()
    corrected,rows=feedback.both()
    assert raw.dy[0]==pytest.approx(-.001)
    assert corrected.dy[0]==pytest.approx(.003)
    np.testing.assert_allclose([corrected.x[0],corrected.y[0]],0.,atol=1e-14)
    np.testing.assert_allclose([corrected.qx,corrected.qy],[baseline.qx,baseline.qy],atol=1e-12)
    assert line.values['skew']==.001
    feedback.reset()
    np.testing.assert_array_equal(line.get(feedback.names),np.zeros(4))


class ToyEvaluation:
    """A controllable waist residual with an irreducible preservation cost."""
    def __init__(self):
        self.value = 0.
        self.model = SimpleNamespace(metrics=lambda tw: dict(
            max_ip_alpha=abs(tw), max_ip_beta_relative_error=0.))
        self.last_feedback = {}

    def set(self, values):
        self.value = float(values[0])

    def evaluate(self):
        self.last_twiss = self.value - 1.
        return np.array([self.last_twiss, 3.])


def toy_response(sign=1.):
    matrix = np.array([[sign], [0.]])
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    return dict(matrix=matrix, U=u, s=s, Vh=vh)


def test_waist_targets_stop_without_calibrating_residual_floor():
    evaluation = ToyEvaluation()
    settings = IPSettings()
    rows = []
    def forbidden_fallback(*args):
        pytest.fail('An already-corrected waist must not trigger calibration')
    result = correct_stage(evaluation, toy_response(), np.zeros(1), np.ones(1),
                           np.zeros(2), settings=settings, measured=False,
                           fallback=forbidden_fallback,
                           target_met=lambda m: settings.targets_met('waist', m),
                           report=rows.append)
    assert result['stop_reason'] == 'targets_met'
    assert result['accepted_steps'] == 1
    assert result['objective'] >= 9.  # Preservation terms need not vanish.
    assert not result['measured']
    assert rows[-1]['target_met']
    assert abs(evaluation.value - 1.) < settings.waist_alpha_tolerance


def test_fallback_on_last_iteration_gets_used():
    evaluation = ToyEvaluation()
    settings = IPSettings(max_iterations=1, allow_measured_fallback=True)
    calls, rows = [], []
    def fallback(values, reason):
        calls.append(values.copy())
        return toy_response()
    result = correct_stage(evaluation, toy_response(-1.), np.zeros(1), np.ones(1),
                           np.zeros(2), settings=settings, measured=False,
                           fallback=fallback,
                           target_met=lambda m: settings.targets_met('waist', m),
                           report=rows.append)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], [0.])
    assert [row['accepted'] for row in rows] == [False, True]
    assert result['attempts'] == 2
    assert result['measured'] and result['target_met']


def test_unsuccessful_fallback_is_bounded_and_restores_retained_state():
    evaluation = ToyEvaluation()
    settings = IPSettings(max_iterations=1, allow_measured_fallback=True)
    calls = []
    def fallback(values, reason):
        calls.append(values.copy())
        return toy_response(-1.)
    result = correct_stage(evaluation, toy_response(-1.), np.zeros(1), np.ones(1),
                           np.zeros(2), settings=settings, measured=False,
                           fallback=fallback, target_met=lambda m: False,
                           report=lambda row: None)
    assert len(calls) == 1
    assert result['attempts'] == 2
    assert result['stop_reason'] == 'stalled'
    assert evaluation.value == 0.
    assert result['accepted_steps'] == 0


def test_waist_targets_require_both_alpha_and_beta():
    settings = IPSettings()
    assert settings.targets_met('waist', dict(max_ip_alpha=.00995,
                                            max_ip_beta_relative_error=.00398))
    assert not settings.targets_met('waist', dict(max_ip_alpha=.011,
                                                max_ip_beta_relative_error=.00398))
    assert not settings.targets_met('waist', dict(max_ip_alpha=.00995,
                                                max_ip_beta_relative_error=.006))


def test_joint_step_preserves_coupling_boundary_instead_of_rejecting_descent():
    from ip_joint_correction import constrained_step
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
    from ip_joint_correction import constrained_step
    vector=np.array([1.5,0.,4.]);target=np.array([3.,0.,0.])
    groups=[dict(indices=np.array([0,1]),center=np.zeros(2),radius=1.,name='coupling')]
    step,result=constrained_step(np.eye(3),vector-target,np.zeros(3),vector,groups)
    assert result['success']
    assert np.linalg.norm((vector+step)[:2]) <= 1.+1e-6


def test_joint_impossible_constraints_report_failure():
    from ip_joint_correction import constrained_step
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


def test_cached_only_stall_never_requests_measurement():
    evaluation=ToyEvaluation()
    def forbidden(*args):
        pytest.fail('Cached-only mode must never build a seed response')
    result=correct_stage(evaluation,toy_response(-1.),np.zeros(1),np.ones(1),np.zeros(2),
        settings=IPSettings(),measured=False,fallback=forbidden,target_met=lambda m:False,report=lambda row:None)
    assert result['stop_reason']=='stalled'
    assert not result['measured']
    assert evaluation.value==0.
    assert IPSettings().check_directions==0


def test_missing_cache_does_not_build_during_correction(tmp_path,monkeypatch):
    import corr_ip
    model=SimpleNamespace(twiss=lambda:None)
    monkeypatch.setattr(corr_ip,'nominal_model',lambda *args:model)
    monkeypatch.setattr(corr_ip,'orbit_response_data',lambda *args:{})
    monkeypatch.setattr(corr_ip,'Feedback',lambda *args:None)
    monkeypatch.setattr(corr_ip,'make_evaluation',lambda *args:SimpleNamespace(spec={'reference':'test'}))
    def forbidden(*args,**kwargs):pytest.fail('Missing caches must not cause on-the-fly preparation')
    monkeypatch.setattr(corr_ip,'measure_response',forbidden)
    with pytest.raises(FileNotFoundError,match='100c_prepare_ip_responses'):
        corr_ip.prepare_ip_responses(tmp_path,allow_build=False)


def test_chromatic_restoration_is_a_separate_stage():
    from corr_ip import stage_names
    assert stage_names(IPSettings())==['waist','coupling_dispersion','chromatic_coupling_dispersion']
    assert stage_names(IPSettings(momentum_offsets=()))==['waist','coupling_dispersion']


def test_cached_joint_stall_never_requests_measurement(monkeypatch):
    import ip_joint_correction as joint
    evaluation=SimpleNamespace(set=lambda values:None,evaluate=lambda:np.array([1.]),
        target=np.zeros(1),violations=lambda vector:np.zeros(1),constraints=[],
        metrics=lambda:{'example':1.},acceptance=lambda:['unmet'],last_feedback={})
    monkeypatch.setattr(joint,'constrained_step',lambda *args:(np.zeros(1),dict(success=False)))
    def forbidden(*args):pytest.fail('Joint cached fit must not build a seed response')
    result=joint.correct_joint_stage(evaluation,{'matrix':np.ones((1,1))},np.zeros(1),np.ones(1),
        settings=IPSettings(),measured=False,fallback=forbidden,report=lambda row:None)
    assert result['stop_reason']=='solver_failed' and result['attempts']==1
    assert not result['measured'] and not result['target_met']
