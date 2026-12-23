"""Cached-only fitting, guard enforcement and transactional retention."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest
import xtrack as xt
import corr_chromatic_optics as normal
from corr_ip import IPSettings
from ip_joint_correction import constrained_step


def test_masked_objective_still_enforces_excluded_guard_rows():
    matrix=np.array([[1.],[2.]])
    vector=np.array([2.,0.])
    groups=[dict(indices=np.array([1]),center=np.array([0.]),radius=1.)]
    step,result=constrained_step(matrix,vector,np.zeros(1),vector,groups,fit=np.array([True,False]))
    assert result['success']
    assert step[0]==pytest.approx(-.5,abs=1e-6)
    assert abs((vector+matrix@step)[1])<=1+1e-6


def test_smooth_constraints_at_zero_and_empty_constraints():
    for groups in ([],[dict(indices=np.array([0,1]),center=np.zeros(2),radius=.5)]):
        step,result=constrained_step(np.eye(2),np.array([1.,1.]),np.zeros(2),np.zeros(2),groups)
        assert result['success']
        assert np.all(np.isfinite(step))
        if groups:assert np.linalg.norm(step)<=.5+1e-6


class Toy:
    def __init__(self,limit):
        self.limit=limit;self.knobs=['q'];self.scales=np.ones(1)
        self.line=xt.Line()
        self.line['q']=0.
        self.base=None
        self.slices={'phase': (slice(0, 1), 1.)}
        self.fit=np.array([True]);self.target=np.zeros(1);self.groups=[]
    @property
    def value(self):return self.line['q']
    def set(self,values):self.line.set(self.knobs,values)
    def evaluate(self):return np.array([self.value-1])
    def failures(self):return [] if abs(self.value)<=self.limit else ['actual optics guard']
    def metrics(self):return dict(value=self.value)


def test_backtracking_uses_actual_optics_and_restores_retained_machine():
    evaluation=Toy(.3);rows=[]
    result=normal.fit_chromatic_optics(evaluation,dict(matrix=np.ones((1,1))),
        normal.ChromaticOpticsSettings(max_iterations=1),rows.append)
    assert result['accepted_steps']==1
    assert .24<evaluation.value<.26
    assert [row['gain'] for row in rows[0]['trials']]==[1.,.5,.25]
    evaluation=Toy(0.);rows=[]
    result=normal.fit_chromatic_optics(evaluation,dict(matrix=np.ones((1,1))),normal.ChromaticOpticsSettings(),rows.append)
    assert result['accepted_steps']==0 and evaluation.value==0.
    assert result['stop_reason']=='no_improving_trial'


def test_missing_normal_cache_never_builds_on_seed(tmp_path,monkeypatch):
    model=SimpleNamespace(twiss=lambda:None)
    monkeypatch.setattr(normal,'nominal_model',lambda *a:model)
    monkeypatch.setattr(normal,'orbit_response_data',lambda *a:{})
    monkeypatch.setattr(normal,'Feedback',lambda *a:None)
    monkeypatch.setattr(normal,'NormalEvaluation',lambda *a:SimpleNamespace(spec={'reference':'test'}))
    with pytest.raises(FileNotFoundError,match='100d_prepare_off_momentum_responses'):
        normal.prepare_chromatic_optics_responses(tmp_path,allow_build=False)


def test_optional_failure_retains_exact_input(tmp_path,monkeypatch):
    source=tmp_path/'input.json.gz';source.write_bytes(b'accepted machine')
    def failure(*a,**k):raise RuntimeError('unstable optics')
    monkeypatch.setattr(normal,'prepare_chromatic_optics_responses',failure)
    output,report=normal.run_chromatic_optics(source,tmp_path/'out',tmp_path)
    assert output==source and source.read_bytes()==b'accepted machine'
    assert report['retained_input'] and report['status']=='retained'
    assert not (tmp_path/'out/corrected_machine.json.gz').exists()


def test_restoration_failure_does_not_release_candidate(tmp_path,monkeypatch):
    source=tmp_path/'input.json.gz';source.write_bytes(b'accepted machine')
    line=SimpleNamespace(to_json=lambda p:p.write_text('trial'))
    clean=SimpleNamespace(ref=None,kw={})
    monkeypatch.setattr(normal,'load_correction_line',lambda *a,**k:line)
    model=SimpleNamespace(twiss=lambda:None)
    monkeypatch.setattr(normal,'Model',lambda *a:model)
    monkeypatch.setattr(normal,'Feedback',lambda *a:None)
    monkeypatch.setattr(normal,'orbit_response_data',lambda *a:{})
    metrics=dict(max_ip_alpha=0.,max_ip_beta_relative_error=0.,c_minus=0.,max_ip_f1001=0.,max_ip_f1010=0.,max_ip_dy_m=0.)
    evaluation=SimpleNamespace(metrics=lambda:metrics,evaluate=lambda:np.ones(1),target=np.zeros(1),knobs=['q'],fit=np.ones(1,dtype=bool),scales=np.ones(1))
    monkeypatch.setattr(normal,'NormalEvaluation',lambda *a:evaluation)
    monkeypatch.setattr(normal,'fit_chromatic_optics',lambda *a:dict(initial_objective=1.,objective=.5,accepted_steps=1,stop_reason='iteration_limit',u=np.ones(1),values=np.zeros(1)))
    monkeypatch.setattr(normal,'run_ip_correction',lambda *a,**k:(tmp_path/'rejected',dict(status='incomplete',acceptance_failures=['alpha'])))
    result,report=normal.run_chromatic_optics(source,tmp_path/'out',tmp_path,prepared=(clean,{}, {},tmp_path/'cache'))
    assert result==source and report['stop_reason']=='restoration_failed'
    assert report['after']==metrics and report['retained_input']
    assert source.read_bytes()==b'accepted machine'


def test_normal_offsets_follow_sawtooth_and_phase_includes_wrap():
    evaluation=normal.NormalEvaluation.__new__(normal.NormalEvaluation)
    evaluation.settings=normal.ChromaticOpticsSettings(momentum_offsets=(-.003,.003))
    evaluation.line=SimpleNamespace(twiss=lambda **kw:kw['delta0'])
    evaluation.model=SimpleNamespace(kw=dict(steps_R_matrix={}, delta0=.0017, radiation_method='kick_as_co'))
    result=evaluation.off(SimpleNamespace(delta=[.0019],particle_on_co=None))
    np.testing.assert_allclose(list(result.values()),[-.0013,.0047])
    tw={'mux':np.array([.1,.4,.8]),'qx':1.2}
    np.testing.assert_allclose(normal.phase(tw,np.arange(3),'x'),[.3,.4,.5])


def test_reload_guard_failure_rolls_back_after_successful_ip_restore(tmp_path,monkeypatch):
    source=tmp_path/'input.json.gz';source.write_bytes(b'accepted machine')
    line=SimpleNamespace(to_json=lambda p:p.write_text('trial'),build_tracker=lambda:None,
        tracker=SimpleNamespace(track_flags=SimpleNamespace()),configure_radiation=lambda **kw:None)
    model=SimpleNamespace(twiss=lambda:None,kw={})
    clean=SimpleNamespace(ref=None,kw={})
    monkeypatch.setattr(normal,'load_correction_line',lambda *a,**k:line)
    monkeypatch.setattr(normal,'Model',lambda *a:model)
    monkeypatch.setattr(normal,'Feedback',lambda *a:None)
    monkeypatch.setattr(normal,'orbit_response_data',lambda *a:{})
    metrics=dict(max_ip_alpha=0.,max_ip_beta_relative_error=0.,c_minus=0.,max_ip_f1001=0.,max_ip_f1010=0.,max_ip_dy_m=0.)
    evaluation=SimpleNamespace(metrics=lambda:metrics,evaluate=lambda:np.ones(1),target=np.zeros(1),
        knobs=['q'],fit=np.ones(1,dtype=bool),scales=np.ones(1),off=lambda tw:{},
        failures=lambda:['Off-momentum coupling after restoration'],vector=lambda *a:np.array([.5]))
    monkeypatch.setattr(normal,'NormalEvaluation',lambda *a:evaluation)
    monkeypatch.setattr(normal,'fit_chromatic_optics',lambda *a:dict(initial_objective=1.,objective=.5,
        accepted_steps=1,stop_reason='iteration_limit',u=np.ones(1),values=np.zeros(1)))
    monkeypatch.setattr(normal,'run_ip_correction',lambda *a,**k:(tmp_path/'candidate',dict(status='completed')))
    monkeypatch.setattr(normal.xt,'load',lambda *a,**k:line)
    result,report=normal.run_chromatic_optics(source,tmp_path/'out',tmp_path,
        settings=normal.ChromaticOpticsSettings(validation_offsets=()),prepared=(clean,{}, {},tmp_path/'cache'))
    assert result==source and report['stop_reason']=='validation_failed'
    assert report['retained_input'] and source.read_bytes()==b'accepted machine'
    assert not (tmp_path/'out/corrected_machine.json.gz').exists()


def test_nonfinite_diagnostic_is_saved_without_losing_failure_details():
    import json
    data=normal.report_json({'settings':{'bound':1.},'trials':[{'objective':np.inf}],
        'metrics':{'x':np.array([np.nan,1.])}})
    assert json.loads(json.dumps(data,allow_nan=False))==dict(
        settings=dict(bound=1.),trials=[dict(objective=None)],metrics=dict(x=[None,1.]))


def test_101_missing_normal_cache_stops_before_installing_errors(tmp_path,monkeypatch):
    import commissioning_run as workflow
    calls=[]
    def missing(*a,**kw):
        assert a[-1] == 'clean'
        raise FileNotFoundError('Run 100d_prepare_off_momentum_responses.py first')
    def forbidden(*a,**kw):pytest.fail('Must not start a seed before checking cache availability')
    monkeypatch.setattr(workflow,'load_ip_references',lambda *a, **kw: ('clean', {}, {}))
    monkeypatch.setattr(workflow,'load_chromatic_optics_references',missing)
    monkeypatch.setattr(workflow,'prepare_machine',forbidden)
    monkeypatch.setattr(workflow,'start_progress_log',lambda *a,**kw:None)
    config=workflow.CommissioningRunConfig(seed=123,reference_dir=tmp_path,output_dir=tmp_path/'out',run_chromatic_optics=True)
    with pytest.raises(FileNotFoundError,match='100d_prepare'):
        workflow.run_commissioning(config)
    with pytest.raises(ValueError,match='requires IP'):
        workflow.run_commissioning(replace(config,run_ip_correction=False))


def test_normal_optimizer_matches_cached_problem_after_partial_step():
    # Interleave fit and constraint-only rows, including nonzero centers.
    line = xt.Line()
    initial = np.array([.003, -.002])
    scales = np.array([1e-5, 3e-6])
    total = np.array([.5, -.25])
    knobs = ['a', 'b']
    line.set(knobs, initial + total*scales)
    groups = [
        dict(name='on_dx', indices=np.array([3, 4]), center=np.array([2., -1.]), radius=.2),
        dict(name='off_dy', indices=np.array([1, 2]), center=np.zeros(2), radius=.35),
        dict(name='ip_alfx', indices=np.array([5]), center=np.array([.1]), radius=.5),
        dict(name='f1001', indices=np.array([6, 7]), center=np.zeros(2), radius=.4)]
    target = np.array([7., 0., 0., 2., -1., 0., 0., 0.])
    reading = target + np.array([3., 0., .1, 0., .01, .1, 0., .1])
    matrix = np.random.default_rng(9).normal(size=(8, 2))
    response = {'matrix': matrix.copy()}
    fit = np.array([True, False, False, True, True, True, True, True])
    ev = SimpleNamespace(line=line, base=None, knobs=knobs, scales=scales, groups=groups,
        target=target, fit=fit, evaluate=lambda: pytest.fail('Unexpected feedback'),
        slices=dict(phase=(slice(0, 1), .01), off_dy=(slice(1, 3), .003),
                    on_dx=(slice(3, 5), .0002), ip_alfx=(slice(5, 6), .01),
                    f1001=(slice(6, 8), .0003)))
    opt = normal.build_chromatic_optics_optimizer(ev, response, settings=normal.ChromaticOpticsSettings(),
                                             vector=reading)
    assert [c.kind for c in opt.constraints] == ['rms', 'rms', 'bounds', 'norm']
    assert len(opt.targets) == len(target)
    np.testing.assert_array_equal(response['matrix'], matrix)
    data = {opt.measurement: reading * opt.measurement.scales}
    before = opt.get_knob_values()
    dk, info = opt.compute_constrained_lstsq_step(action_results=data,
        knob_regularization_weight=.03, knob_regularization_target=initial,
        max_scaled_step=20., return_info=True)
    expected, old_info = constrained_step(matrix, reading-target, total, reading, groups, fit=fit)
    assert info['success'] and old_info['success']
    np.testing.assert_allclose(dk/scales, expected, atol=1e-9)
    assert opt.get_knob_values() == before
