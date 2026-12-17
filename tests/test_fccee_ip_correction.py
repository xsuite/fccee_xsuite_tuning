"""Response reuse and inner feedback must retain the requested physical state."""
from types import SimpleNamespace
import numpy as np
import pytest

from corr_ip import Feedback, IPSettings
from ip_correction_steps import correct_stage
import ip_response_cache as cache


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
    path=tmp_path/'global_responses/optics_000';path.mkdir(parents=True)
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
    settings = IPSettings(max_iterations=1)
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
    settings = IPSettings(max_iterations=1)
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
