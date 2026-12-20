"""Fixed restart guards, bounded cached fitting and atomic rollback."""
from types import SimpleNamespace
import numpy as np
import pytest

from corr_ip import IPSettings
import ip_cached_restart as recovery
from ip_correction_steps import correct_stage


class Table(SimpleNamespace):
    def __getitem__(self, name):
        return getattr(self, name)


def table():
    return Table(x=np.zeros(3), y=np.zeros(3), betx=np.ones(3), bety=np.ones(3),
                 mux=np.array([0., .1, .2]), muy=np.array([0., .2, .4]),
                 dx=np.zeros(3), qx=.13, qy=.2)


def metrics(error=0.):
    return dict(max_ip_alpha=0., max_ip_beta_relative_error=0., c_minus=0.,
                max_ip_f1001=error, max_ip_f1010=0., max_ip_dy_m=0.)


def test_guard_is_fixed_to_stage_entrance_and_rejects_nonfinite():
    model=SimpleNamespace(obs=np.arange(3), metrics=lambda tw:metrics())
    base=table(); tw=table(); settings=IPSettings()
    tw.betx *= 1.004
    assert recovery.preservation_failures(model,base,tw,settings)==[]
    tw.betx *= 1.004
    assert any('beta x' in f for f in recovery.preservation_failures(model,base,tw,settings))
    tw=table();tw.dx[1]=np.nan
    assert any('Dx' in f for f in recovery.preservation_failures(model,base,tw,settings))


def test_actual_guard_can_reject_every_improving_objective():
    class Evaluation:
        def __init__(self):
            self.value=0.;self.last_feedback={}
            self.model=SimpleNamespace(metrics=lambda tw:dict(error=abs(tw-1)))
        def set(self, values):self.value=float(values[0])
        def evaluate(self):
            self.last_twiss=self.value
            return np.array([self.value-1])
    e=Evaluation();rows=[]
    response=dict(matrix=np.ones((1,1)),U=np.ones((1,1)),s=np.ones(1),Vh=np.ones((1,1)))
    result=correct_stage(e,response,np.zeros(1),np.ones(1),np.zeros(1),
        settings=IPSettings(),measured=False,fallback=lambda *_:pytest.fail('Measured response'),
        target_met=lambda m:m['error']<.01,report=rows.append,
        trial_guard=lambda tw:['Fixed guard exceeded'] if tw else [])
    assert not result['target_met'] and result['accepted_steps']==0
    assert e.value==0 and rows[0]['guard_failures']==['Fixed guard exceeded']


@pytest.mark.parametrize('reload_ok', [True, False])
def test_restart_reload_transaction_and_original_feedback(tmp_path, monkeypatch, reload_ok):
    class Line:
        def __init__(self):self.values={'skew':2.,'orbit':3.,'tune':4.}
        def get(self,names):return [self.values[n] for n in names]
        def set(self,names,values):self.values.update(zip(names,values))
        def to_json(self,path):path.write_text('{}')
    line=Line();baseline=table();best=table()
    model=SimpleNamespace(line=line,obs=np.arange(3),
        metrics=lambda tw:metrics(getattr(tw,'error',0.)),
        target=lambda tw,stage:np.array([id(tw)]))
    feedback=SimpleNamespace(names=['orbit','tune'],base=baseline,original=np.array([-3.,-4.]))
    e=SimpleNamespace(model=model,knobs=['skew'],feedback=feedback,last_twiss=best,last_feedback={'saved':True})
    previous=dict(u=np.array([2.]),metrics=metrics(.004),objective=100.,stop_reason='stalled',
                  target_met=False,accepted_steps=3,attempts=4,measured=False)
    response=object();rows=[]
    def fit(evaluation, cached, values, scales, target, **kw):
        assert cached is response and evaluation.feedback.base is best
        assert feedback.base is baseline
        np.testing.assert_equal(evaluation.feedback.original,[3.,4.])
        np.testing.assert_equal(feedback.original,[-3.,-4.])
        assert kw['settings'].max_iterations==3 and not kw['settings'].allow_measured_fallback
        assert target[0]==id(best)
        np.testing.assert_equal(values,[2.])
        line.set(['skew','orbit','tune'],[2.5,8.,9.])
        e.last_twiss=table();e.last_feedback={}
        kw['report'](dict(iteration=0,accepted=True,objective=1.,metrics=metrics(),target_met=True))
        return dict(u=np.array([.5]),metrics=metrics(),objective=1.,stop_reason='targets_met',
                    target_met=True,accepted_steps=1,attempts=1,measured=False)
    monkeypatch.setattr(recovery,'correct_stage',fit)
    reloaded=table();reloaded.error=0. if reload_ok else .004
    monkeypatch.setattr(recovery,'reload_twiss',lambda path,model:reloaded)
    result=recovery.restart_stage(e,response,np.array([0.]),np.array([1.]),previous,
        baseline=baseline,settings=IPSettings(),output=tmp_path,report=rows.append)
    assert rows[0]['iteration']==4 and rows[0]['fit_method']=='cached_restart'
    assert result['attempts']==5 and result['recovery']['reload_checked']
    if reload_ok:
        assert result['target_met'] and result['recovery']['retained']
        assert result['accepted_steps']==4 and result['u'][0]==2.5
        assert line.values=={'skew':2.5,'orbit':8.,'tune':9.}
    else:
        assert not result['target_met'] and not result['recovery']['retained']
        assert result['accepted_steps']==3 and result['u'][0]==2.
        assert line.values=={'skew':2.,'orbit':3.,'tune':4.}
        assert e.last_twiss is best and e.last_feedback=={'saved':True}
        assert e.feedback is feedback


def test_restart_exception_restores_all_knobs(tmp_path, monkeypatch):
    class Line:
        values=np.array([1.,2.])
        def get(self,names):return self.values.copy() if len(names)==2 else self.values[:1].copy()
        def set(self,names,values):self.values[:len(names)]=values
    line=Line();tw=table()
    e=SimpleNamespace(knobs=['skew'],feedback=SimpleNamespace(names=['orbit']),
        model=SimpleNamespace(line=line,target=lambda *_:np.zeros(1)),last_twiss=tw,last_feedback={})
    previous=dict(u=np.array([1.]),attempts=2,stop_reason='stalled',target_met=False)
    def fail(*args,**kw):
        line.values[:]=99
        raise RuntimeError('Twiss failed')
    monkeypatch.setattr(recovery,'correct_stage',fail)
    result=recovery.restart_stage(e,{},np.zeros(1),np.ones(1),previous,baseline=tw,
        settings=IPSettings(),output=tmp_path,report=lambda row:None)
    np.testing.assert_equal(line.values,[1.,2.])
    assert result['recovery']['error']=='Twiss failed' and not result['target_met']
