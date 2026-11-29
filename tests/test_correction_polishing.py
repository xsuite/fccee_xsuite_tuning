"""Atomic polishing accepts the recovered machine and rolls back all controls."""
from types import SimpleNamespace

import pytest

import correction_polishing as module


@pytest.fixture
def machine(monkeypatch):
    class Line(dict):
        def set(self, values):
            self.update(values)
    class Twiss(dict):
        __getattr__ = dict.__getitem__
    def tw(value, ready=True):
        return Twiss(c_minus=value, ready=ready, dqx=0., dqy=0., particle_on_co=None)
    line = Line(skew=0., orbit=0., quad=0., tune=0., sext=0.)
    line.metadata = {'orbit_recovery_penalty': 100.}
    c = SimpleNamespace(line=line, last_accepted_twiss=tw(.001),
        commissioning_readiness=SimpleNamespace(goals=lambda c,t,**kw: {'ready':t.ready}),
        correction_errors=(ValueError,), reference=object(), log=lambda *a:None)
    c.snapshot = lambda: SimpleNamespace(knob_values=dict(line), last_accepted_twiss=c.last_accepted_twiss)
    def restore(s):
        line.set(s.knob_values)
        c.last_accepted_twiss = s.last_accepted_twiss
    c.restore = restore
    c.twiss = lambda **kw: tw(.0001)  # Raw trial always looks good.
    opt = SimpleNamespace(step_scale=.5,
        vary=[SimpleNamespace(name='skew',get_value=lambda:line['skew'])])
    opt.run_lstsq = lambda **kw: line.set({'skew':line['skew']+1.})
    c.optimizers = SimpleNamespace(coupling=opt)
    monkeypatch.setattr(module, 'coupling_solve_twiss', lambda *a,**kw: None)
    return c, tw


def test_judge_recovered_coupling_and_restore_before_backtracking(machine, monkeypatch):
    c, tw = machine
    calls=[]
    def recover(c, orbit, measured, event, **kw):
        calls.append(dict(c.line))
        if len(calls)==1:
            return measured
        assert all(c.line[k]==0 for k in ['orbit','quad','tune','sext'])
        c.line.set(dict(orbit=1.,quad=2.,tune=3.,sext=4.))
        # Full trial worsens coupling only after recovery; half trial passes.
        return tw(.002 if c.line['skew']==1. else .0002)
    monkeypatch.setattr(module,'recover_polishing_trial',recover)
    assert module.polish_coupling_after_recovery(c,[],log=lambda *a:None)
    assert c.line['skew']==.5
    assert c.line['sext']==4.
    assert c.last_accepted_twiss.c_minus==.0002
    trials=c.polishing_report['candidates'][0]['trials']
    assert trials[0]['rejection']=='c_minus_did_not_improve'
    assert trials[1]['accepted']


@pytest.mark.parametrize('outcome',['unready','exception','interrupt'])
def test_failed_recovery_restores_all_controls(machine,monkeypatch,outcome):
    c, tw=machine
    original=dict(c.line); initial=c.last_accepted_twiss; calls=[]
    def recover(c,orbit,measured,event,**kw):
        calls.append(True)
        if len(calls)==1:
            return measured
        c.line.set(dict(orbit=1.,quad=2.,tune=3.,sext=4.))
        if outcome=='unready':
            event['rejection']='readiness_recovery_stalled'
            return None
        raise KeyboardInterrupt() if outcome=='interrupt' else ValueError('bad trial')
    monkeypatch.setattr(module,'recover_polishing_trial',recover)
    if outcome=='interrupt':
        with pytest.raises(KeyboardInterrupt):
            module.polish_coupling_after_recovery(c,[],min_step=.5,log=lambda *a:None)
    else:
        assert not module.polish_coupling_after_recovery(c,[],min_step=.5,log=lambda *a:None)
    assert c.line==original
    assert c.last_accepted_twiss is initial


def test_original_input_retained_if_initial_cleanup_worsens_coupling(machine,monkeypatch):
    c,tw=machine; original=dict(c.line); calls=[]
    def recover(c,orbit,measured,event,**kw):
        calls.append(True)
        c.line['orbit']=1.
        return tw(.002 if len(calls)==1 else .003)
    monkeypatch.setattr(module,'recover_polishing_trial',recover)
    assert not module.polish_coupling_after_recovery(c,[],min_step=1.,log=lambda *a:None)
    assert c.line==original
    assert c.polishing_report['after_c_minus']==.001


def test_transient_coupling_failure_can_recover_without_retaining_bad_state(machine,monkeypatch):
    c,tw=machine
    c.commissioning_readiness.goals = lambda c,t,**kw: dict(
        coupling_c_minus=t.c_minus < .003, optics=t.ready)
    calls=[]
    def recover(c,orbit,measured,event,**kw):
        assert kw['orbit_penalty']==100.
        calls.append(True)
        # Initial orbit normalization worsens coupling above normal readiness.
        # The first correction improves it but remains above that limit.
        return tw([.006,.004,.0002][len(calls)-1])
    monkeypatch.setattr(module,'recover_polishing_trial',recover)
    assert module.polish_coupling_after_recovery(c,[],log=lambda *a:None)
    assert len(calls)==3
    assert c.polishing_report['after_c_minus']==.0002
    assert c.polishing_report['selected_iteration']==2


def test_orbit_endpoint_used_even_when_input_below_50um(machine,monkeypatch):
    c,tw=machine
    c.commissioning_readiness.orbit_rms=100e-6
    c.commissioning_readiness.orbit_peak=2e-3
    orbit=[SimpleNamespace(plane='y',metrics=lambda t: dict(bpm_rms=25e-6,bpm_max=1e-4))]
    endpoint=tw(.004)
    def cleanup(line,orbits,penalties,**kw):
        assert penalties==[100.]
        line['orbit']=1.
        return endpoint,[dict(stop_reason='small_objective_change')]
    monkeypatch.setattr(module,'cleanup_closed_orbit',cleanup)
    c.twiss=lambda **kw:endpoint
    assert module.polishing_orbit_endpoint(c,orbit,tw(.001),{},100.) is endpoint
    assert c.line['orbit']==1.


def test_recovery_returns_working_state_with_coupling_failure(machine,monkeypatch):
    c,tw=machine
    working=tw(.004)
    c.correction_knobs=list(c.line)
    c.commissioning_readiness.goals=lambda c,t,**kw: dict(
        coupling_c_minus=False,vertical_dispersion=True,optics=True,tunes=True)
    c.optimizers.optics=SimpleNamespace(goal=lambda t:True)
    c.optimizers.tunes=SimpleNamespace(goal=lambda t:True)
    monkeypatch.setattr(module,'polishing_orbit_endpoint',lambda *a,**kw:working)
    def unexpected(**kw):
        pytest.fail('Chromaticity must wait for original on-momentum readiness')
    c.twiss=unexpected
    assert module.recover_polishing_trial(c,[],working,{},orbit_penalty=100.) is working


def test_budget_restores_input_if_only_working_states_are_unusable(machine,monkeypatch):
    c,tw=machine
    original=dict(c.line)
    c.commissioning_readiness.goals=lambda c,t,**kw: dict(coupling_c_minus=t.c_minus<.003)
    calls=[]
    def recover(c,orbit,measured,event,**kw):
        calls.append(True)
        c.line['orbit']=1.
        return tw(.006 if len(calls)==1 else .004)
    monkeypatch.setattr(module,'recover_polishing_trial',recover)
    assert not module.polish_coupling_after_recovery(c,[],max_iterations=1,log=lambda *a:None)
    assert c.line==original
    assert c.polishing_report['candidates'][0]['accepted']
    assert c.polishing_report['after_c_minus']==.001


def test_satisfied_target_skips_cleanup_and_preserves_input(machine,monkeypatch):
    c,tw=machine
    c.last_accepted_twiss=tw(.0001)
    def unexpected(*a,**kw):
        pytest.fail('Already polished machine must be retained without cleanup')
    monkeypatch.setattr(module,'recover_polishing_trial',unexpected)
    assert module.polish_coupling_after_recovery(c,[],log=lambda *a:None)
    assert c.polishing_report['iterations']==0
