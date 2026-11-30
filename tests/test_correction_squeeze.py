"""Preserve trims, reference targets and accepted state along the optics path."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt
import xobjects as xo
from xdeps.optimize.response import ResponseMatrix


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module('correction_squeeze')


def test_program_preserves_trim_expressions_and_reaches_nominal(module):
    line = xt.Line(elements=[xt.Drift(length=1)])
    line['trim'] = .03
    line['family'] = 4 + 2*line.ref['trim']
    program = module.OpticsProgram(line, [{'family': 3.}, {'family': 1.}, {'family': 0.}])
    program.apply(.5)
    assert line['family'] == pytest.approx(3.06)
    line['trim'] = .05
    assert line['family'] == pytest.approx(3.1)
    program.apply(2.)
    assert line['family'] == pytest.approx(1.1)
    restored = module.OpticsProgram(line, [{'family': 3.}, {'family': 1.}, {'family': 0.}],
                                    installed_position=2.)
    restored.apply(.5)
    assert line['family'] == pytest.approx(3.1)
    with pytest.raises(ValueError, match='do not match'):
        module.OpticsProgram(line, [{'family': 3.}, {'family': 1.}, {'family': 0.}],
                             installed_position=2.)
    program.apply(0.)
    assert line['family'] == pytest.approx(4.1)
    with pytest.raises(ValueError):
        program.apply(2.1)
    assert program.position == 0.


@pytest.fixture
def toy(module):
    line = xt.Line(elements=[xt.Drift(length=1, _context=xo.ContextCpu())])
    line['family'], line['trim'] = 4., .03
    line['on_errors'] = line['on_nonlinear'] = 1.
    program = module.OpticsProgram(line, [{'family': 3.}, {'family': 0.}])
    def ref(value):
        return SimpleNamespace(name=np.array(['ip']), qx=value, dqx=value, dqy=value,
                               ddqx=value, ddqy=value, particle_on_co=object())
    old, new = ref(1), ref(2)
    class Target:
        action = object()
        value = 1.
        tar, tag, active, weight = 'qx', 'qx', True, 2.
        def eval(self, data):
            return data[self.action].qx
    target = Target()
    def opt():
        out = SimpleNamespace(targets=[target], reference=old,
            vary=[SimpleNamespace(name='trim',get_value=lambda:line['trim'],active=True,weight=1.)])
        out.response = ResponseMatrix([[1.]], out)
        return out
    correction = SimpleNamespace(reference=old, last_accepted_twiss=old,
        optimizers=SimpleNamespace(optics=opt(), chromaticity=opt()))
    correction.snapshot = lambda: SimpleNamespace(trim=line['trim'], last_accepted_twiss=correction.last_accepted_twiss)
    def restore(snapshot):
        line['trim'] = snapshot.trim
        correction.last_accepted_twiss = snapshot.last_accepted_twiss
    correction.restore = restore
    correction.twiss = lambda **kwargs: new
    correction.goals_met = lambda *args, **kwargs: True
    svd = correction.optimizers.optics.response.svd
    return line, program, correction, old, new, target, svd


@pytest.mark.parametrize('outcome', ['reject', 'exception', 'interrupt', 'false_success', 'accept'])
def test_trial_restores_all_state_unless_accepted(module, toy, outcome):
    line, program, correction, old, new, target, svd = toy
    def correct(c):
        line['trim'] = .2
        if outcome == 'exception':
            raise ValueError('unstable')
        if outcome == 'interrupt':
            raise KeyboardInterrupt()
        if outcome == 'false_success':
            c.goals_met = lambda *args, **kwargs: False
        return outcome != 'reject'
    error = dict(exception=ValueError, interrupt=KeyboardInterrupt, false_success=RuntimeError).get(outcome)
    if error:
        with pytest.raises(error):
            module.trial_squeeze_step(correction, program, .5, new, correct)
    else:
        assert module.trial_squeeze_step(correction, program, .5, new, correct) == (outcome=='accept')
    accepted = outcome == 'accept'
    assert program.position == (.5 if accepted else 0.)
    assert line['trim'] == (.2 if accepted else .03)
    assert correction.reference is (new if accepted else old)
    assert correction.last_accepted_twiss is (new if accepted else old)
    assert target.value == (2 if accepted else 1)
    assert correction.optimizers.optics.response.svd is svd
    assert correction.optimizers.optics.response_reference is old
    assert line['on_errors'] == line['on_nonlinear'] == 1.


@pytest.mark.parametrize('count', [2, 13, 100])
@pytest.mark.parametrize('initial,maximum', [(.1, .2), (.15, .3), (.3, .5), (.5, .5)])
def test_steps_depend_on_factor_not_grid(module, count, initial, maximum):
    settings = ({} if initial == .3 else
                dict(initial_reduction=initial, max_reduction=maximum))
    steps = module.BetaSqueezeSteps(np.geomspace(5., 1., count), **settings)
    target = steps.target(0., count-1)
    assert steps.factor_at(target) == pytest.approx(5*(1-initial))
    steps.accept(5)
    assert steps.factor_at(steps.target(target, count-1)) == pytest.approx(5*(1-initial)**2)
    steps.accept(4)
    assert steps.log_step == pytest.approx(min(-1.5*np.log(1-initial), -np.log(1-maximum)))
    steps.accept(1)
    assert steps.log_step == pytest.approx(min(-2.25*np.log(1-initial), -np.log(1-maximum)))
    assert steps.reject(0., target)
    assert steps.factor_at(steps.target(0., count-1)) == pytest.approx(5*np.sqrt(1-initial))


def test_endpoint_clipping_halves_actual_interval_and_stops_at_minimum(module):
    steps = module.BetaSqueezeSteps([5., 1.])
    start = -np.log(1.02/5)/np.log(5)
    target = steps.target(start, 1.)
    assert target == 1.
    assert steps.attempted_log_step(start, target) == pytest.approx(np.log(1.02))
    # Half of the clipped 1.96% reduction is below 1%, despite a 30% proposal.
    assert not steps.reject(start, target)
    assert steps.log_step == pytest.approx(-np.log(.7))


@pytest.mark.parametrize('factors', [[1], [1, 2], [2, 2], [2, 0], [2, np.nan]])
def test_invalid_factor_schedule(module, factors):
    with pytest.raises(ValueError):
        module.BetaSqueezeSteps(factors)


def test_resumed_step_and_minimum_boundary(module):
    steps = module.BetaSqueezeSteps([5., 1.], log_step=-2*np.log(.99))
    assert steps.reject(0., steps.target(0., 1.))
    assert steps.log_step == pytest.approx(-np.log(.99))
    assert not steps.reject(0., steps.target(0., 1.))
    with pytest.raises(ValueError, match='bounds'):
        module.BetaSqueezeSteps([5., 1.], log_step=.001)


def test_recovery_budget_rolls_back_destination_and_resets_for_next_trial(module,toy):
    line,program,c,old,new,target,svd=toy
    budgets=[]
    def exhausted(c):
        budgets.append(c.orbit_recovery_budget)
        assert c.orbit_recovery_budget.failures==0
        line['trim']=.2
        for _ in range(6):
            c.orbit_recovery_budget.record(False,{})
    for _ in range(2):
        assert not module.trial_squeeze_step(c,program,.5,new,exhausted)
        assert program.position==0. and line['trim']==.03
        assert c.reference is old and c.last_accepted_twiss is old
        assert c.last_orbit_recovery_budget['failures']==6
        assert not hasattr(c,'orbit_recovery_budget')
        assert '6 times' in c.failure_reason
    assert budgets[0] is not budgets[1]


def test_polishing_entry_uses_recovered_coupling_procedure(module, monkeypatch):
    import correction_polishing
    correction, orbit, log = object(), [object()], object()
    def run(c, o, *, max_iterations, log):
        assert c is correction and o is orbit and max_iterations == 40
        return True
    monkeypatch.setattr(correction_polishing, 'polish_coupling_after_recovery', run)
    assert module.polish_final_optics(correction, orbit, log=log)
