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
@pytest.mark.parametrize('initial,maximum', [(.1, .2), (.15, .3), (.5, .5)])
def test_steps_depend_on_factor_not_grid(module, count, initial, maximum):
    settings = ({} if initial == .5 else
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
    # Half of the clipped 1.96% reduction is below 1%, despite a 50% proposal.
    assert not steps.reject(start, target)
    assert steps.log_step == pytest.approx(-np.log(.5))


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


@pytest.fixture
def polishing_toy():
    from dataclasses import dataclass

    class Twiss(dict):
        __getattr__ = dict.__getitem__

    def twiss(cminus, *, usable=True, chromatic=True):
        return Twiss(c_minus=cminus, usable=usable, chromatic=chromatic,
                     particle_on_co=object(), dqx=0., dqy=0.)

    @dataclass(frozen=True)
    class Readiness:
        c_minus: float = .003
        def goals(self, correction, tw, *, chrom=True):
            return dict(coupling=abs(tw.c_minus) < self.c_minus,
                        optics=tw.usable, chromaticity=not chrom or tw.chromatic)

    baseline = twiss(.002)
    correction = SimpleNamespace(commissioning_readiness=Readiness(),
        last_accepted_twiss=baseline, trim=0., fixed_strength_iterations=0,
        correction_errors=(ValueError,), failure_reason='budget exhausted')
    correction.snapshot = lambda: SimpleNamespace(
        trim=correction.trim, last_accepted_twiss=correction.last_accepted_twiss)
    def restore(snapshot):
        correction.trim, correction.last_accepted_twiss = snapshot.trim, snapshot.last_accepted_twiss
    correction.restore = restore
    return correction, twiss


@pytest.mark.parametrize('finish', ['budget', 'interrupt', 'success', 'all_unusable'])
def test_polishing_retains_best_fully_usable_state(module, polishing_toy, monkeypatch, finish):
    import correction_from_threading
    correction, twiss = polishing_toy
    policy = correction.commissioning_readiness
    baseline = correction.last_accepted_twiss
    candidates = [twiss(.001, usable=finish != 'all_unusable'),
                  twiss(.0001, usable=False),
                  twiss(.0002, chromatic=False), twiss(.0015)]
    if finish == 'success':
        candidates.append(twiss(.00025))
    if finish == 'all_unusable':
        candidates[-1]['usable'] = False
    def run(c, *, max_iterations, orbit_corrections, startup_iterations, on_iteration):
        assert max_iterations == 40 and startup_iterations == 0
        assert orbit_corrections is orbit
        assert c.commissioning_readiness.c_minus == .0003
        for index, candidate in enumerate(candidates, 1):
            c.fixed_strength_iterations = index
            c.trim = index
            c.last_accepted_twiss = on_iteration(candidate)
        if finish == 'interrupt':
            raise KeyboardInterrupt()
        return finish == 'success'
    monkeypatch.setattr(correction_from_threading, 'correct_from_threading', run)
    orbit = [object(), object()]
    if finish == 'interrupt':
        with pytest.raises(KeyboardInterrupt):
            module.polish_final_optics(correction, orbit, log=lambda *a: None)
    else:
        assert module.polish_final_optics(correction, orbit, log=lambda *a: None) == (finish == 'success')
    expected = 0 if finish == 'all_unusable' else 5 if finish == 'success' else 1
    assert correction.trim == expected
    assert correction.last_accepted_twiss is (baseline if expected == 0 else candidates[expected-1])
    assert correction.commissioning_readiness is policy
    report = correction.polishing_report
    assert report['selected_iteration'] == expected
    assert all(report['retained_readiness'].values())
    assert report['status'] == ('interrupted' if finish == 'interrupt' else
                                'complete' if finish == 'success' else 'incomplete')


def test_polishing_reuses_fresh_chromatic_measurement(module, polishing_toy, monkeypatch):
    import correction_from_threading
    correction, twiss = polishing_toy
    candidate = twiss(.0002)
    candidate.pop('dqx')
    fresh = twiss(.0002)
    calls = []
    def evaluate(**kwargs):
        calls.append(kwargs)
        return fresh
    correction.twiss = evaluate
    def run(c, **kwargs):
        c.fixed_strength_iterations = 1
        c.trim = 1.
        assert kwargs['on_iteration'](candidate) is fresh
        return True
    monkeypatch.setattr(correction_from_threading, 'correct_from_threading', run)
    assert module.polish_final_optics(correction, [], log=lambda *a: None)
    assert calls == [dict(co_guess=candidate.particle_on_co, chrom=True)]
    assert correction.last_accepted_twiss is fresh


def test_polishing_skips_satisfied_target(module, polishing_toy, monkeypatch):
    import correction_from_threading
    correction, twiss = polishing_toy
    correction.last_accepted_twiss = twiss(.0001)
    def unexpected(*a, **kw):
        pytest.fail('Already satisfied polishing target must not run correction')
    monkeypatch.setattr(correction_from_threading, 'correct_from_threading', unexpected)
    assert module.polish_final_optics(correction, [], log=lambda *a: None)
    assert correction.polishing_report['iterations'] == 0
