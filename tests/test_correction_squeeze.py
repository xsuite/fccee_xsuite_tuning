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
        optimizers=SimpleNamespace(optics=opt(), chromaticity=opt(), second_order_chrom=opt()))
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
