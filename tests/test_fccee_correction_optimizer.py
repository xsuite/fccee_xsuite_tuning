"""Explicit optimizer evaluations and outcome tagging."""
import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt


def test_correction_optimizer_tags_outcome_only_when_requested():
    base = importlib.import_module('fccee_tuning.corrections.correction_optimizer').CorrectionOptimizer
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line['quad'] = 1.
    calls = []

    def evaluate():
        value = line['quad']
        calls.append(value)
        return {'error': value}

    action = xt.Action(evaluate)
    opt = base(line, {'error': 1.}, settings=SimpleNamespace(),
               compute_metrics=lambda opt, tw: {}, goal=lambda opt, tw: False,
               vary=[xt.Vary('quad', step=1e-6)],
               targets=[action.target('error', value=0., tol=1e-12)])
    opt.set_response(np.array([[1.]]))
    assert calls == []
    initial_log_length = len(opt.log())
    assert opt.run_lstsq([{'error': 1.}], step_scale=.5) is opt
    assert line['quad'] == pytest.approx(.5)
    assert calls == []
    assert len(opt.log()) == initial_log_length

    assert opt.run_lstsq(action_results=[{'error': .5}], tag_outcome=True) is opt
    assert line['quad'] == pytest.approx(0.)
    assert calls == [pytest.approx(0.)]
    assert len(opt.log()) == initial_log_length + 1
