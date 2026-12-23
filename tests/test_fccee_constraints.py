"""Constrained proposals on a supplied snapshot, without action calls."""

import numpy as np
import pytest
import xtrack as xt

from constraints import Constraint
from correction_optimizer import CorrectionOptimizer


def make_optimizer():
    line = xt.Line()
    line.set(['a', 'b'], [1., -2.])
    action = xt.Action(lambda: pytest.fail('Unexpected measurement'))
    reading = dict(phase=-4., left=1., right=-2.)
    phase = action.target('phase', value=0., weight=3., tag='phase')
    left = action.target('left', value=1., weight=.1, tag='left')
    right = xt.Target('right', action=action, weight=50., tag='right')
    opt = CorrectionOptimizer(
        line, reading, settings=None, compute_metrics=lambda *_: {}, goal=lambda *_: False,
        targets=[phase, left],
        constraints=[
            Constraint.rms([right, left], center=[-2., 1.], limit=.5, tag='dx'),
            Constraint.norm([left, right], center=[1., -2.], limit=1., tag='rdt'),
            Constraint.bounds(phase, lower=-5., upper=1., tag='phase')],
        vary=[xt.Vary('a', weight=.2, step=.01), xt.Vary('b', weight=2., step=.01)])
    opt.set_response([[1., 1.], [1., 0.], [0., 1.]])
    return opt, {action: reading}


def test_shared_rows_activation_and_physical_status():
    opt, data = make_optimizer()
    assert opt.response.rows == ('phase', 'left', 'right')
    assert opt.n_objectives == 2
    assert opt.constraints['dx'].targets[1] is opt.targets['left']
    # Disable the objective on 'left'. Both constraints must still see it.
    opt.targets['left'].active = False
    for weight in (10., .01):
        opt.targets['right'].weight = weight
        step = opt.compute_constrained_lstsq_step(action_results=data)
        np.testing.assert_allclose(step, [.5, .5], atol=1e-6)
    now = opt.constraint_status(action_results=data)
    predicted = opt.constraint_status(action_results=data, knob_changes=step)
    assert now['value', 'dx'] == 0.
    assert predicted['value', 'dx'] == pytest.approx(.5)
    assert predicted['value', 'rdt'] == pytest.approx(np.sqrt(.5))
    assert predicted.met.all()
    assert opt.get_knob_values() == {'a': 1., 'b': -2.}

    opt.constraints['dx'].active = False
    step = opt.compute_constrained_lstsq_step(action_results=data)
    np.testing.assert_allclose(step, np.full(2, 1/np.sqrt(2)), atol=1e-6)
    opt.constraints['rdt'].active = False
    opt.vary[1].active = False
    assert opt.compute_constrained_lstsq_step(action_results=data) == pytest.approx([4., 0.])


def test_knob_limits_regularization_and_solver_guards():
    opt, data = make_optimizer()
    opt.vary[1].active = False
    opt.targets['left'].active = False
    opt.targets['phase'].weight = 1.
    opt.vary[0].limits = (.5, 1.4)
    # min (x-4)^2 + (x+.2)^2/.2^2, with the current knob already
    # .2 above its preferred value.
    step = opt.compute_constrained_lstsq_step(action_results=data,
        knob_regularization_weight=1., knob_regularization_target={'a': .8, 'b': -2.})
    assert step == pytest.approx([-1/26, 0.])
    assert opt.compute_constrained_lstsq_step(action_results=data) == pytest.approx([.4, 0.])
    assert opt.compute_constrained_lstsq_step(
        action_results=data, max_scaled_step=1.) == pytest.approx([.2, 0.])
    for solve in (opt.solve, opt.step, opt.run_bfgs, opt.run_lstsq, opt.compute_lstsq_step):
        with pytest.raises(NotImplementedError, match='compute_constrained_lstsq_step'):
            solve()
    assert opt.get_knob_values() == {'a': 1., 'b': -2.}


def test_infeasible_and_missing_measurements():
    opt, data = make_optimizer()
    opt.set_response(np.zeros((3, 2)))
    next(iter(data.values()))['phase'] = 2.
    assert not opt.constraint_status(action_results=data)['met', 'phase']
    _, info = opt.compute_constrained_lstsq_step(action_results=data, return_info=True)
    assert not info['success']
    with pytest.raises(RuntimeError, match='Constrained least squares failed'):
        opt.compute_constrained_lstsq_step(action_results=data)
    with pytest.raises(ValueError, match='action_results'):
        opt.compute_constrained_lstsq_step(action_results=None)
    opt.set_response(None)
    with pytest.raises(ValueError, match='fixed response'):
        opt.compute_constrained_lstsq_step(action_results=data)
