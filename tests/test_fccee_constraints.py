"""Constrained proposals on a supplied snapshot, without action calls."""

import numpy as np
import pytest
import xtrack as xt

from fccee_tuning.corrections.constraints import Constraint
from fccee_tuning.corrections.correction_optimizer import CorrectionOptimizer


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


def test_vector_constraints_share_rows_and_preserve_order():
    line = xt.Line()
    line['a'] = 0.
    action = xt.Action(lambda: pytest.fail('Unexpected measurement'))
    real = action.target('r', value=2., weight=[2., 3.], tag='real')
    imag = action.target('i', value=None, weight=[4., 5.], tag='imag')
    tune = action.target('q', value=2., tag='q')
    reading = dict(r=np.zeros(2), i=np.zeros(2), q=0.)
    opt = CorrectionOptimizer(
        line, reading, settings=None, compute_metrics=lambda *_: {}, goal=lambda *_: False,
        targets=[real, tune], vary=[xt.Vary('a', weight=.5)],
        constraints=[Constraint.norm([real, imag], limit=1., per_component=True, tag='pair'),
                     Constraint.rms(imag, limit=1., tag='rms'),
                     Constraint.bounds(real, lower=[-1., -2.], upper=2., tag='bounds'),
                     Constraint.nonlinear(targets=[imag, tune, real], function=lambda y: y[2],
                                          gradient=lambda y: [0., 0., 1., 0., 0.],
                                          upper=1., tag='ordered')])
    opt.set_response([[1.], [0.], [1.], [0.], [1.]])
    assert opt.n_objectives == 3 and opt.n_rows == 5
    np.testing.assert_array_equal(opt.constraints['ordered'].indices, [3, 4, 2, 0, 1])
    np.testing.assert_array_equal(opt.constraints['bounds'].limit, [1.5, 2.])
    groups = list(opt.constraints['pair'].groups())
    np.testing.assert_array_equal([g['indices'] for g in groups], [[0, 3], [1, 4]])
    assert next(opt.constraints['rms'].groups())['radius'] == pytest.approx(np.sqrt(2))
    assert opt.objective(dict(reading, i=np.ones(2))) == 4.*(4. + 9. + 1.)
    # Both complex magnitudes can reach 1 independently, even if the shared
    # real-part objective is disabled or its weights are changed.
    for active in (True, False):
        opt.targets['real'].active = active
        opt.targets['real'].weight = [1., 7.]
        step = opt.compute_constrained_lstsq_step(action_results=[reading])
        np.testing.assert_allclose(step, [1.], atol=1e-6)


def test_per_component_norm_rejects_inconsistent_lengths():
    line = xt.Line()
    line['a'] = 0.
    action = xt.Action(lambda: pytest.fail('Unexpected measurement'))
    real = action.target('r', value=0., tag='real')
    imag = action.target('i', value=None, tag='imag')
    with pytest.raises(ValueError, match='equal-length'):
        CorrectionOptimizer(
            line, dict(r=np.zeros(2), i=np.zeros(3)), settings=None,
            compute_metrics=lambda *_: {}, goal=lambda *_: False,
            targets=[real], vary=[xt.Vary('a', weight=1.)],
            constraints=[Constraint.norm([real, imag], limit=1., per_component=True)])


def test_objective_scores_active_targets_and_scaled_knobs(monkeypatch):
    opt, data = make_optimizer()
    measured = dict(next(iter(data.values())), left=4., right=100.)
    # The 'left' row is shared with two constraints. 'right' is constraint-only.
    cost, residual = opt.objective(measured, return_residual=True)
    np.testing.assert_allclose(residual, [-12., .3])
    assert cost == pytest.approx(144.09)
    opt.targets['left'].active = False
    opt.targets['phase'].weight = .5
    opt.vary[0].weight = .25
    for vary in opt.vary:
        monkeypatch.setattr(vary, 'container', {})
    saved = dict(knob_values={'b': 2., 'a': 1.5}, knob_regularization_weight=.5)
    # Without an explicit reference the next increment starts at zero.
    assert opt.objective(measured, **saved) == 4.
    assert opt.objective(measured, **saved, knob_regularization_target=0.) == 4. + .25*(36. + 1.)
    for reference in ([1., -2.], {'b': -2., 'a': 1.}):
        assert opt.objective(measured, **saved, knob_regularization_target=reference) == 6.
    opt.vary[1].active = False
    assert opt.objective(measured, **saved, knob_regularization_target=[1., -2.]) == 5.


def test_prediction_matches_replayed_objective_without_live_reads(monkeypatch):
    opt, data = make_optimizer()
    measured = next(iter(data.values()))
    for vary in opt.vary:
        monkeypatch.setattr(vary, 'container', {})
    knobs = np.array([1.5, 2.])
    dk = np.array([.2, -.5])
    opt.targets['phase'].weight = .5
    opt.vary[0].weight = .25
    assert opt.max_scaled_step(dk) == pytest.approx(.8)
    # The right observable has a large weight but is only a guard.
    trial = dict(phase=-4.3, left=1.2, right=-2.5)
    for target in (None, 0., {'a': 1., 'b': -2.}):
        options = dict(knob_regularization_weight=.5, knob_regularization_target=target)
        before = opt.objective(measured, knob_values=knobs, **options)
        expected = opt.objective(trial, knob_values=knobs + dk, knob_regularization_weight=.5,
                                 knob_regularization_target=knobs if target is None else target)
        assert opt.predicted_objective(measured, dk, knob_values=knobs, **options) == pytest.approx(expected)
        change = opt.predicted_objective(measured, dk, knob_values=knobs, return_change=True, **options)
        assert change == pytest.approx(expected - before)
    opt.targets['left'].active = False
    opt.vary[1].active = False
    assert opt.predicted_objective(measured, [.2, 0.], knob_values=knobs) == pytest.approx(1.9**2)
    with pytest.raises(ValueError, match='Inactive'):
        opt.predicted_objective(measured, dk, knob_values=knobs)
    for invalid in ([1.], [np.nan, 0.]):
        with pytest.raises(ValueError, match='increments'):
            opt.predicted_objective(measured, invalid, knob_values=knobs)
    opt.set_response(None)
    with pytest.raises(ValueError, match='fixed response'):
        opt.predicted_objective(measured, dk, knob_values=knobs)


def test_predicted_change_resolves_small_descent():
    opt, data = make_optimizer()
    measured = dict(next(iter(data.values())), phase=-1e16)
    dk = [.1, 0.]
    assert opt.predicted_objective(measured, dk) == opt.objective(measured)
    assert opt.predicted_objective(measured, dk, return_change=True) < 0.


def test_objective_rejects_invalid_regularization():
    opt, data = make_optimizer()
    measured = next(iter(data.values()))
    for weight in (-1., np.inf, np.nan):
        with pytest.raises(ValueError, match='regularization'):
            opt.objective(measured, knob_regularization_weight=weight)
    for reference in ([1.], [1., np.nan], {'a': 0.}):
        with pytest.raises(ValueError):
            opt.objective(measured, knob_regularization_weight=1., knob_regularization_target=reference)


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
    prediction = opt.response.matrix @ step
    assert np.linalg.norm(prediction[1:]) == pytest.approx(np.sqrt(.5))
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


def test_saved_knobs_control_bounds_and_regularization_without_live_reads(monkeypatch):
    opt, data = make_optimizer()
    opt.vary[1].active = False
    opt.targets['left'].active = False
    opt.targets['phase'].weight = 1.
    opt.vary[0].limits = (.5, 1.4)
    for vary in opt.vary:
        monkeypatch.setattr(vary, 'container', {})
    saved = dict(action_results=data, knob_values=[1., -2.])
    assert opt.compute_constrained_lstsq_step(**saved) == pytest.approx([.4, 0.])
    step = opt.compute_constrained_lstsq_step(**saved,
        knob_regularization_weight=1., knob_regularization_target=[.8, -2.])
    assert step == pytest.approx([-1/26, 0.])
    for invalid in ([1.], [1., np.nan]):
        with pytest.raises(ValueError, match='knob values'):
            opt.compute_constrained_lstsq_step(action_results=data, knob_values=invalid)


def test_infeasible_and_missing_measurements():
    opt, data = make_optimizer()
    opt.set_response(np.zeros((3, 2)))
    next(iter(data.values()))['phase'] = 2.
    _, info = opt.compute_constrained_lstsq_step(action_results=data, return_info=True)
    assert not info['success']
    with pytest.raises(RuntimeError, match='Constrained least squares failed'):
        opt.compute_constrained_lstsq_step(action_results=data)
    with pytest.raises(ValueError, match='action_results'):
        opt.compute_constrained_lstsq_step(action_results=None)
    opt.set_response(None)
    with pytest.raises(ValueError, match='fixed response'):
        opt.compute_constrained_lstsq_step(action_results=data)


def test_nonlinear_constraint_uses_declared_unweighted_observables_and_physical_steps():
    line = xt.Line()
    line.set(['a', 'b'], [2., 3.])
    reading = dict(x=1., y=-2., z=0.)
    action = xt.Action(lambda: pytest.fail('Unexpected measurement'))
    x = action.target('x', value=5., weight=7.)
    y = xt.Target('y', action=action, weight=13.)
    z = xt.Target('z', action=action, weight=.01)
    # In physical increments the three readings are 1+da, -2+db, 3*da.
    # Only a is active. The first limit becomes 9*da**2 + 1 + da <= 3.75.
    limit = Constraint.nonlinear(
        targets=[z, x, y], function=lambda v: v[0]**2 + v[1] + v[2] + 2.,
        gradient=lambda v: [2*v[0], 1., 1.], upper=3.75, tag='mixed')
    opt = CorrectionOptimizer(line, reading, settings=None, compute_metrics=lambda *_: {},
        goal=lambda *_: False, targets=[x], constraints=[limit],
        vary=[xt.Vary('a', weight=.2, step=.01), xt.Vary('b', weight=4., active=False)])
    opt.set_response([[1., 0.], [3., 0.], [0., 1.]])
    step, info = opt.compute_constrained_lstsq_step(action_results=[reading], return_info=True)
    np.testing.assert_allclose(step, [.5, 0.], atol=1e-7)
    assert info['active_constraints'] == ['mixed']
    predicted = np.array([0., 1., -2.]) + (opt.response.matrix @ step)[[1, 0, 2]]
    assert opt.constraints['mixed'].evaluate(predicted) == pytest.approx(3.75)
    opt.constraints['mixed'].active = False
    assert opt.compute_constrained_lstsq_step(action_results=[reading]) == pytest.approx([4., 0.])
    assert opt.get_knob_values() == {'a': 2., 'b': 3.}


@pytest.mark.parametrize('upper', [0., -1.])
def test_signed_nonlinear_limits_and_invalid_gradients(upper):
    line = xt.Line()
    line['q'] = 0.
    action = xt.Action(lambda: pytest.fail('Unexpected measurement'))
    row = action.target('x', value=2.)
    limit = Constraint.nonlinear(targets=row, function=lambda v: v[0], gradient=lambda v: [1.],
                                 upper=upper)
    opt = CorrectionOptimizer(line, dict(x=0.), settings=None, compute_metrics=lambda *_: {},
        goal=lambda *_: False, targets=[row], constraints=[limit],
        vary=[xt.Vary('q', weight=2.)])
    opt.set_response([[1.]])
    assert opt.compute_constrained_lstsq_step(action_results=[dict(x=0.)]) == pytest.approx([upper])
    opt.constraints[0].gradient = lambda v: [np.nan]
    with pytest.raises(ValueError, match='observable gradient'):
        opt.compute_constrained_lstsq_step(action_results=[dict(x=0.)])
    opt.constraints[0].function = lambda v: np.inf
    with pytest.raises(ValueError, match='finite scalar'):
        opt.compute_constrained_lstsq_step(action_results=[dict(x=0.)])
