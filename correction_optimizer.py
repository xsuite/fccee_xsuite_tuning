"""Common interface for the independently defined corrections."""

from functools import partial, wraps

import numpy as np
from xtrack.match import OptimizeLine

from constraints import (CallablePrediction, Constraints,
                         constrained_step, response_targets, target_list)


def _unconstrained(method):
    @wraps(method)
    def checked(self, *args, **kwargs):
        if self.constraints:
            # Even with all limits disabled the extra rows are not objectives.
            raise NotImplementedError(
                f'{method.__name__} cannot handle a constrained optimizer. '
                'Use compute_constrained_lstsq_step() instead.')
        return method(self, *args, **kwargs)
    return checked


class CorrectionOptimizer(OptimizeLine):
    """An ordinary line optimizer with correction metrics and stopping goals.

    Builders supply ordinary functions from their correction modules. Each
    function receives this optimizer as its first argument; callers only supply
    action results and any reporting options. Diagnostics never run actions.
    The workflow owns evaluation, sequencing and whole-machine rollback.
    """

    def __init__(self, line, reference_twiss, *, settings, compute_metrics, goal,
                 print_metrics=None, constraints=(),
                 action_results=None, **kwargs):
        constraints = tuple(constraints)
        self.constraints = Constraints()
        if constraints:
            objectives = target_list(kwargs['targets'])
            rows = response_targets(objectives, constraints)
            targets = list(rows)
            # Xdeps evaluates a numeric residual for every response row. A
            # constraint-only observable needs no user-supplied goal.
            for i in range(len(objectives), len(targets)):
                if targets[i].value is None:
                    targets[i] = targets[i].copy()
                    targets[i].value = 0.
            kwargs['targets'] = targets
        if action_results is None:
            action_results = [reference_twiss]
        super().__init__(line=line, action_results=action_results,
                         assert_within_tol=False, show_call_counter=False, **kwargs)
        # The initial evaluation already has the full row count, including vectors.
        n_rows = self._err.last_res_values.size
        if constraints:
            # Constraint.bind uses target positions as numerical row indices.
            if n_rows != len(self.targets):
                raise ValueError('Constrained corrections require one row per target')
            self.n_objectives = len(objectives)
            positions = {target: i for i, target in enumerate(rows)}
            self.constraints = Constraints(c.bind(positions, self.targets) for c in constraints)
        else:
            self.n_objectives = n_rows
        self.reference = reference_twiss
        self.settings = settings
        self.compute_metrics = partial(compute_metrics, self)
        self.goal = partial(goal, self)
        if print_metrics is not None:
            self.print_metrics = partial(print_metrics, self)

    def set_scaled_response(self, matrix, rows, scales):
        """Convert normalized probe derivatives into physical units in optimizer order."""
        if matrix.shape != (len(rows), len(self.vary)):
            raise ValueError(f'Incompatible {self.name} response shape')
        positions = {row.tag: i for i, row in enumerate(rows)}
        order = np.array([positions[t.tag] for t in self.targets])
        physical = matrix[order]
        physical *= scales[order, None]
        physical /= [v.weight for v in self.vary]
        self.set_response(physical)
        self._response_order = order

    def response_values(self, measured):
        """Return the physical readings in the same order as the bound response matrix."""
        return measured.value[self._response_order]

    @_unconstrained
    def correction_direction(self, measured, *, knob_regularization_weight=0.,
                             knob_regularization_target=None, knob_values=None):
        """Propose physical increments at the supplied or current knob values."""
        return self.compute_lstsq_step(
            action_results=[measured],
            knob_values=knob_values,
            knob_regularization_weight=knob_regularization_weight,
            knob_regularization_target=knob_regularization_target)

    # These inherited methods would treat all response rows as objectives.
    solve = _unconstrained(OptimizeLine.solve)
    solve_homotopy = _unconstrained(OptimizeLine.solve_homotopy)
    step = _unconstrained(OptimizeLine.step)
    compute_lstsq_step = _unconstrained(OptimizeLine.compute_lstsq_step)
    run_jacobian = _unconstrained(OptimizeLine.run_jacobian)
    run_ls_trf = _unconstrained(OptimizeLine.run_ls_trf)
    run_ls_dogbox = _unconstrained(OptimizeLine.run_ls_dogbox)
    run_l_bfgs_b = _unconstrained(OptimizeLine.run_l_bfgs_b)
    run_bfgs = _unconstrained(OptimizeLine.run_bfgs)
    run_nelder_mead = _unconstrained(OptimizeLine.run_nelder_mead)
    run_simplex = _unconstrained(OptimizeLine.run_simplex)
    run_direct = _unconstrained(OptimizeLine.run_direct)
    clone = _unconstrained(OptimizeLine.clone)

    @_unconstrained
    def run_lstsq(self, *args, tag_outcome=False, **kwargs):
        """Apply a correction without evaluating or tagging its outcome by default."""
        return super().run_lstsq(*args, tag_outcome=tag_outcome, **kwargs)

    def _read_snapshot(self, action_results, *, knob_values=None):
        if action_results is None:
            raise ValueError('Supply action_results for the measured point')
        residual = self._err(return_scalar=False, zero_if_met=False,
                             action_results=action_results, knob_values=knob_values)
        values = self._err.last_res_values
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(residual)):
            raise ValueError('Nonfinite measurement or residual')
        return values, residual

    def weighted_residual(self, measured, *, knob_values=None):
        """Return the objective rows for a retained measurement without rerunning feedback."""
        _, residual = self._read_snapshot([measured], knob_values=knob_values)
        return residual[:self.n_objectives]

    def _knobs_and_offset(self, knob_values, weight, target):
        """Return physical knobs and their scaled offsets in active Vary order."""
        if not np.isfinite(weight) or weight < 0:
            raise ValueError('Expected finite nonnegative knob_regularization_weight')

        def in_vary_order(values):
            if isinstance(values, dict):
                try:
                    values = [values[v.name] for v in self.vary]
                except KeyError as exc:
                    raise ValueError(f'Missing knob value for {exc}') from exc
            return np.asarray(values, dtype=float)

        knobs = in_vary_order(self._extract_knob_values() if knob_values is None else knob_values)
        if knobs.shape != (len(self.vary),) or not np.isfinite(knobs).all():
            raise ValueError('Expected finite knob values in full vary order')
        active = self._err.mask_input
        if not weight or target is None:
            return knobs, np.zeros(active.sum())
        reference = in_vary_order(target)
        if reference.shape not in ((), knobs.shape) or not np.all(np.isfinite(reference)):
            raise ValueError('Expected a finite scalar or reference in full vary order')
        return knobs, self._err._knobs_to_x(knobs - reference)[active]

    def objective(self, measured, *, knob_values=None, knob_regularization_weight=0.,
                  knob_regularization_target=None, return_residual=False):
        """Score a measurement without re-running actions or changing the line.

        Sum the squared weighted target residuals, excluding constraint-only rows.
        An explicit reference adds the squared penalty on active knob offsets
        divided by Vary weights. With no reference the supplied point is the
        origin of the next step, so its knob penalty is zero.
        """
        knobs, offset = self._knobs_and_offset(
            knob_values, knob_regularization_weight, knob_regularization_target)
        residual = self.weighted_residual(measured, knob_values=knobs)
        cost = self._cost(residual, offset, knob_regularization_weight)
        return (cost, residual) if return_residual else cost

    @staticmethod
    def _cost(residual, offset, weight):
        return float(residual @ residual + weight**2 * (offset @ offset))

    def max_scaled_step(self, dk):
        """Largest absolute knob increment in units of its Vary weight."""
        return float(np.max(np.abs(self._err._knobs_to_x(dk))))

    def predicted_objective(self, measured, dk, *, knob_values=None,
                            knob_regularization_weight=0., knob_regularization_target=None,
                            return_change=False):
        """Score a physical increment using the fixed response at a saved reading.

        With no regularization target, penalize the increment from this reading.
        Only active knobs and objective rows contribute. Request the change
        directly to resolve small improvements near a solver boundary.
        """
        if self.response is None:
            raise ValueError('Prediction requires a fixed response')
        weight = knob_regularization_weight
        knobs, offset = self._knobs_and_offset(knob_values, weight, knob_regularization_target)
        dk = np.asarray(dk, float)
        if dk.shape != knobs.shape or not np.isfinite(dk).all():
            raise ValueError('Expected finite increments in full vary order')
        active = self._err.mask_input
        if np.any(dk[~active]):
            raise ValueError('Inactive knobs must have zero increments')
        residual = self.weighted_residual(measured, knob_values=knobs)
        step = self._err._knobs_to_x(dk)
        jacobian = self._err.get_jacobian(self._err._knobs_to_x(knobs))
        delta = jacobian[:self.n_objectives] @ step
        delta[~self._err.mask_output[:self.n_objectives]] = 0.
        step = step[active]
        if return_change:
            return float(delta @ (2 * residual + delta) + weight**2 * (step @ (2 * offset + step)))
        return self._cost(residual + delta, offset + step, weight)

    def compute_constrained_lstsq_step(self, *, action_results,
            knob_regularization_weight=0., knob_regularization_target=None,
            max_scaled_step=np.inf, return_info=False, knob_values=None):
        """Propose physical increments without running actions or changing knobs.

        Response rows are objective targets followed by constraint-only targets
        in first-use order. Target activation affects only the objective.
        Supply knob_values in full Vary order to replay an earlier acquisition.
        With return_info=True the caller receives (step, solver) and must check
        solver['success']. Otherwise an unsuccessful solve raises RuntimeError.
        """
        if self.response is None:
            raise ValueError('Constrained steps require a fixed response')
        ridge = knob_regularization_weight
        if not max_scaled_step > 0:
            raise ValueError('Expected a positive step bound')
        knobs, total = self._knobs_and_offset(knob_values, ridge, knob_regularization_target)
        vector, residual = self._read_snapshot(action_results, knob_values=knobs)
        fit = self._err.mask_output
        fit[self.n_objectives:] = False
        inputs = self._err.mask_input
        if not inputs.any() or not fit.any():
            raise ValueError('Need an active knob and objective')

        bounds = []
        for v, current in zip(self.vary, knobs, strict=True):
            if not v.active:
                continue
            step = max_scaled_step
            if v.max_step is not None:
                step = min(step, v.max_step / v.weight)
            lo, hi = -step, step
            if v.limits is not None:
                lower, upper = v.limits
                if lower is not None:
                    lo = max(lo, (lower - current) / v.weight)
                if upper is not None:
                    hi = min(hi, (upper - current) / v.weight)
            bounds.append((lo, hi))

        # Xdeps supplies W R S and W(y - target). Constraints use y and R S.
        matrix = self._err.get_jacobian(self._err._knobs_to_x(knobs), f0=residual)
        if not inputs.all():
            matrix = matrix[:, inputs]
        weights = np.array([t.weight for t in self.targets])
        groups, nonlinear = [], {}
        for i, constraint in enumerate(self.constraints):
            if not constraint.active:
                continue
            if constraint.kind == 'callable':
                key = constraint.tag or str(i)
                if key in nonlinear:
                    raise ValueError(f'Duplicate callable constraint tag {key!r}')
                nonlinear[key] = CallablePrediction(constraint, vector, matrix, weights)
            else:
                groups.extend(constraint.groups())
        step, solver = constrained_step(
            matrix, residual, total, vector, groups, ridge=ridge,
            fit=None if fit.all() else fit, bounds=bounds, row_weights=weights,
            nonlinear=nonlinear)
        if not solver['success'] and not return_info:
            reason = solver.get('rejected', solver['message'])
            raise RuntimeError(f"Constrained least squares failed: {reason}")
        scaled = np.zeros_like(knobs)
        scaled[inputs] = step
        direction = self._err._x_to_knobs(scaled)
        return (direction, solver) if return_info else direction

    def print_metrics(self, tw, *, log=print):
        log(f'{self.name}:', self.compute_metrics(tw))
