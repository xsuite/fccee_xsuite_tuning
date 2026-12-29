"""Observable limits and a constrained least-squares step on a fixed response."""

from copy import copy

import numpy as np
from scipy.optimize import minimize
from xdeps import Target, TargetList, refs


# Tolerance on the normalized inequality, shared by the solver and predictions.
FEASIBILITY_TOL = 1e-6


def target_list(targets):
    """Flatten target sets before OptimizeLine makes its own copies."""
    if isinstance(targets, (Target, TargetList)):
        targets = [targets]
    if isinstance(targets, dict):
        targets = targets.values()
    return [row for item in targets
            for row in (item.targets if isinstance(item, TargetList) else [item])]


def response_targets(objectives, constraints):
    """Objective rows followed by distinct constraint-only readings in first-use order."""
    rows = dict.fromkeys(objectives)
    if len(rows) != len(objectives):
        raise ValueError('Repeated objective target instance')
    for constraint in constraints:
        rows.update(dict.fromkeys(constraint.targets))
    return list(rows)


class Constraint:
    """Limits in observable units, independent of objective weights and activation.

    Reuse the same Target instance in the objective and any constraints on that
    observable. Each target contributes its components once, in reading order.
    """

    def __init__(self, kind, targets, center, limit, *, tag='', active=True):
        self.kind = kind
        self.targets = tuple(target_list(targets))
        if not self.targets:
            raise ValueError('A constraint needs at least one target')
        # Target lengths are known only after the first action result.
        self.center = np.atleast_1d(np.array(center, dtype=float))
        if kind == 'bounds':
            self.limit = np.atleast_1d(np.array(limit, dtype=float))
        elif kind in ('norm', 'rms', 'nonlinear', 'component_norm'):
            self.limit = float(limit)
        else:
            raise ValueError(f'Unknown constraint kind {kind}')
        if not np.all(np.isfinite(self.center)) or not np.all(np.isfinite(self.limit)):
            raise ValueError('Constraint centers and limits must be finite')
        if kind != 'nonlinear' and np.any(np.asarray(self.limit) <= 0):
            raise ValueError('Constraint radii must be positive')
        self.tag = tag
        self.active = active

    @classmethod
    def bounds(cls, targets, *, lower, upper, **kwargs):
        """Apply a separate two-sided bound to each scalar observable."""
        lo, hi = np.asarray(lower, float), np.asarray(upper, float)
        return cls('bounds', targets, (hi + lo)/2, (hi - lo)/2, **kwargs)

    @classmethod
    def norm(cls, targets, *, limit, center=0., per_component=False, **kwargs):
        """Bound one norm, or one norm per location across equal-length targets.

        For example, [real, imag] with per_component=True bounds the complex
        magnitude at each IP independently.
        """
        return cls('component_norm' if per_component else 'norm', targets, center, limit, **kwargs)

    @classmethod
    def rms(cls, targets, *, limit, center=0., **kwargs):
        return cls('rms', targets, center, limit, **kwargs)

    @classmethod
    def nonlinear(cls, targets, *, function, gradient, upper, **kwargs):
        """Require function(values) <= upper on the predicted observables.

        Both callbacks receive a flat, unweighted array in the declared target
        order. The function returns a scalar. Its gradient returns the partial
        derivatives with respect to those observables in the same order.
        The optimizer applies the chain rule to get scaled knob derivatives.
        """
        if not callable(function) or not callable(gradient):
            raise TypeError('Expected callable function and gradient')
        constraint = cls('nonlinear', targets, 0., upper, **kwargs)
        constraint.function = function
        constraint.gradient = gradient
        return constraint

    @property
    def normalization(self):
        return abs(self.limit) or 1.

    def evaluate(self, values):
        value = self.function(values)
        if not np.isscalar(value) or not np.isfinite(value):
            raise ValueError(f'Expected a finite scalar for constraint {self.tag!r}')
        return float(value)

    def bind(self, positions, targets, starts):
        """Attach the optimizer copies and their numerical rows in constraint order."""
        bound = copy(self)
        ids = [positions[t] for t in self.targets]
        bound.targets = tuple(targets[i] for i in ids)
        rows = [np.arange(starts[i], starts[i+1]) for i in ids]
        if self.kind == 'component_norm' and any(len(r) != len(rows[0]) for r in rows):
            raise ValueError('Per-component norms require equal-length targets')
        bound.indices = np.concatenate(rows)
        bound.center = np.broadcast_to(self.center, bound.indices.shape).copy()
        if self.kind == 'bounds':
            bound.limit = np.broadcast_to(self.limit, bound.indices.shape).copy()
        if any(t.optimize_log or (not refs.is_ref(t.value) and hasattr(t.value, 'auxtarget'))
               for t in bound.targets):
            raise ValueError('Constraints require direct observable rows')
        return bound

    def groups(self):
        """Represent each inequality as a Euclidean ball in observable units."""
        if self.kind == 'nonlinear':
            raise TypeError('A nonlinear constraint cannot be split into norm bounds')
        if self.kind == 'bounds':
            for i, radius in enumerate(self.limit):
                yield dict(indices=self.indices[i:i+1], center=self.center[i:i+1], radius=radius)
        elif self.kind == 'component_norm':
            indices = self.indices.reshape(len(self.targets), -1)
            for rows, center in zip(indices.T, self.center.reshape(indices.shape).T):
                yield dict(indices=rows, center=center, radius=self.limit)
        else:
            radius = self.limit
            if self.kind == 'rms':
                radius *= np.sqrt(len(self.indices))
            yield dict(indices=self.indices, center=self.center, radius=radius)


class NonlinearPrediction:
    """One nonlinear constraint at a fixed measurement and scaled response."""

    def __init__(self, constraint, vector, matrix, row_weights):
        self.constraint = constraint
        self.limit = constraint.limit
        self.origin = vector[constraint.indices]
        self.response = matrix[constraint.indices]
        self.response /= row_weights[constraint.indices, None]
        self._step = None

    def values(self, step):
        # SLSQP asks for value and gradient separately at the same point.
        if self._step is None or not np.array_equal(step, self._step):
            self._values = self.origin + self.response @ step
            self._step = step.copy()
        return self._values

    def remaining(self, step):
        value = self.constraint.evaluate(self.values(step))
        # Keep the original 1 - value/limit convention for positive limits.
        return np.sign(self.limit) - value / self.constraint.normalization

    def jacobian(self, step):
        values = self.values(step)
        grad = np.asarray(self.constraint.gradient(values), dtype=float)
        if grad.shape != values.shape or not np.all(np.isfinite(grad)):
            raise ValueError(f'Invalid observable gradient for constraint {self.constraint.tag!r}')
        return -(grad @ self.response) / self.constraint.normalization


class Constraints(tuple):
    """Ordered constraints with optional lookup by unique tag."""

    def __getitem__(self, key):
        if isinstance(key, str):
            matches = [c for c in self if c.tag == key]
            if len(matches) != 1:
                raise KeyError(f'Expected one constraint tagged {key!r}, found {len(matches)}')
            return matches[0]
        return super().__getitem__(key)


def constrained_step(matrix, residual, total, vector, groups, *, ridge, fit, bounds,
                     row_weights, nonlinear):
    """Minimize the weighted linear prediction with physical constraint limits."""
    objective_matrix = matrix if fit is None else matrix[fit]
    objective_residual = residual if fit is None else residual[fit]
    hessian = objective_matrix.T @ objective_matrix + ridge**2 * np.eye(matrix.shape[1])
    gradient = objective_matrix.T @ objective_residual + ridge**2 * total
    scale = max(1., float(np.linalg.norm(gradient)))
    constraints = []
    for group in groups:
        indices, radius = group['indices'], group['radius']
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('Constraint radii must be finite and positive')
        divisor = radius * row_weights[indices, None]
        a = matrix[indices] / divisor
        b = (vector[indices] - group['center']) / radius
        q, c, b2 = a.T @ a, a.T @ b, float(b @ b)
        # The squared norm is smooth at zero. Only knob-sized arrays enter SLSQP.
        constraints.append(dict(type='ineq',
            fun=lambda x, q=q, c=c, b2=b2: 1 - b2 - 2*c@x - x@q@x,
            jac=lambda x, q=q, c=c: -2*(q@x + c)))

    start = np.zeros(matrix.shape[1])
    # Start with the quadratic constraints. A warm start for one violated
    # bound can move another outside its limit, so check every inactive bound.
    active = {}
    iterations = 0
    while True:
        result = minimize(lambda x: (.5*x@hessian@x + gradient@x)/scale, start,
            jac=lambda x: (hessian@x + gradient)/scale, method='SLSQP',
            constraints=constraints, bounds=bounds, options=dict(maxiter=1000, ftol=1e-10))
        iterations += int(result.get('nit', 0))
        x = result.x
        if not np.all(np.isfinite(x)):
            break
        new = {key: c for key, c in nonlinear.items()
               if key not in active and c.remaining(x) < -1e-7}
        if not new:
            break
        active.update(new)
        constraints.extend(dict(type='ineq', fun=c.remaining, jac=c.jacobian)
                           for c in new.values())
        start = x

    lower, upper = np.asarray(bounds).T
    feasible = (np.all(np.isfinite(x)) and np.all(x >= lower - 1e-7)
                and np.all(x <= upper + 1e-7)
                and all(float(c['fun'](x)) >= -FEASIBILITY_TOL for c in constraints))
    info = dict(success=bool(result.success and feasible),
                message=str(result.message), iterations=iterations)
    if nonlinear:
        info['active_constraints'] = list(active)
        info['predicted_limits'] = {key: c.limit for key, c in nonlinear.items()}
        if not np.all(np.isfinite(x)) or not all(
                c.remaining(x) >= -FEASIBILITY_TOL for c in nonlinear.values()):
            info.update(success=False, rejected='Nonlinear constraints')
    return x, info
