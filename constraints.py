"""Observable limits and a constrained least-squares step on a fixed response."""

from copy import copy

import numpy as np
from scipy.optimize import minimize
from xdeps import Target, TargetList, refs


# Tolerance on 1 - (distance/radius)**2, shared by the solver and predictions.
FEASIBILITY_TOL = 1e-6


def target_list(targets):
    """Flatten target sets before OptimizeLine makes its own copies."""
    if isinstance(targets, (Target, TargetList)):
        targets = [targets]
    if isinstance(targets, dict):
        targets = targets.values()
    return [row for item in targets
            for row in (item.targets if isinstance(item, TargetList) else [item])]


class Constraint:
    """Limits in observable units, independent of objective weights and activation.

    Reuse the same Target instance in the objective and any constraints on that
    observable. Each distinct instance contributes one response row.
    """

    def __init__(self, kind, targets, center, limit, *, tag='', active=True):
        self.kind = kind
        self.targets = tuple(target_list(targets))
        if not self.targets:
            raise ValueError('A constraint needs at least one target')
        size = len(self.targets)
        self.center = np.broadcast_to(np.asarray(center, float), (size,)).copy()
        if kind == 'bounds':
            self.limit = np.broadcast_to(np.asarray(limit, float), (size,)).copy()
        elif kind in ('norm', 'rms'):
            self.limit = float(limit)
        else:
            raise ValueError(f'Unknown constraint kind {kind}')
        if not np.all(np.isfinite(self.center)) or not np.all(np.isfinite(self.limit)):
            raise ValueError('Constraint centers and limits must be finite')
        if np.any(np.asarray(self.limit) <= 0):
            raise ValueError('Constraint radii must be positive')
        self.tag = tag
        self.active = active

    @classmethod
    def bounds(cls, targets, *, lower, upper, **kwargs):
        """Apply a separate two-sided bound to each scalar observable."""
        lo, hi = np.asarray(lower, float), np.asarray(upper, float)
        return cls('bounds', targets, (hi + lo)/2, (hi - lo)/2, **kwargs)

    @classmethod
    def norm(cls, targets, *, limit, center=0., **kwargs):
        return cls('norm', targets, center, limit, **kwargs)

    @classmethod
    def rms(cls, targets, *, limit, center=0., **kwargs):
        return cls('rms', targets, center, limit, **kwargs)

    def bind(self, positions, targets):
        """Attach a copy to the optimizer's rows, preserving the user's order."""
        bound = copy(self)
        bound.indices = np.array([positions[t] for t in self.targets])
        bound.targets = tuple(targets[int(i)] for i in bound.indices)
        if any(t.optimize_log or (not refs.is_ref(t.value) and hasattr(t.value, 'auxtarget'))
               for t in bound.targets):
            raise ValueError('Constraints require direct observable rows')
        return bound

    def groups(self):
        """Represent each inequality as a Euclidean ball in observable units."""
        if self.kind == 'bounds':
            for i, radius in enumerate(self.limit):
                yield dict(indices=self.indices[i:i+1], center=self.center[i:i+1], radius=radius)
        else:
            radius = self.limit
            if self.kind == 'rms':
                radius *= np.sqrt(len(self.targets))
            yield dict(indices=self.indices, center=self.center, radius=radius)

    def status(self, values):
        """Yield distance from center and allowed distance for each inequality."""
        for group in self.groups():
            distance = np.linalg.norm(values[group['indices']] - group['center'])
            radius = group['radius']
            factor = np.sqrt(len(self.targets)) if self.kind == 'rms' else 1.
            yield distance/factor, radius/factor


class Constraints(tuple):
    """Ordered constraints with optional lookup by unique tag."""

    def __getitem__(self, key):
        if isinstance(key, str):
            matches = [c for c in self if c.tag == key]
            if len(matches) != 1:
                raise KeyError(f'Expected one constraint tagged {key!r}, found {len(matches)}')
            return matches[0]
        return super().__getitem__(key)


def constrained_step(matrix, residual, total, vector, groups, ridge=.03, bound=20., *,
                     fit=None, extra_constraints=(), start=None, bounds=None, row_weights=None):
    """Solve for a scaled increment using only a linear prediction.

    Matrix and residual carry the objective weights. The constraint centers,
    radii and current vector share unweighted units. Legacy normalized inputs
    have unit row weights. SLSQP never evaluates the machine.
    """
    objective_matrix = matrix if fit is None else matrix[fit]
    objective_residual = residual if fit is None else residual[fit]
    hessian = objective_matrix.T @ objective_matrix + ridge**2 * np.eye(matrix.shape[1])
    gradient = objective_matrix.T @ objective_residual + ridge**2 * total
    scale = max(1., float(np.linalg.norm(gradient)))
    constraints = list(extra_constraints)
    for group in groups:
        indices, radius = group['indices'], group['radius']
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('Constraint radii must be finite and positive')
        divisor = radius if row_weights is None else radius * row_weights[indices, None]
        a = matrix[indices] / divisor
        b = (vector[indices] - group['center']) / radius
        q, c, b2 = a.T @ a, a.T @ b, float(b @ b)
        # The squared norm is smooth at zero. Only knob-sized arrays enter SLSQP.
        constraints.append(dict(type='ineq',
            fun=lambda x, q=q, c=c, b2=b2: 1 - b2 - 2*c@x - x@q@x,
            jac=lambda x, q=q, c=c: -2*(q@x + c)))

    if bounds is None:
        bounds = [(-bound, bound)] * matrix.shape[1]
    if start is None:
        start = np.zeros(matrix.shape[1])
    result = minimize(lambda x: (.5*x@hessian@x + gradient@x)/scale, start,
        jac=lambda x: (hessian@x + gradient)/scale, method='SLSQP',
        constraints=constraints, bounds=bounds, options=dict(maxiter=1000, ftol=1e-10))
    x = result.x
    lower, upper = np.asarray(bounds).T
    feasible = (np.all(np.isfinite(x)) and np.all(x >= lower - 1e-7)
                and np.all(x <= upper + 1e-7)
                and all(float(c['fun'](x)) >= -FEASIBILITY_TOL for c in constraints))
    return x, dict(success=bool(result.success and feasible),
                   message=str(result.message), iterations=int(result.get('nit', 0)))
