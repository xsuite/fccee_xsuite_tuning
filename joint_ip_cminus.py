"""Phase-sensitive C- constraints on cached BPM RDTs (doc/rdt_cminus.tex)."""
import numpy as np


def coupling_and_gradient(components, tune_split):
    """BPM average and its gradient in the three real RDT combinations.

    For F=f1001 and G=f1010, F-G = x+i*y and F-conj(G) = x+i*z.
    At a zero factor the square root is nonsmooth. Use zero contribution
    to the search gradient there, retaining the exact value for the check.
    """
    x, y, z = components
    a = x*x + y*y
    b = x*x + z*z
    p = np.sqrt(a*b)
    den = 1 + 4*p
    local = 4*tune_split*np.sqrt(p)/den
    weight = local*(1-4*p)/(2*den*len(x))
    wa = np.divide(weight, a, out=np.zeros_like(weight), where=a > 0)
    wb = np.divide(weight, b, out=np.zeros_like(weight), where=b > 0)
    return float(np.mean(local)), np.array([x*(wa+wb), y*wa, z*wb])


class CouplingConstraint:
    """One fixed-offset BPM prediction around the last accepted Twiss."""

    def __init__(self, matrix, vector, rows, tune_split, limit):
        if not (np.isfinite(limit) and limit > 0 and np.isfinite(tune_split) and tune_split > 0):
            raise ValueError('Invalid C- limit or tune split')
        self.limit = limit
        self.tune_split = tune_split

        def combine(data):
            fr, fi, gr, gi = [scale*data[sl] for sl, scale in rows]
            return np.concatenate([fr-gr, fi-gi, fi+gi], axis=0)

        self.origin = combine(vector)
        self.response = combine(matrix)
        self._step = None

    def evaluate(self, step):
        # SLSQP calls fun and jac separately at the same point.
        if self._step is None or not np.array_equal(step, self._step):
            components = (self.origin + self.response @ step).reshape(3, -1)
            self._value, self._gradient = coupling_and_gradient(components, self.tune_split)
            self._step = step.copy()
        return self._value

    def remaining(self, step):
        return 1 - self.evaluate(step)/self.limit

    def jacobian(self, step):
        self.evaluate(step)
        return -(self._gradient.ravel() @ self.response)/self.limit


def phase_constraints(ev, matrix, vector):
    """Use the local tune split, keeping limits anchored at the waist."""
    remap = np.cumsum(ev.fit_rows) - 1
    result = {}
    for d, tw in [(0., ev.last_twiss), *ev.last_off.items()]:
        prefix = f'off_{d:+.4f}_' if d else ''
        limit = ev.settings.c_minus_tolerance
        if d:
            limit = max(limit, ev.settings.off_coupling_growth * ev.base_off[d].c_minus)
        rows = []
        for key in ('f1001', 'f1010'):
            for part in ('real', 'imag'):
                sl, scale = ev.slices[prefix + 'bpm_' + key + '_' + part]
                rows.append((remap[sl], scale))
        split = abs(tw.qx % 1 - tw.qy % 1)
        result[f'{d:+.4f}'] = CouplingConstraint(
            matrix, vector, rows, split, limit*(1-ev.fit.phase_margin))
    return result
