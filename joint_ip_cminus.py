"""Phase-sensitive C- constraints on cached BPM RDTs (doc/rdt_cminus.tex)."""
import numpy as np

from constraints import Constraint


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


class BPMCoupling:
    """Predict |C-| from unweighted Re F, Im F, Re G, Im G at the BPMs."""

    def __init__(self, twiss):
        self.update_tunes(twiss)

    def update_tunes(self, twiss):
        # Freeze this momentum's split throughout the solve and gain trials.
        self.tune_split = abs(twiss.qx % 1 - twiss.qy % 1)
        if not np.isfinite(self.tune_split) or self.tune_split <= 0:
            raise ValueError('Invalid C- tune split')
        self._values = None

    def __call__(self, values):
        if self._values is None or not np.array_equal(values, self._values):
            fr, fi, gr, gi = np.split(values, 4)
            components = (fr - gr, fi - gi, fi + gi)
            self._value, self._gradient = coupling_and_gradient(components, self.tune_split)
            self._values = values.copy()
        return self._value

    def gradient(self, values):
        self(values)
        dx, dy, dz = self._gradient
        return np.concatenate([dx, dy + dz, -dx, dz - dy])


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


def _phase_inputs(ev):
    """Map the four RDT blocks to the reduced response at each momentum."""
    if hasattr(ev, 'measurement'):
        remap = np.full(max(sl.stop for sl, _ in ev.slices.values()), -1)
        remap[ev.fit_rows] = np.arange(len(ev.fit_rows))
    else:
        remap = np.cumsum(ev.fit_rows) - 1
    for d, tw in [(0., ev.last_twiss), *ev.last_off.items()]:
        prefix = f'off_{d:+.4f}_' if d else ''
        limit = ev.settings.c_minus_tolerance
        if d:
            limit = max(limit, ev.settings.off_coupling_growth * ev.base_off[d].c_minus)
        rows = []
        for key in ('f1001', 'f1010'):
            for part in ('real', 'imag'):
                sl, scale = ev.slices[prefix + 'bpm_' + key + '_' + part]
                if np.any(remap[sl] < 0):
                    raise ValueError('Missing BPM RDT rows for C- prediction')
                if hasattr(ev, 'measurement'):
                    scale = ev.measurement.scales[remap[sl][0]]
                rows.append((remap[sl], scale))
        yield f'{d:+.4f}', tw, rows, limit*(1-ev.fit.phase_margin)


def phase_constraints(ev, matrix, vector):
    """Standalone predictions for callers working directly with cache arrays."""
    return {key: CouplingConstraint(matrix, vector, rows, abs(tw.qx % 1 - tw.qy % 1), limit)
            for key, tw, rows, limit in _phase_inputs(ev)}


def phase_target_constraints(ev, targets):
    """Reuse the skew objective rows with fixed waist-relative limits."""
    for key, tw, rows, limit in _phase_inputs(ev):
        model = BPMCoupling(tw)
        yield Constraint.from_callable(
            [targets[i] for block, _ in rows for i in block],
            function=model, gradient=model.gradient, upper=limit, tag=key)
