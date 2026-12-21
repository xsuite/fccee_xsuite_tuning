"""Experimental joint IP skew correction starting at the waist checkpoint.

The nominal chromatic cache already contains the on-momentum rows. Changing
targets or constraints here does not change the observables or their derivatives.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from corr_ip import Feedback
from ip_joint_correction import JointEvaluation, constrained_step
from ip_response_cache import solve


@dataclass(frozen=True)
class JointFitSettings:
    max_iterations: int = 6
    gains: tuple = (1., .5, .25)
    step_limit: float = 20.
    # Leave room for model errors at the active IP skew constraints.
    skew_margin: float = .15
    off_coupling_margin: float = 0.
    # None retains the two cached global C- rows as the proposal constraint.
    bpm_coupling_margin: float | None = None
    minimum_relative_improvement: float = .001
    dy_limit_m: float = .003
    retry_tunes: bool = False
    check_after_tune: bool = False
    joint_repair: bool = False

    def __post_init__(self):
        if self.retry_tunes and self.check_after_tune:
            raise ValueError('Select only one feedback experiment')
        if (self.max_iterations < 1 or not self.gains
                or not all(0 < g <= 1 for g in self.gains)
                or not 0 <= self.skew_margin < 1 or self.step_limit <= 0
                or not 0 <= self.off_coupling_margin < 1
                or (self.bpm_coupling_margin is not None and not 0 <= self.bpm_coupling_margin < 1)
                or self.minimum_relative_improvement < 0 or self.dy_limit_m <= 0):
            raise ValueError('Invalid joint fit settings')


class JointOrbitTuneFeedback(Feedback):
    """Stop correcting orbit once the joint feedback requirements are met.

    Re-anchoring the relative orbit threshold to a few picometres on each
    tune iteration can undo the tune correction. Keep the first orbit solve
    and check both quantities on one 6D Twiss after every tune change.
    """

    # Absolute tune drift per plane from the incoming radiating 6D Twiss.
    tune_tolerance = 1e-6
    orbit_tolerance_m = 1e-9

    def both(self):
        rows = []
        orbit = self.orbit()
        tw = self.model.twiss()
        for iteration in range(6):
            if iteration:
                errors = self.errors(tw)
                if not np.isfinite([*errors.values(), tw.qx, tw.qy]).all():
                    raise ValueError('Nonfinite orbit or tune residual')
                if max(errors.values()) > self.orbit_tolerance_m:
                    orbit = self.orbit()
                    tw = self.model.twiss()
                else:
                    orbit = dict(before=errors, iterations=0, skipped=True,
                                 threshold={p: self.orbit_tolerance_m for p in errors})
            orbit['after'] = self.errors(tw)
            residual = np.array([tw.qx - self.base.qx, tw.qy - self.base.qy])
            if not np.isfinite([*orbit['after'].values(), *residual]).all():
                raise ValueError('Nonfinite orbit or tune residual')
            rows.append(dict(orbit=orbit, tune_error=residual.tolist()))
            tune_error = max(abs(residual))
            orbit_error = max(orbit['after'].values())
            if tune_error <= self.tune_tolerance and orbit_error <= self.orbit_tolerance_m:
                return tw, rows
            if iteration == 5:
                raise RuntimeError(f'Inner correction failed: orbit RMS={orbit_error:g}, '
                                   f'tune error={tune_error:g}')
            values = np.asarray(self.line.get(self.tune_knobs))
            self.line.set(self.tune_knobs, values - np.linalg.solve(self.tune_jac, residual))
            tw = self.model.twiss()


class RetryTuneFeedback(Feedback):
    """One continuation from the last tune trims, with unchanged tolerances."""

    def both(self):
        tw, rows = super().both()
        if max(abs(x) for x in rows[-1]['tune_error']) > 1e-7:
            tw, extra = super().both()
            rows.extend(extra)
        return tw, rows


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


class JointSkewEvaluation(JointEvaluation):
    """Use identical cached rows for the first IP fit and later refinement."""

    def __init__(self, model, feedback, settings, clean_off, fit):
        super().__init__(model, feedback, settings)
        self.fit = fit
        self.clean_off = clean_off
        obs = model.obs
        # The nominal skew derivative of beta is nearly zero. Check actual
        # beta error against the reference at every trial instead of limiting
        # the distance travelled from potentially poor entrance optics.
        self.beta_limits = {}
        for d, tw in self.base_off.items():
            for key in ('betx', 'bety'):
                clean = clean_off[d][key][obs]
                sl, scale = self.slices[f'off_{d:+.4f}_log_{key}']
                self.target[sl] = np.log(clean) / scale
                self.beta_limits[d, key] = (rms(tw[key][obs] / clean - 1.)
                                            + settings.off_beta_rms_tolerance)
        self.constraints = [g for g in self.constraints if not (
            g['name'].startswith('off_') and '_log_bet' in g['name'])]
        sl, scale = self.slices['bpm_dy']
        self.constraints.append(dict(name='bpm_dy', indices=np.arange(sl.start, sl.stop),
            center=np.zeros(len(obs)), radius=fit.dy_limit_m * model.norm / scale))
        self.last_twiss = self.baseline
        self.last_off = self.base_off
        self.last_vector = np.concatenate([v / scale for _, v, scale in self.layout])

    def evaluate(self):
        if not isinstance(self.feedback, JointOrbitTuneFeedback):
            return super().evaluate()
        # The joint feedback enforces both limits on the same Twiss. The
        # original Evaluation enforces the tighter response-generation limit.
        tw, rows = self.feedback.both()
        self.last_twiss = tw
        self.last_feedback = dict(rows[-1], tune_iterations=len(rows) - 1)
        self.last_off = self.off_twiss(tw)
        self.last_vector = np.concatenate([v / s for _, v, s in self.blocks(tw, self.last_off)])
        return self.last_vector

    def metrics(self):
        result = super().metrics()
        m = self.model
        result['dy_rms_m'] = rms(self.last_twiss.dy[m.obs])
        for d, tw in self.last_off.items():
            row = result['off_momentum'][f'{d:+.4f}']
            row.update(qx=float(tw.qx), qy=float(tw.qy),
                       max_ip_f1010=float(max(abs(tw.f1010[m.ii]))),
                       beta_error_rms={k: rms(tw[k][m.obs] / self.clean_off[d][k][m.obs] - 1.)
                                       for k in ('betx', 'bety')})
        return result

    def acceptance(self):
        metrics = self.metrics()
        failures = self.settings.acceptance_failures(metrics)
        if not metrics['dy_rms_m'] <= self.fit.dy_limit_m:
            failures.append('On-momentum BPM Dy')
        for d, base in self.base_off.items():
            row = metrics['off_momentum'][f'{d:+.4f}']
            if not row['c_minus'] <= max(self.settings.c_minus_tolerance,
                                         self.settings.off_coupling_growth * base.c_minus):
                failures.append(f'Off-momentum C- {d:+.4f}')
            for k, err in row['beta_error_rms'].items():
                if not err <= self.beta_limits[d, k]:
                    failures.append(f'Off-momentum {k} error {d:+.4f}')
        return failures

    def validate(self):
        if not np.isfinite(self.last_vector).all():
            raise ValueError('Nonfinite optics or coupling')
        # Discontinuous mode assignment has produced implausible tunes on
        # some full-radiation maps. Never score such a trial as an improvement.
        for d, tw in self.last_off.items():
            ref = self.clean_off[d]
            if not all(abs(tw[k] - ref[k]) < .5 for k in ('qx', 'qy')):
                raise ValueError(f'Inconsistent off-momentum modes at {d:+.4f}')


def proposal_constraints(ev, vector):
    """Estimate C- from the distributed coupling response for one step.

    The phase of the cached complex C- is local, while its magnitude is a
    ring average. Use both complex BPM RDTs and calibrate their combined
    norm to the current C- at each accepted iterate. This is a prediction
    only. Keep the true C- constraint for feasibility and acceptance.
    """
    margin = ev.fit.bpm_coupling_margin
    if margin is None:
        return ev.constraints
    blocks = []
    for name in ('f1001', 'f1010'):
        for part in ('real', 'imag'):
            sl, _ = ev.slices[f'bpm_{name}_{part}']
            blocks.append(np.arange(sl.start, sl.stop))
    indices = np.concatenate(blocks)
    # The four BPM blocks share a common scale, which cancels in the ratio.
    norm = np.linalg.norm(vector[indices])
    c_minus = ev.last_twiss.c_minus
    if c_minus <= 1e-12 or norm <= 1e-12:
        return ev.constraints
    radius = norm * ((1 - margin) * ev.settings.c_minus_tolerance / c_minus)
    groups = [g for g in ev.constraints if g['name'] != 'global_cminus']
    groups.append(dict(name='bpm_coupling', indices=indices, c_minus_per_norm=c_minus / norm,
                       center=np.zeros(len(indices)), radius=radius))
    return groups


def propose(response, vector, target, total, groups, fit):
    """Solve for the endpoint, scaling long repairs to a bounded step."""
    guarded = []
    for group in groups:
        name = group['name']
        margin = 0.
        if name in ('ip_dy', 'f1001', 'f1010', 'global_cminus'):
            margin = fit.skew_margin
        elif name.startswith('off_') and name.endswith('_cminus'):
            margin = fit.off_coupling_margin
        guarded.append(dict(group, radius=group['radius'] * (1 - margin)))
    residual = vector - target
    step, info = constrained_step(response['matrix'], residual, total, vector,
                                  guarded, bound=fit.step_limit)
    if not info['success']:
        # SLSQP sometimes stops on a boundary with a line-search warning.
        # Retain a verified feasible descent direction as a trial only.
        delta = response['matrix'] @ step
        endpoint = vector + delta
        feasible = (np.all(np.isfinite(endpoint)) and max(abs(step)) <= fit.step_limit
                    and all(np.linalg.norm(endpoint[g['indices']] - g['center'])
                            <= g['radius'] * (1 + 1e-7) for g in guarded))
        change = (delta @ (2 * residual + delta) + .03**2 * step @ (2 * total + step))
        if feasible and change < 0:
            info['fallback'] = 'feasible descent'
            return step, info
        # The initial machine may be too far from the feasible set for
        # a single bounded step. Keep all momentum rows in the repair.
        step = solve(response, residual, total)
        step *= min(1., fit.step_limit / max(1e-20, max(abs(step))))
        info['fallback'] = 'cached ridge'
    return step, info


def improves(old_failures, failures, old_violation, violation, cost, trial_cost,
             *, joint_repair=False):
    """Never leave feasibility. Until then require progress in physical limits."""
    if not np.isfinite(trial_cost):
        return False
    if not failures:
        return bool(old_failures) or trial_cost < cost
    def names(items):
        return {s.split('=')[0] for s in items}

    # During repair, treat the skew requirements as a single feasibility
    # problem. A provisional trial may redistribute their violations. Orbit,
    # waist and off-momentum guards stay active. Final limits never change.
    allowed = names(old_failures)
    if joint_repair and old_failures:
        allowed.update(('c_minus', 'max_ip_f1001', 'max_ip_f1010', 'max_ip_dy_m'))
    return (bool(old_failures) and names(failures) <= allowed
            and violation < .999 * old_violation and trial_cost < cost)


def correct_skew(ev, response, report):
    """Fit a private model. Always restore the last accepted knobs and feedback."""
    model = ev.model
    line = model.line
    fit = ev.fit
    names = ev.knobs + ev.feedback.names
    saved = np.array(line.get(names), float)
    base = saved[:len(ev.knobs)].copy()
    scales = np.asarray(ev.spec['scales'])
    total = np.zeros(len(base))
    matrix = response['matrix']
    if matrix.shape != (len(ev.target), len(base)):
        raise ValueError('Incompatible joint response shape')

    def objective(vector, u):
        r = vector - ev.target
        return float(r @ r + .03**2 * (u @ u))

    ev.validate()
    vector = ev.last_vector
    cost = initial = objective(vector, total)
    failures = ev.acceptance()
    violation = np.linalg.norm(ev.violations(vector))
    state = (ev.last_twiss, ev.last_off, ev.last_feedback)
    stop = 'iteration_limit'
    accepted = 0
    started = perf_counter()
    try:
        for i in range(fit.max_iterations):
            groups = proposal_constraints(ev, vector)
            step, info = propose(response, vector, ev.target, total, groups, fit)
            prediction = matrix @ step
            bpm_group = next((g for g in groups if g['name'] == 'bpm_coupling'), None)
            trials = []
            old_cost = cost
            was_feasible = not failures
            for gain in fit.gains:
                u = total + gain * step
                row = dict(gain=gain, predicted=objective(vector + gain * prediction, u))
                if bpm_group is not None:
                    idx = bpm_group['indices']
                    row['predicted_c_minus_from_bpms'] = (bpm_group['c_minus_per_norm']
                        * np.linalg.norm(vector[idx] + gain * prediction[idx]))
                trials.append(row)
                ev.set(base + scales * u)
                try:
                    v = ev.evaluate()
                    ev.validate()
                except (ValueError, RuntimeError) as error:
                    row['error'] = repr(error)
                    continue
                value = objective(v, u)
                row['feedback'] = ev.last_feedback
                if bpm_group is not None:
                    row['actual_c_minus'] = ev.last_twiss.c_minus
                errors = ev.acceptance()
                distance = np.linalg.norm(ev.violations(v))
                row.update(objective=value, failures=errors, violation=distance)
                if improves(failures, errors, violation, distance, cost, value,
                            joint_repair=fit.joint_repair):
                    saved = np.array(line.get(names), float)
                    state = (ev.last_twiss, ev.last_off, ev.last_feedback)
                    total, vector, cost = u, v, value
                    failures, violation = errors, distance
                    accepted += 1
                    break
            else:
                stop = 'stalled'
            ev.last_twiss, ev.last_off, ev.last_feedback = state
            ev.last_vector = vector
            report(dict(iteration=i, solver=info, trials=trials, accepted_steps=accepted,
                        objective=cost, failures=failures, metrics=ev.metrics(),
                        elapsed_s=perf_counter() - started))
            if stop == 'stalled':
                break
            if was_feasible and old_cost - cost < fit.minimum_relative_improvement * max(1., old_cost):
                stop = 'small_improvement'
                break
    finally:
        line.set(names, saved)
        ev.last_twiss, ev.last_off, ev.last_feedback = state
        ev.last_vector = vector
    return dict(accepted_steps=accepted, stop_reason=stop, initial_objective=initial,
                objective=cost, failures=failures, u=total, metrics=ev.metrics())
