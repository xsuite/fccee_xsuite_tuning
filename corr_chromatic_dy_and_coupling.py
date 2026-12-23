"""Chromatic Dy and coupling correction starting at the IP waist checkpoint.

The nominal chromatic cache already contains the on-momentum rows. Changing
targets or constraints here does not change the observables or their derivatives.
"""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import xtrack as xt

from constraints import Constraint
from correction_optimizer import CorrectionOptimizer
from corr_ip import Feedback
from ip_joint_correction import JointEvaluation, constrained_step
from ip_response_cache import solve
from joint_ip_cminus import phase_target_constraints


@dataclass(frozen=True)
class ChromaticDyAndCouplingSettings:
    max_iterations: int = 6
    gains: tuple = (1., .5, .25)
    step_limit: float = 20.
    # Leave room for model errors at the active IP skew constraints.
    skew_margin: float = .15
    off_coupling_margin: float = 0.
    # None retains the two cached global C- rows as the proposal constraint.
    bpm_coupling_margin: float | None = None
    bpm_coupling_off_momentum: bool = False
    # (absolute momentum offset, BPM RMS |f1001| limit, BPM RMS |f1010| limit)
    bpm_rdt_limits: tuple = ()
    # None disables the nonlinear prediction. Zero enforces the exact limit.
    phase_margin: float | None = None
    minimum_relative_improvement: float = .001
    dy_limit_m: float = .003
    retry_tunes: bool = False
    check_after_tune: bool = False
    joint_repair: bool = False
    # Recovery only, after both standard endpoint searches fail.
    bpm_repair_fractions: tuple = ()

    def __post_init__(self):
        if self.bpm_repair_fractions and (not self.bpm_rdt_limits or
                not all(0 < f <= 1 for f in self.bpm_repair_fractions)):
            raise ValueError('BPM repair requires fixed RDT limits and fractions in (0, 1]')
        if self.phase_margin is not None:
            if not 0 <= self.phase_margin < 1 or not self.bpm_rdt_limits:
                raise ValueError('Phase prediction requires fixed RDT bounds and a margin in [0, 1)')
        if self.bpm_rdt_limits:
            offsets = set()
            if self.bpm_coupling_margin is not None or self.off_coupling_margin:
                raise ValueError('Fixed RDT limits exclude C- prediction margins')
            for d, a, b in self.bpm_rdt_limits:
                if not np.isfinite([d, a, b]).all() or d < 0 or min(a, b) <= 0 or d in offsets:
                    raise ValueError('Invalid BPM RDT limits')
                offsets.add(d)
        if self.retry_tunes and self.check_after_tune:
            raise ValueError('Select only one feedback experiment')
        if self.bpm_coupling_off_momentum and (self.bpm_coupling_margin is None
                                              or self.off_coupling_margin):
            raise ValueError('Set only bpm_coupling_margin for distributed off-momentum coupling')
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


def rdt_fit_rows(slices, size):
    """Keep the nominal cache layout intact on disk, omit every C- row in the fit."""
    keep = np.ones(size, dtype=bool)
    for name, (sl, _) in slices.items():
        if name.endswith('_cminus'):
            keep[sl] = False
    return keep


def rdt_response(response, slices):
    matrix = response['matrix']
    selected = matrix[rdt_fit_rows(slices, len(matrix))]
    # The ridge fallback also needs factors of the reduced matrix.
    u, s, vh = np.linalg.svd(selected, full_matrices=False)
    return dict(matrix=selected, U=u, s=s, Vh=vh)


def rdt_constraints(groups, slices, keep, offsets, limits):
    """Bound the two complex RMS values independently at each momentum."""
    bounds = {d: (a, b) for d, a, b in limits}
    remap = np.cumsum(keep) - 1
    result = [dict(g, indices=remap[g['indices']]) for g in groups
              if not g['name'].endswith('_cminus')]
    for d in (0., *offsets):
        prefix = f'off_{d:+.4f}_' if d else ''
        if abs(d) not in bounds:
            raise ValueError(f'Missing BPM RDT limits at {d:+.4f}')
        for rdt, limit in zip(('f1001', 'f1010'), bounds[abs(d)]):
            name = prefix + 'bpm_' + rdt
            real, scale = slices[name + '_real']
            imag, other = slices[name + '_imag']
            if scale != other or real.stop-real.start != imag.stop-imag.start:
                raise ValueError('Incompatible complex BPM RDT blocks')
            indices = np.concatenate((remap[real], remap[imag]))
            result.append(dict(name=name, indices=indices, center=np.zeros(len(indices)),
                               radius=limit * np.sqrt(len(remap[real])) / scale))
    return result


class ChromaticDyAndCouplingEvaluation(JointEvaluation):
    """Use identical cached rows for the first IP fit and later refinement."""

    def make_constraints(self):
        tolerance = self.settings.waist_beta_relative_tolerance
        if tolerance < 1:
            return super().make_constraints()
        # An inherited error of 100% or more has no positive lower bound.
        # Build the other constraints without taking log(1 - tolerance).
        settings = self.settings
        try:
            self.settings = replace(settings, waist_beta_relative_tolerance=.005)
            groups = super().make_constraints()
        finally:
            self.settings = settings
        for group in groups:
            if group['name'] in ('ip_log_betx', 'ip_log_bety'):
                _, scale = self.slices[group['name']]
                lower = np.log(np.finfo(float).tiny) / scale
                upper = self.target[group['indices'][0]] + np.log1p(tolerance) / scale
                group.update(center=np.array([(upper + lower) / 2]), radius=(upper - lower) / 2)
        return groups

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
        self.fit_rows = slice(None)
        if fit.bpm_rdt_limits:
            self.fit_rows = rdt_fit_rows(self.slices, len(self.target))
            self.constraints = rdt_constraints(self.constraints, self.slices, self.fit_rows,
                                               self.base_off, fit.bpm_rdt_limits)
            self.target = self.target[self.fit_rows]
        self.last_twiss = self.baseline
        self.last_off = self.base_off
        self.last_vector = self.fit_vector(self.layout)

    def fit_vector(self, blocks):
        return np.concatenate([v / scale for _, v, scale in blocks])[self.fit_rows]

    def repair_proposal(self, response, vector, total, failure):
        """Retry with intermediate BPM RDT radii only for the endpoint prediction."""
        opt = self.optimizer
        # The endpoint feasibility check uses scaled groups. The optimizer
        # uses the same radii in physical units on the complex BPM rows.
        for fraction in self.fit.bpm_repair_fractions:
            groups = self.constraints.copy()
            original = {}
            try:
                for i, group in enumerate(self.constraints):
                    if not group['name'].endswith(('bpm_f1001', 'bpm_f1010')):
                        continue
                    indices = group['indices']
                    radius = fraction * np.linalg.norm(vector[indices] - group['center'])
                    if radius <= group['radius']:
                        continue
                    constraint = opt.constraints[group['name'] + '@' + str(indices[0])]
                    original[constraint] = constraint.limit
                    constraint.limit = radius * opt.measurement.scales[indices[0]]
                    groups[i] = dict(group, radius=radius)
                if not original:
                    continue
                step, info = propose(response, vector, self.target, total, groups, self.fit,
                                     optimizer=opt)
            finally:
                for constraint, limit in original.items():
                    constraint.limit = limit
            if step is not None:
                info.update(bpm_repair_fraction=fraction, standard_failure=failure)
                return step, info
        return None, failure

    def evaluate(self):
        if not isinstance(self.feedback, JointOrbitTuneFeedback):
            self.last_vector = super().evaluate()[self.fit_rows]
            return self.last_vector
        # The joint feedback enforces both limits on the same Twiss. The
        # original Evaluation enforces the tighter response-generation limit.
        tw, rows = self.feedback.both()
        self.last_twiss = tw
        self.last_feedback = dict(rows[-1], tune_iterations=len(rows) - 1)
        self.last_off = self.off_twiss(tw)
        self.last_vector = self.fit_vector(self.blocks(tw, self.last_off))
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
        if self.fit.bpm_rdt_limits:
            for d, tw in [(0., self.last_twiss), *self.last_off.items()]:
                row = result['off_momentum'][f'{d:+.4f}'] if d else result
                row['bpm_rdt_rms'] = {key: rms(abs(tw[key][m.obs])) for key in ('f1001', 'f1010')}
        return result

    def acceptance(self, *, verify_c_minus=True):
        metrics = self.metrics()
        failures = self.settings.acceptance_failures(metrics)
        if not verify_c_minus:
            failures = [error for error in failures if not error.startswith('c_minus=')]
        if self.fit.bpm_rdt_limits:
            for group in self.constraints:
                if group['name'].endswith(('bpm_f1001', 'bpm_f1010')):
                    if np.linalg.norm(self.last_vector[group['indices']]) > group['radius'] * (1 + 1e-7):
                        failures.append('BPM RDT=' + group['name'])
        if not metrics['dy_rms_m'] <= self.fit.dy_limit_m:
            failures.append('On-momentum BPM Dy')
        for d, base in self.base_off.items():
            row = metrics['off_momentum'][f'{d:+.4f}']
            if verify_c_minus and not row['c_minus'] <= max(self.settings.c_minus_tolerance,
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
    groups = list(ev.constraints)

    def replace_bound(prefix, name, c_minus, limit):
        blocks = []
        for rdt in ('f1001', 'f1010'):
            for part in ('real', 'imag'):
                sl, _ = ev.slices[f'{prefix}bpm_{rdt}_{part}']
                blocks.append(np.arange(sl.start, sl.stop))
        indices = np.concatenate(blocks)
        # The four BPM blocks at this momentum share a scale that cancels.
        norm = np.linalg.norm(vector[indices])
        if c_minus <= 1e-12 or norm <= 1e-12:
            return
        radius = norm * ((1 - margin) * limit / c_minus)
        groups[:] = [g for g in groups if g['name'] != name]
        groups.append(dict(name=prefix + 'bpm_coupling', indices=indices,
                           c_minus_per_norm=c_minus / norm, center=np.zeros(len(indices)),
                           radius=radius))

    replace_bound('', 'global_cminus', ev.last_twiss.c_minus, ev.settings.c_minus_tolerance)
    if ev.fit.bpm_coupling_off_momentum:
        for d, base in ev.base_off.items():
            prefix = f'off_{d:+.4f}_'
            # Recalibrate the prediction at the latest accepted step, but
            # keep the physical limit anchored to the original waist.
            limit = max(ev.settings.c_minus_tolerance, ev.settings.off_coupling_growth * base.c_minus)
            replace_bound(prefix, prefix + 'cminus', ev.last_off[d].c_minus, limit)
    return groups


def _guarded_groups(groups, fit):
    guarded = []
    for group in groups:
        name = group['name']
        margin = 0.
        if name in ('ip_dy', 'f1001', 'f1010', 'global_cminus'):
            margin = fit.skew_margin
        elif name.startswith('off_') and name.endswith('_cminus'):
            margin = fit.off_coupling_margin
        guarded.append(dict(group, radius=group['radius'] * (1 - margin)))
    return guarded


class ChromaticDyAndCouplingMeasurement(xt.Action):
    """Convert the selected chromatic response rows back to observable units."""

    def __init__(self, ev):
        self.evaluation = ev
        scales, tags = [], []
        for name, (rows, scale) in ev.slices.items():
            count = rows.stop - rows.start
            scales.extend([scale] * count)
            tags.extend(f'{name}@{i}' for i in range(count))
        self.scales = np.asarray(scales)[ev.fit_rows]
        self.tags = np.asarray(tags)[ev.fit_rows]

    def run(self, allow_failure=False):
        return self.evaluation.evaluate() * self.scales


def build_chromatic_dy_and_coupling_optimizer(ev, response):
    """Bind the fixed skew response once, at the incoming waist machine."""
    measurement = ChromaticDyAndCouplingMeasurement(ev)
    scales = measurement.scales
    targets = [measurement.target(i, value=value*scale, weight=1./scale, tag=str(tag))
               for i, (value, scale, tag) in enumerate(
                   zip(ev.target, scales, measurement.tags, strict=True))]
    constraints = []
    for group in _guarded_groups(ev.constraints, ev.fit):
        indices = group['indices']
        scale = scales[indices[0]]
        if not np.all(scales[indices] == scale):
            raise ValueError('Skew constraint mixes different observable scales')
        rows = [targets[i] for i in indices]
        # The complex RDT radius already includes sqrt(number of BPMs).
        constraints.append(Constraint.norm(rows, center=group['center']*scale,
            limit=group['radius']*scale, tag=group['name']+'@'+str(indices[0])))
    if ev.fit.phase_margin is not None:
        constraints.extend(phase_target_constraints(ev, targets))
    knob_scales = np.asarray(ev.spec['scales'])
    vary = [xt.Vary(k, weight=s, step=.25*s)
            for k, s in zip(ev.knobs, knob_scales, strict=True)]
    opt = CorrectionOptimizer(
        line=ev.model.line, reference_twiss=ev.last_twiss, settings=ev.fit,
        name='Chromatic Dy and coupling', vary=vary, targets=targets, constraints=constraints,
        action_results={measurement: ev.last_vector*scales},
        compute_metrics=lambda opt, measured: ev.metrics(),
        goal=lambda opt, measured: not ev.acceptance())
    opt.measurement = measurement
    physical = response['matrix'] * scales[:, None]
    physical /= knob_scales
    opt.set_response(physical)
    return opt


def propose(response, vector, target, total, groups, fit, *, phase=None, optimizer=None):
    """Solve for the endpoint, scaling long repairs to a bounded step."""
    guarded = _guarded_groups(groups, fit)

    def solve_at(bound):
        return _solve_endpoint(response, vector, target, total, guarded, phase, bound,
                               optimizer=optimizer)

    step, info = solve_at(fit.step_limit)
    if step is not None:
        return step, info

    # The current optics may be more than one step from feasibility. Keep
    # the same endpoint constraints and apply only a bounded fraction. The
    # line search checks the actual Twiss and the next fit starts there.
    search_bound = 2 * fit.step_limit
    endpoint, retry = solve_at(search_bound)
    retry.update(first_attempt=info, search_bound=search_bound, step_limit=fit.step_limit)
    if endpoint is None:
        return None, retry
    peak = float(np.max(np.abs(endpoint)))
    fraction = fit.step_limit / peak if peak > fit.step_limit else 1.
    retry.update(endpoint_max=peak, step_fraction=fraction)
    return fraction * endpoint, retry


def _solve_endpoint(response, vector, target, total, guarded, phase, bound, *, optimizer=None):
    """Solve at one search bound. A rejected phase fit never falls back to ridge."""
    residual = vector - target
    if optimizer is None:
        # Standalone array API and the experimental recalibrated BPM norm.
        step, info = constrained_step(response['matrix'], residual, total, vector,
                                      guarded, bound=bound, nonlinear=phase)
    else:
        measurement = optimizer.measurement
        dk, info = optimizer.compute_constrained_lstsq_step(
            action_results={measurement: vector * measurement.scales},
            knob_regularization_weight=.03,
            knob_regularization_target=optimizer.response.reference_knobs,
            max_scaled_step=bound, return_info=True)
        step = dk / np.array([v.weight for v in optimizer.vary])
    with_phase = 'active_constraints' in info
    if with_phase:
        info['active_offsets'] = info.pop('active_constraints')
        if info.get('rejected'):
            info['rejected'] = 'Nonlinear C- constraints'
            return None, info
    if not info['success']:
        # SLSQP sometimes stops on a boundary with a line-search warning.
        # Retain a verified feasible descent direction as a trial only.
        delta = response['matrix'] @ step
        endpoint = vector + delta
        feasible = (np.all(np.isfinite(endpoint)) and max(abs(step)) <= bound
                    and all(np.linalg.norm(endpoint[g['indices']] - g['center'])
                            <= g['radius'] * (1 + 1e-7) for g in guarded))
        change = (delta @ (2 * residual + delta) + .03**2 * step @ (2 * total + step))
        if feasible and change < 0:
            info['fallback'] = 'feasible descent'
            return step, info
        if with_phase:
            info['rejected'] = 'No feasible descent step'
            return None, info
        # The initial machine may be too far from the feasible set for
        # a single bounded step. Keep all momentum rows in the repair.
        step = solve(response, residual, total)
        step *= min(1., bound / max(1e-20, max(abs(step))))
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
        allowed.update(('c_minus', 'BPM RDT', 'max_ip_f1001', 'max_ip_f1010', 'max_ip_dy_m'))
    return (bool(old_failures) and names(failures) <= allowed
            and violation < .999 * old_violation and trial_cost < cost)


def fit_chromatic_dy_and_coupling(ev, response, report):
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

    def trial_failures():
        if fit.bpm_rdt_limits:
            return ev.acceptance(verify_c_minus=False)
        return ev.acceptance()

    ev.validate()
    vector = ev.last_vector
    cost = initial = objective(vector, total)
    failures = trial_failures()
    violation = np.linalg.norm(ev.violations(vector))
    state = (ev.last_twiss, ev.last_off, ev.last_feedback)
    stop = 'iteration_limit'
    accepted = 0
    started = perf_counter()
    # The optional recalibrated BPM norm changes its row selection at each
    # iteration. The commissioning path has a fixed set of observable rows.
    optimizer = (build_chromatic_dy_and_coupling_optimizer(ev, response)
                 if fit.bpm_coupling_margin is None else None)
    ev.optimizer = optimizer
    phase = ({c.tag: c for c in optimizer.constraints if c.kind == 'callable'}
             if optimizer is not None else {})
    try:
        for i in range(fit.max_iterations):
            groups = proposal_constraints(ev, vector)
            if phase:
                for d, tw in [(0., ev.last_twiss), *ev.last_off.items()]:
                    phase[f'{d:+.4f}'].function.update_tunes(tw)
            step, info = propose(response, vector, ev.target, total, groups, fit,
                                 optimizer=optimizer)
            if step is None and fit.bpm_repair_fractions:
                step, info = ev.repair_proposal(response, vector, total, info)
            if step is None:
                stop = 'no_feasible_proposal'
                report(dict(iteration=i, solver=info, trials=[], accepted_steps=accepted,
                            objective=cost, failures=failures, metrics=ev.metrics(),
                            elapsed_s=perf_counter() - started))
                break
            prediction = matrix @ step
            bpm_group = next((g for g in groups if g['name'] == 'bpm_coupling'), None)
            trials = []
            old_cost = cost
            was_feasible = not failures
            for gain in fit.gains:
                u = total + gain * step
                row = dict(gain=gain, predicted=objective(vector + gain * prediction, u))
                if phase:
                    values = (vector + gain * prediction) * optimizer.measurement.scales
                    row['predicted_c_minus'] = {
                        k: c.evaluate(values[c.indices]) for k, c in phase.items()}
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
                if phase:
                    row['measured_c_minus'] = {f'{d:+.4f}': tw.c_minus for d, tw in
                                               [(0., ev.last_twiss), *ev.last_off.items()]}
                if bpm_group is not None:
                    row['actual_c_minus'] = ev.last_twiss.c_minus
                errors = trial_failures()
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
    # Verify the retained machine only after the last line search. A failed
    # C- check is reported without influencing any step or the fallback.
    verification = ev.acceptance() if fit.bpm_rdt_limits else failures
    return dict(accepted_steps=accepted, stop_reason=stop, initial_objective=initial,
                objective=cost, fit_failures=failures, verification_failures=verification,
                failures=list(dict.fromkeys(failures + verification)), u=total, metrics=ev.metrics())
