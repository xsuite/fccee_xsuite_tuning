"""Chromatic Dy and coupling correction starting at the IP waist checkpoint.

100c and 101 share one set of target, vary and constraint declarations.
"""
from copy import copy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import xtrack as xt

from beam_measurements import IPOpticsMeasurement
from constraints import Constraint
from ip_acquisition import MultiMomentumMeasurement, MultiMomentumCorrection, check_inner_feedback
from measurement import MultiMomentumAcquisition
from correction_optimizer import CorrectionOptimizer
from orbit_tune_feedback import CHROMATIC_FEEDBACK, IPFeedbackSettings
from ip_references import IPS, skew_response_spec
from commissioning_radiation import ip_twiss, load_correction_line
from correction_quality import ip_metrics, require_finite
from joint_ip_cminus import BPMCoupling


@dataclass(frozen=True)
class ChromaticDyAndCouplingSettings:
    max_iterations: int = 6
    gains: tuple = (1., .5, .25)
    step_limit: float = 20.
    # Leave room for model errors at the active IP skew constraints.
    skew_margin: float = .15
    # (absolute momentum offset, BPM RMS |f1001| limit, BPM RMS |f1010| limit)
    bpm_rdt_limits: tuple = ((0., .003, .003), (.003, .004, .004), (.006, .008, .008))
    phase_margin: float = .03
    minimum_relative_improvement: float = .001
    dy_limit_m: float = .003
    feedback: IPFeedbackSettings = CHROMATIC_FEEDBACK
    # Recovery only, after both standard endpoint searches fail.
    bpm_repair_fractions: tuple = ()

    def __post_init__(self):
        if not all(0 < f <= 1 for f in self.bpm_repair_fractions):
            raise ValueError('BPM repair requires fractions in (0, 1]')
        if not self.bpm_rdt_limits or not 0 <= self.phase_margin < 1:
            raise ValueError('Phase prediction requires fixed RDT bounds and a margin in [0, 1)')
        offsets = set()
        for d, a, b in self.bpm_rdt_limits:
            if not np.isfinite([d, a, b]).all() or d < 0 or min(a, b) <= 0 or d in offsets:
                raise ValueError('Invalid BPM RDT limits')
            offsets.add(d)
        if (self.max_iterations < 1 or not self.gains
                or not all(0 < g <= 1 for g in self.gains)
                or not 0 <= self.skew_margin < 1 or self.step_limit <= 0
                or self.minimum_relative_improvement < 0 or self.dy_limit_m <= 0):
            raise ValueError('Invalid joint fit settings')


def build_chromatic_dy_and_coupling_targets(measurement):
    """Fit physical readings with weight 1/scale. Preserve the incoming BPM Dy."""
    ev = measurement.evaluation
    ref = ev.reference
    bpm, norm = ref.bpm_indices, ref.bpm_norm
    beta = ref.twiss.bety[ref.ip_indices]
    emittance = ev.settings.vertical_reference_emittance
    targets = measurement.targets
    objective = measurement.on_momentum_targets(match_ip=True)
    for d, clean in ev.clean_off.items():
        prefix = f'off_{d:+.4f}_'
        objective.extend(targets(prefix+'dy', lambda t, d=d: t[d].dy[bpm], value=0., scale=.003*norm))
        # IP displacements relative to the synchronous orbit, in half beam sizes.
        for key, scales in [('y', .5*np.sqrt(beta*emittance)), ('py', .5*np.sqrt(emittance/beta))]:
            for name, i, scale in zip(IPS, ref.ip_indices, scales, strict=True):
                def shift(t, d=d, key=key, i=i):
                    return t[d][key][i] - t[0.][key][i]
                objective.extend(targets(prefix+'ip_'+key+'_'+name, shift, value=0., scale=scale))
        objective.extend(measurement.coupling_targets(d, .003, .003*norm, value=0.))
        for key in ('betx', 'bety'):
            objective.extend(targets(prefix+'log_'+key, lambda t, d=d, k=key: np.log(t[d][k][bpm]),
                                     value=np.log(clean[key][bpm]), scale=.01*norm))
    return objective


def build_chromatic_dy_and_coupling_vary(line, reference):
    """Scale each skew trim by the beta functions at its first magnet."""
    coupling = line.metadata['correction_knobs']['coupling']
    vary = []
    for knob, group in zip(coupling['knobs'], coupling['magnet_groups'], strict=True):
        magnet = group[0]
        if magnet.startswith(('sdy', 'sdm', 'sfm', 'sfx', 'scrab')):
            scale = 1e-3 / np.sqrt(reference['betx', magnet] * reference['bety', magnet])
            vary.append(xt.Vary(knob, weight=scale, step=.25*scale))
    return vary


def build_chromatic_dy_and_coupling_constraints(measurement):
    """Physical bounds before applying prediction margins to the IP skew limits."""
    ev = measurement.evaluation
    settings, fit = ev.settings, ev.fit
    rows = measurement.rows
    limits = []
    for key in ('ip_alfx', 'ip_alfy'):
        tol = settings.waist_alpha_tolerance
        limits.append(Constraint.bounds(rows(key), lower=-tol, upper=tol, tag=key))
    for key in ('betx', 'bety'):
        name = 'ip_log_'+key
        beta = np.log(ev.reference.twiss[key][ev.reference.ip_indices])
        tol = settings.waist_beta_relative_tolerance
        # At 100% or more there is no positive lower bound.
        lower = beta + np.log1p(-tol) if tol < 1 else np.log(np.finfo(float).tiny)
        limits.append(Constraint.bounds(rows(name), lower=lower, upper=beta+np.log1p(tol), tag=name))
    tol = settings.ip_dy_tolerance
    limits.append(Constraint.bounds(rows('ip_dy'), lower=-tol, upper=tol, tag='ip_dy'))
    for key in ('f1001', 'f1010'):
        for real, imag in zip(rows('ip_'+key+'_real'), rows('ip_'+key+'_imag'), strict=True):
            limits.append(Constraint.norm([real, imag], limit=settings.ip_rdt_tolerance, tag=key))
    limits.append(Constraint.rms(rows('bpm_dy'), limit=fit.dy_limit_m, tag='bpm_dy'))

    bounds = {d: (a, b) for d, a, b in fit.bpm_rdt_limits}
    for d, tw in [(0., ev.baseline), *ev.base_off.items()]:
        prefix = f'off_{d:+.4f}_' if d else ''
        if abs(d) not in bounds:
            raise ValueError(f'Missing BPM RDT limits at {d:+.4f}')
        components = []
        for key, limit in zip(('f1001', 'f1010'), bounds[abs(d)]):
            name = prefix+'bpm_'+key
            pair = rows(name+'_real') + rows(name+'_imag')
            # RMS of a complex RDT divides by the number of BPMs.
            limits.append(Constraint.norm(pair, limit=limit*ev.reference.bpm_norm, tag=name))
            components.extend(pair)
        limit = settings.c_minus_tolerance
        if d:
            limit = max(limit, settings.off_coupling_growth * tw.c_minus)
        phase = BPMCoupling(tw)
        limits.append(Constraint.from_callable(components, function=phase,
            gradient=phase.gradient, upper=limit*(1-fit.phase_margin), tag=f'{d:+.4f}'))
    return limits


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _distance(vector, group):
    """Express the normalized fit vector in the units of a constraint."""
    values = vector[group['indices']]
    if 'relative_scales' in group:
        values = values * group['relative_scales']
    return np.linalg.norm(values - group.get('center', 0.))


class ChromaticDyAndCouplingCorrection(MultiMomentumCorrection):
    """Use identical cached rows for the first IP fit and later refinement."""

    @property
    def default_gains(self):
        return self.fit.gains

    def __init__(self, line, reference, feedback, settings, fit, *, nominal=False):
        self.line, self.reference, self.feedback = line, reference, feedback
        self.settings, self.fit, self.nominal = settings, fit, nominal
        obs = reference.bpm_indices
        optics = IPOpticsMeasurement(line, reference.twiss, observation_names=reference.twiss.name[obs])
        vary = build_chromatic_dy_and_coupling_vary(line, reference.twiss)
        self.knobs = [v.name for v in vary]
        initial = self.scan(feedback.base, ideal=nominal)
        entrance = optics.from_acquisition(initial)
        self.baseline = entrance[0.]
        self.base_off = {d: entrance[d] for d in settings.momentum_offsets}
        if nominal:
            self.clean_off = self.base_off
        else:
            clean = optics.from_acquisition(MultiMomentumAcquisition(
                {0.: reference.twiss, **reference.off_momentum}, ideal=True))
            self.clean_off = {d: clean[d] for d in self.base_off}
        self.measurement = ChromaticDyAndCouplingMeasurement(self, optics, entrance)
        self.measurement.declare_fit(vary)
        self.n_objectives = len(self.measurement.objectives)
        self.spec = skew_response_spec(self)
        self.retain_entrance(initial)
        # The nominal skew derivative of beta is nearly zero. Check actual
        # beta error against the reference at every trial instead of limiting
        # the distance travelled from potentially poor entrance optics.
        self.beta_limits = {}
        for d, tw in self.base_off.items():
            for key in ('betx', 'bety'):
                clean = self.clean_off[d][key][obs]
                self.beta_limits[d, key] = (rms(tw[key][obs] / clean - 1.)
                                            + settings.off_beta_rms_tolerance)

    def acquire(self, *, ideal=False):
        acquisition = super().acquire(ideal=ideal or self.nominal)
        if not self.feedback.settings.joint:
            # Joint feedback checks its own limits on the synchronous Twiss.
            check_inner_feedback(acquisition.iterations)
        return acquisition

    def readback(self, line):
        """Read the serialized candidate with no feedback or simulated errors."""
        self.line = line
        sync = ip_twiss(line, self.reference)
        self.retain(self.measurement.from_acquisition(self.scan(sync, ideal=True)))
        self.validate()

    def violations(self, vector=None):
        if vector is None:
            vector = self.last_vector
        return np.array([max(0., _distance(vector, g)/g['radius'] - 1.) for g in self.constraints])

    def correction_direction(self, measured, *, return_info=False):
        """Physical skew increments, including any configured BPM repair attempt."""
        return _physical_direction(self, self.response, measured, self.entrance,
                                   self.constraints, return_info=return_info)

    def correct(self, *, report=None):
        """Start from the retained scan and verify measured C- only after the fit."""
        self._started = perf_counter()
        self.validate(self.measured)
        cost = self.objective(self.measured)
        self.fit_failures = self.trial_failures(self.measured)
        result = self._run_iterations(cost, report)
        verification = self.acceptance(self.measured)
        result.update(fit_failures=self.fit_failures, verification_failures=verification,
                      failures=list(dict.fromkeys(self.fit_failures + verification)),
                      metrics=self.retained_metrics)
        return result

    def _scan_options(self, dk):
        """Compare the frozen model and measured coupling at each gain."""
        scales = np.asarray(self.spec['scales'])
        base = self.entrance.acquisition.knob_values
        vector = self.measured.vector
        prediction = self.response['matrix'] @ (dk / scales)
        phase = {c.tag: c for c in self.optimizer.constraints if c.kind == 'callable'}

        def add_diagnostics(row, trial, candidate):
            predicted = vector + row['gain'] * prediction
            row['predicted'] = _model_objective(self, predicted, (trial - base) / scales)
            values = predicted * self.optimizer.measurement.scales
            row['predicted_c_minus'] = {
                k: c.evaluate(values[c.indices]) for k, c in phase.items()}
            if candidate is not None:
                row['feedback'] = candidate.feedback
                row['measured_c_minus'] = {f'{d:+.4f}': tw.c_minus for d, tw in candidate.items()}

        return dict(diagnostics=add_diagnostics, current_failures=self.fit_failures)

    def _finish_step(self, row, trials, solver, previous):
        was_feasible = not self.fit_failures
        if row['accepted']:
            self.fit_failures = trials[-1]['failures']
        row.update(solver=solver, trials=trials, failures=self.fit_failures,
                   elapsed_s=perf_counter() - self._started)
        if self.direction is None:
            return 'no_feasible_proposal'
        threshold = self.fit.minimum_relative_improvement * max(1., previous)
        if row['accepted'] and was_feasible and previous - row['objective'] < threshold:
            return 'small_improvement'

    def repair_proposal(self, response, vector, total, failure, *, measured):
        """Retry with intermediate BPM RDT radii only for the endpoint prediction."""
        opt = self.optimizer
        for fraction in self.fit.bpm_repair_fractions:
            groups = self.constraints.copy()
            original = {}
            try:
                for i, group in enumerate(self.constraints):
                    if not group['name'].endswith(('bpm_f1001', 'bpm_f1010')):
                        continue
                    indices = group['indices']
                    radius = fraction * _distance(vector, group)
                    if radius <= group['radius']:
                        continue
                    constraint = opt.constraints[group['name'] + '@' + str(indices[0])]
                    original[constraint] = constraint.limit
                    constraint.limit = radius * opt.measurement.scales[indices[0]]
                    groups[i] = dict(group, radius=radius)
                if not original:
                    continue
                step, info = propose(response, vector, self.target, total, groups, self.fit,
                                     optimizer=opt, measured=measured)
            finally:
                for constraint, limit in original.items():
                    constraint.limit = limit
            if step is not None:
                info.update(bpm_repair_fraction=fraction, standard_failure=failure)
                return step, info
        return None, failure

    def evaluate(self):
        """Measure one nominal response probe in normalized units."""
        self.retain(self.measure(ideal=self.nominal))
        return self.measured.vector

    def _compute_metrics(self, measured):
        sync = measured[0.]
        bpm, ip = self.reference.bpm_indices, self.reference.ip_indices
        result = ip_metrics(sync, self.reference)
        result['dy_rms_m'] = rms(sync.dy[bpm])
        result['off_momentum'] = {}
        for d, base in self.base_off.items():
            tw, ref = measured[d], self.clean_off[d]
            result['off_momentum'][f'{d:+.4f}'] = dict(
                c_minus=float(tw.c_minus), dy_rms_m=rms(tw.dy[bpm]),
                before_c_minus=float(base.c_minus), before_dy_rms_m=rms(base.dy[bpm]),
                max_ip_y_shift_m=float(max(abs(tw.y[ip]-sync.y[ip]))),
                max_ip_f1001=float(max(abs(tw.f1001[ip]))),
                max_ip_f1010=float(max(abs(tw.f1010[ip]))),
                qx=float(tw.qx), qy=float(tw.qy),
                beta_change_rms={k: rms(tw[k][bpm]/base[k][bpm]-1) for k in ('betx', 'bety')},
                beta_error_rms={k: rms(tw[k][bpm]/ref[k][bpm]-1) for k in ('betx', 'bety')})
        for d, tw in measured.items():
            row = result['off_momentum'][f'{d:+.4f}'] if d else result
            row['bpm_rdt_rms'] = {k: rms(abs(tw[k][bpm])) for k in ('f1001', 'f1010')}
        return result

    def trial_failures(self, measured):
        """With BPM RDT limits, defer the independent C- check until the fit ends."""
        return self.acceptance(measured, verify_c_minus=False)

    def is_accepted(self, candidate, measured, *, current_cost=None, current_failures=None,
                    return_info=False):
        """Prefer feasibility, then lower cost. Allow bounded progress during repair."""
        self.validate(candidate)
        if current_cost is None:
            current_cost = self.objective(measured)
        if current_failures is None:
            current_failures = self.trial_failures(measured)
        cost = self.objective(candidate)
        failures = self.trial_failures(candidate)
        violation = np.linalg.norm(self.violations(candidate.vector))
        previous = np.linalg.norm(self.violations(measured.vector)) if current_failures else 0.
        accepted = improves(current_failures, failures, previous, violation, current_cost, cost)
        if return_info:
            return bool(accepted), dict(objective=cost, failures=failures, violation=violation)
        return bool(accepted)

    def acceptance(self, measured=None, *, verify_c_minus=True):
        if measured is None:
            measured = self.measured
        metrics = self.metrics(measured)
        failures = self.settings.acceptance_failures(metrics)
        if not verify_c_minus:
            failures = [error for error in failures if not error.startswith('c_minus=')]
        vector = measured.vector
        for group in self.constraints:
            if group['name'].endswith(('bpm_f1001', 'bpm_f1010')):
                if _distance(vector, group) > group['radius'] * (1 + 1e-7):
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

    def validate(self, measured=None):
        if measured is None:
            measured = self.measured
        vector = measured.vector
        off = measured
        if not np.isfinite(vector).all():
            raise ValueError('Nonfinite optics or coupling')
        # Discontinuous mode assignment has produced implausible tunes on
        # some full-radiation maps. Never score such a trial as an improvement.
        for d, ref in self.clean_off.items():
            tw = off[d]
            if not all(abs(tw[k] - ref[k]) < .5 for k in ('qx', 'qy')):
                raise ValueError(f'Inconsistent off-momentum modes at {d:+.4f}')


def _prediction_margin(name, fit):
    if name in ('ip_dy', 'f1001', 'f1010'):
        return fit.skew_margin
    return 0.


def _guarded_groups(groups, fit):
    return [dict(g, radius=g['radius'] * (1 - _prediction_margin(g['name'], fit)))
            for g in groups]


class ChromaticDyAndCouplingMeasurement(MultiMomentumMeasurement):
    def declarations(self):
        yield (build_chromatic_dy_and_coupling_targets(self),
               build_chromatic_dy_and_coupling_constraints(self))

    def from_acquisition(self, acquisition):
        measured = super().from_acquisition(acquisition)
        rows = acquisition.iterations
        measured.feedback = rows[-1] if rows else None
        if rows and self.evaluation.feedback.settings.joint:
            measured.feedback = dict(rows[-1], tune_iterations=len(rows)-1)
        return measured

    def bind_limits(self, limits):
        """Keep unguarded limits for trials. Margins apply only to predictions."""
        ev = self.evaluation
        positions = {t: i for i, t in enumerate(self.readings)}
        self.constraints = []
        ev.constraints = []
        for limit in limits:
            if limit.kind == 'callable':
                self.constraints.append(limit)
                continue
            bound = limit.bind(positions, self.readings)
            for physical in bound.groups():
                indices = physical['indices']
                scales = self.scales[indices]
                # Recovery and feasibility operate in normalized coordinates.
                # Normalize before applying margins to preserve SLSQP rounding.
                group = dict(name=limit.tag, indices=indices, center=physical['center']/scales[0],
                             radius=physical['radius']/scales[0])
                if not np.all(scales == scales[0]):
                    group['relative_scales'] = scales / scales[0]
                ev.constraints.append(group)
                self.constraints.append(self.prediction_constraint(group))

    def prediction_constraint(self, group):
        """Express a guarded group in the optimizer's physical units."""
        indices = group['indices']
        scale = self.scales[indices[0]]
        if 'relative_scales' not in group and not np.all(self.scales[indices] == scale):
            raise ValueError('Skew constraint mixes different observable scales')
        radius = group['radius'] * (1 - _prediction_margin(group['name'], self.evaluation.fit))
        return Constraint.norm([self.readings[i] for i in indices], center=group['center']*scale,
                               limit=radius*scale, tag=group['name']+'@'+str(indices[0]))

def compute_metrics(optimizer, measured):
    return optimizer.correction.metrics(measured)


def goal(optimizer, measured):
    """Include the final C- check, even when gain trials defer it."""
    return not optimizer.correction.acceptance(measured)


def build_chromatic_dy_and_coupling_correction(line, reference, feedback, settings, fit, *, response, spec):
    """Check the actual skew layout before binding the nominal response."""
    correction = ChromaticDyAndCouplingCorrection(line, reference, feedback, settings, fit)
    if correction.spec != spec:
        keys = sorted(k for k in set(spec) | set(correction.spec) if correction.spec.get(k) != spec.get(k))
        raise ValueError(f'Chromatic Dy and coupling response metadata mismatch: {keys}')
    build_chromatic_dy_and_coupling_optimizer(correction, response)
    return correction


def build_chromatic_dy_and_coupling_optimizer(ev, response):
    """Bind the fixed skew response once, at the incoming waist machine."""
    if response['matrix'].shape != (len(ev.target), len(ev.knobs)):
        raise ValueError('Incompatible joint response shape')
    measurement = ev.measurement
    scales = measurement.scales
    opt = CorrectionOptimizer(
        line=ev.line, reference_twiss=ev.last_twiss, settings=ev.fit,
        name='Chromatic Dy and coupling', vary=measurement.vary,
        targets=measurement.objectives, constraints=measurement.constraints,
        action_results={measurement: ev.measured},
        compute_metrics=compute_metrics, goal=goal)
    opt.measurement = measurement
    opt.correction = ev
    ev.optimizer, ev.response = opt, response
    physical = response['matrix'] * scales[:, None]
    physical /= np.asarray(ev.spec['scales'])
    opt.set_response(physical)
    return opt


def propose(response, vector, target, total, groups, fit, *, optimizer, measured):
    """Solve for the endpoint, scaling long repairs to a bounded step."""
    guarded = _guarded_groups(groups, fit)

    def solve_at(bound):
        return _solve_endpoint(response, vector, target, total, guarded, bound, optimizer, measured)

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


def _solve_endpoint(response, vector, target, total, guarded, bound, optimizer, measured):
    """Solve at one bound, checking feasibility before accepting a warning."""
    n = optimizer.n_objectives
    residual = vector[:n] - target[:n]
    ridge = optimizer.correction.knob_regularization_weight
    dk, info = optimizer.compute_constrained_lstsq_step(
        action_results={optimizer.measurement: measured},
        knob_values=measured.acquisition.knob_values,
        knob_regularization_weight=ridge,
        knob_regularization_target=optimizer.response.reference_knobs,
        max_scaled_step=bound, return_info=True)
    step = dk / np.array([v.weight for v in optimizer.vary])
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
                    and all(_distance(endpoint, g) <= g['radius'] * (1 + 1e-7) for g in guarded))
        change = (delta[:n] @ (2 * residual + delta[:n]) + ridge**2 * step @ (2 * total + step))
        if feasible and change < 0:
            info['fallback'] = 'feasible descent'
            return step, info
        info['rejected'] = 'No feasible descent step'
        return None, info
    return step, info


def improves(old_failures, failures, old_violation, violation, cost, trial_cost):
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
    if old_failures:
        allowed.update(('c_minus', 'BPM RDT', 'max_ip_f1001', 'max_ip_f1010', 'max_ip_dy_m'))
    return (bool(old_failures) and names(failures) <= allowed
            and violation < .999 * old_violation and trial_cost < cost)


def _physical_direction(ev, response, measured, entrance, groups, *, return_info):
    """Solve in normalized coordinates and return physical skew increments."""
    scales = np.asarray(ev.spec['scales'])
    total = (measured.acquisition.knob_values - entrance.acquisition.knob_values) / scales
    # Freeze the accepted tune splits through both searches and all gain trials.
    opt = ev.optimizer
    for d, tw in measured.items():
        opt.constraints[f'{d:+.4f}'].function.update_tunes(tw)
    step, info = propose(response, measured.vector, ev.target, total, groups, ev.fit,
                         optimizer=opt, measured=measured)
    if step is None and ev.fit.bpm_repair_fractions:
        step, info = ev.repair_proposal(response, measured.vector, total, info, measured=measured)
    if step is None and not return_info:
        raise RuntimeError('No feasible chromatic Dy and coupling proposal')
    dk = None if step is None else step * scales
    return (dk, info) if return_info else dk


def _model_objective(ev, vector, total):
    """Score normalized cache rows for predicted trials."""
    n = ev.n_objectives
    residual = vector[:n] - ev.target[:n]
    ridge = ev.knob_regularization_weight
    return float(residual @ residual + ridge**2 * (total @ total))


def skew_preservation_settings(settings, incoming):
    """Freeze the skew guard at the measured waist, keeping the 101 targets intact."""
    alpha = incoming['max_ip_alpha']
    beta = incoming['max_ip_beta_relative_error']
    require_finite([alpha, beta], 'incoming waist')
    return replace(settings,
        waist_alpha_tolerance=max(settings.waist_alpha_tolerance, alpha) + .001,
        waist_beta_relative_tolerance=max(settings.waist_beta_relative_tolerance, beta) + .0001)


def validate_skew_checkpoint(correction, candidate, settings):
    """Check the saved skew machine without disturbing the retained optimizer or line."""
    feedback = correction.feedback
    baseline = feedback.base
    fit = correction.fit
    ev = copy(correction)
    ref = correction.reference
    ev.readback(load_correction_line(candidate, ref.reference_dir, start=ref.twiss.name[0]))
    # Restore the absolute reporting thresholds for the independent reload.
    ev.settings = settings
    failures = list(dict.fromkeys(correction.result['failures'] + ev.acceptance()))
    errors = feedback.errors(ev.last_twiss)
    tunes = [ev.last_twiss.qx - baseline.qx, ev.last_twiss.qy - baseline.qy]
    if not np.isfinite([*errors.values(), *tunes]).all():
        raise ValueError('Nonfinite orbit or tunes after reload')
    if not all(x <= fit.feedback.orbit_tolerance_m for x in errors.values()):
        failures.append(f'Reloaded orbit RMS exceeds {fit.feedback.orbit_tolerance_m * 1e9:g} nm')
    if not all(abs(x) <= fit.feedback.tune_tolerance for x in tunes):
        failures.append(f'Reloaded tune error exceeds {fit.feedback.tune_tolerance:g}')
    return dict(metrics=ev.metrics(), target_met=not failures, acceptance_failures=failures,
                reload_checked=True, reloaded_orbit_rms_m=errors, reloaded_tune_errors=tunes,
                orbit_tolerance_m=fit.feedback.orbit_tolerance_m,
                tune_tolerance=fit.feedback.tune_tolerance)
