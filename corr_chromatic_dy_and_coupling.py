"""Chromatic Dy and coupling correction starting at the IP waist checkpoint.

100c and 101 share one set of target, vary and constraint declarations.
"""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import xtrack as xt

from constraints import Constraint
from correction import Correction, IP_KNOB_REGULARIZATION_WEIGHT
from correction_optimizer import CorrectionOptimizer
from corr_orbit import rms
from measurement import MultiMomentumMeasurement
from orbit_tune_feedback import CHROMATIC_FEEDBACK, IPFeedbackSettings, check_inner_feedback
from ip_references import IPS, chromatic_response_spec
from correction_quality import chromatic_metrics, ip_metrics, reloaded_feedback_issues, require_finite, target_issues


__all__ = [
    'ChromaticDyAndCouplingSettings',
    'build_chromatic_dy_and_coupling_correction',
    'ChromaticDyAndCouplingCorrection',
    'skew_preservation_settings',
]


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
            raise ValueError('Invalid chromatic Dy and coupling settings')


def skew_preservation_settings(ip_settings, incoming):
    """Freeze the skew guard at the measured waist, keeping the 101 targets intact."""
    alpha = incoming['max_ip_alpha']
    beta = incoming['max_ip_beta_relative_error']
    require_finite([alpha, beta], 'incoming waist')
    return replace(ip_settings,
        waist_alpha_tolerance=max(ip_settings.waist_alpha_tolerance, alpha) + .001,
        waist_beta_relative_tolerance=max(ip_settings.waist_beta_relative_tolerance, beta) + .0001)


def build_chromatic_dy_and_coupling_correction(line, reference, feedback, ip_settings, settings, *, response, spec):
    """Preserve the incoming waist during the fit and report against absolute IP goals."""
    correction = ChromaticDyAndCouplingCorrection(line, reference, feedback, ip_settings, settings, spec=spec)

    # Use the same targets, constraints and knobs as the nominal probes.
    correction.optimizer = CorrectionOptimizer(
        line=line, name='Chromatic Dy and coupling', reference_twiss=correction.initial.twiss, settings=settings,
        vary=correction.vary, targets=correction.targets, constraints=correction.constraints,
        action_results={correction.measurement: correction.initial},
        goal=lambda opt, measured: not correction.check_goals(measured),
        compute_metrics=lambda opt, measured: correction.metrics(measured))
    correction.optimizer.set_scaled_response(response['matrix'], correction.measurement.readings,
                                             correction.measurement.scales)

    # Keep the measured limits, then tighten only the optimizer's bound copies.
    correction.constraint_groups = []
    for constraint in correction.optimizer.constraints:
        if constraint.kind == 'callable':
            continue
        correction.constraint_groups.extend(dict(name=constraint.tag, **g) for g in constraint.groups())
        if constraint.tag in ('ip_dy', 'f1001', 'f1010'):
            constraint.limit = constraint.limit * (1 - settings.skew_margin)
    return correction


# Measurement and fit declarations shared by preparation and commissioning.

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


def build_chromatic_dy_and_coupling_targets(measurement, ip_settings):
    """Fit physical readings with weight 1/scale. Preserve the incoming BPM Dy."""
    ref = measurement.reference
    bpm, norm = ref.bpm_indices, ref.bpm_norm
    beta = ref.twiss.bety[ref.ip_indices]
    emittance = ip_settings.vertical_reference_emittance
    targets = measurement.targets
    objective = measurement.on_momentum_targets(match_ip=True)
    for d in measurement.momentum_offsets:
        clean = measurement.reference_optics[d]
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


def build_chromatic_dy_and_coupling_constraints(measurement, settings, ip):
    """Physical bounds before applying prediction margins to the IP skew limits."""
    rows = measurement.targets
    limits = measurement.ip_constraints(ip)
    limits.append(Constraint.rms(rows('bpm_dy'), limit=settings.dy_limit_m, tag='bpm_dy'))

    bounds = {d: (a, b) for d, a, b in settings.bpm_rdt_limits}
    for d, tw in measurement.initial.items():
        prefix = f'off_{d:+.4f}_' if d else ''
        if abs(d) not in bounds:
            raise ValueError(f'Missing BPM RDT limits at {d:+.4f}')
        components = []
        for key, limit in zip(('f1001', 'f1010'), bounds[abs(d)]):
            name = prefix+'bpm_'+key
            pair = rows(name+'_real') + rows(name+'_imag')
            # RMS of a complex RDT divides by the number of BPMs.
            limits.append(Constraint.norm(pair, limit=limit*measurement.reference.bpm_norm, tag=name))
            components.extend(pair)
        limit = ip.off_c_minus_limit(tw.c_minus) if d else ip.c_minus_tolerance
        phase = BPMCoupling(tw)
        limits.append(Constraint.from_callable(components, function=phase,
            gradient=phase.gradient, upper=limit*(1-settings.phase_margin), tag=f'{d:+.4f}'))
    return limits


def improves(previous, trial, old_violation, violation, cost, trial_cost):
    """Prefer feasibility. During repair, require lower cost and less violation."""
    if not np.isfinite(trial_cost):
        return False
    if not trial:
        return bool(previous) or trial_cost < cost
    if not previous or not (violation < .999 * old_violation and trial_cost < cost):
        return False

    # Skew errors can trade against each other. A new waist or optics miss
    # is forbidden even if the same observable already failed at another offset.
    allowed = {(issue['observable'], issue['delta']) for issue in previous}
    allowed.update((name, 0.) for name in ('c_minus', 'max_ip_f1001', 'max_ip_f1010', 'max_ip_dy_m'))
    return all(issue['observable'] in ('bpm_f1001_rms', 'bpm_f1010_rms')
               or (issue['observable'], issue['delta']) in allowed for issue in trial)


class ChromaticDyAndCouplingCorrection(Correction):
    """Use identical cached rows for the first IP fit and later refinement."""

    knob_regularization_weight = IP_KNOB_REGULARIZATION_WEIGHT
    trial_errors = (ValueError, RuntimeError)
    retry_set_errors = False
    error_format = staticmethod(repr)

    def __init__(self, line, reference, feedback, ip_settings, settings, *, nominal=False, spec=None):
        self.default_gains = settings.gains
        self.preservation_limits = ip_settings if nominal else skew_preservation_settings(
            ip_settings, ip_metrics(feedback.base, reference))
        self.line, self.reference, self.orbit_tune_feedback = line, reference, feedback
        self.settings, self.ip_settings = settings, ip_settings
        self.momentum_offsets = tuple(ip_settings.momentum_offsets)

        # Select the knobs before acquiring their initial values and optics.
        self.vary = build_chromatic_dy_and_coupling_vary(line, reference.twiss)
        self.knobs = [v.name for v in self.vary]
        measurement = self.measurement = MultiMomentumMeasurement(
            line, reference, feedback, offsets=self.momentum_offsets, knobs=self.knobs, nominal=nominal,
            check_feedback=None if feedback.settings.joint else check_inner_feedback)
        self.reference_optics = measurement.reference_optics

        # Declare the objective and physical bounds before applying solver margins.
        self.targets = build_chromatic_dy_and_coupling_targets(measurement, ip_settings)
        self.constraints = build_chromatic_dy_and_coupling_constraints(measurement, settings, self.preservation_limits)
        self.retain_initial(measurement.initial_reading())
        self.spec = chromatic_response_spec(self, 'chromatic_dy_and_coupling', spec)

    def set(self, values):
        self.feedback.reset()
        self.line.set(self.knobs, values)

    def measure(self, *, ideal=False):
        return self.measurement.measure(ideal=ideal)

    # Measured goals and acceptance

    def check_goals(self, measured=None, *, verify_c_minus=True, absolute=False):
        """Return measured issues against the incoming waist or the absolute IP limits."""
        limits = self.ip_settings if absolute else self.preservation_limits
        return target_issues('chromatic_dy_and_coupling', self.metrics(measured), limits,
                             self.settings, self.metrics(self.initial), verify_c_minus=verify_c_minus)

    def is_accepted(self, candidate, measured, *, current_cost=None, current_issues=None,
                    return_info=False):
        """Prefer feasibility, then lower cost. Allow bounded progress during repair."""
        self.validate_measurement(candidate)
        if current_cost is None:
            current_cost = self.objective(measured)
        if current_issues is None:
            current_issues = self.check_goals(measured, verify_c_minus=False)
        cost = self.objective(candidate)
        failures = self.check_goals(candidate, verify_c_minus=False)
        violation = np.linalg.norm(self.violations(candidate))
        previous = np.linalg.norm(self.violations(measured)) if current_issues else 0.
        accepted = improves(current_issues, failures, previous, violation, current_cost, cost)
        if return_info:
            return bool(accepted), dict(objective=cost, metrics=self.metrics(candidate),
                                        failures=failures, violation=violation)
        return bool(accepted)

    def validate_measurement(self, measured=None):
        measured = self.measured if measured is None else measured
        if not np.isfinite(measured.value).all():
            raise ValueError('Nonfinite optics or coupling')
        # Discontinuous mode assignment has produced implausible tunes on
        # some full-radiation maps. Never score such a trial as an improvement.
        for d in self.momentum_offsets:
            tw, ref = measured[d], self.reference_optics[d]
            if not all(abs(tw[k] - ref[k]) < .5 for k in ('qx', 'qy')):
                raise ValueError(f'Inconsistent off-momentum modes at {d:+.4f}')

    def validate_checkpoint(self, candidate):
        """Check the saved skew machine without disturbing the retained optimizer or line."""
        measured = self.measurement.measure_checkpoint(candidate)
        self.validate_measurement(measured)
        failures = self.result['failures'] + self.check_goals(measured, absolute=True)

        # Use the same feedback check for acceptance, final warnings and recovery.
        tw, base = measured.twiss, self.feedback.base
        feedback = dict(reload_checked=True, reloaded_orbit_rms_m=self.feedback.errors(tw),
                        reloaded_tune_errors=[tw.qx - base.qx, tw.qy - base.qy],
                        orbit_tolerance_m=self.settings.feedback.orbit_tolerance_m,
                        tune_tolerance=self.settings.feedback.tune_tolerance)
        failures.extend(reloaded_feedback_issues(feedback))
        limits = dict(max_ip_alpha=self.preservation_limits.waist_alpha_tolerance,
                      max_ip_beta_relative_error=self.preservation_limits.waist_beta_relative_tolerance)
        return dict(metrics=self.metrics(measured), target_met=not failures, acceptance_failures=failures,
                    waist_preservation_limits=limits, **feedback)

    def metrics(self, measured=None):
        measured = self.measured if measured is None else measured
        if measured.metrics is not None:
            return measured.metrics

        sync = measured[0.]
        bpm, ip = self.reference.bpm_indices, self.reference.ip_indices
        result = chromatic_metrics(measured, self.reference, self.reference_optics)
        for d in self.momentum_offsets:
            tw, base = measured[d], self.initial[d]
            result['off_momentum'][f'{d:+.4f}'].update(
                before_c_minus=float(base.c_minus), before_dy_rms_m=rms(base.dy[bpm]),
                max_ip_y_shift_m=float(max(abs(tw.y[ip]-sync.y[ip]))),
                max_ip_f1001=float(max(abs(tw.f1001[ip]))),
                max_ip_f1010=float(max(abs(tw.f1010[ip]))),
                qx=float(tw.qx), qy=float(tw.qy),
                beta_change_rms={k: rms(tw[k][bpm]/base[k][bpm]-1) for k in ('betx', 'bety')})
        measured.metrics = result
        return result

    # Iteration, stopping criteria and diagnostics

    def correct(self, *, report=None):
        """Use BPM RDTs for gain selection, then verify C- on the retained machine."""
        self._started = perf_counter()
        self.validate_measurement()
        self.fit_issues = self.check_goals(verify_c_minus=False)
        # The initial waist scan already includes feedback. Verify C- after minimization.
        self._reset_iterations()
        result = self._iterate(max_iterations=self.settings.max_iterations, stop_on_goal=False,
                               initial_objective=self.objective(self.measured), report=report)
        verification = self.check_goals()
        # Report the gain checks first, followed by the independent C- check.
        coupling = [issue for issue in verification if issue['observable'] == 'c_minus']
        result.update(fit_failures=self.fit_issues, verification_failures=verification,
                      failures=self.fit_issues + coupling, metrics=self.retained_metrics)
        return result

    def _finish_step(self, row, solver, previous):
        was_feasible = not self.fit_issues
        if row['accepted']:
            self.fit_issues = row['trials'][-1]['failures']
        row.update(solver=solver, failures=self.fit_issues,
                   elapsed_s=perf_counter() - self._started)
        if self.direction is None:
            return 'no_feasible_proposal'
        threshold = self.settings.minimum_relative_improvement * max(1., previous)
        if row['accepted'] and was_feasible and previous - row['objective'] < threshold:
            return 'small_improvement'

    def _scan_options(self, dk, current_cost):
        """Compare the frozen model and measured coupling at each gain."""
        if current_cost is None:
            return {}
        measured = self.measured
        values = self.optimizer.response_values(measured)
        prediction = self.optimizer.response.matrix @ dk
        phase = {c.tag: c for c in self.optimizer.constraints if c.kind == 'callable'}

        def add_diagnostics(row, trial, candidate):
            gain = row['gain']
            predicted = values + gain * prediction
            row['predicted'] = self.predicted_objective(measured, gain * dk)
            row['predicted_c_minus'] = {
                k: c.evaluate(predicted[c.indices]) for k, c in phase.items()}
            if candidate is not None:
                history = candidate.acquisition.iterations
                row['feedback'] = history[-1] if history else None
                if history and self.feedback.settings.joint:
                    row['feedback'] = dict(history[-1], tune_iterations=len(history)-1)
                row['measured_c_minus'] = {f'{d:+.4f}': tw.c_minus for d, tw in candidate.items()}

        return dict(current_cost=current_cost, diagnostics=add_diagnostics, current_issues=self.fit_issues)

    # Constrained step and skew recovery

    def _propose(self, measured):
        """Freeze tune splits through both endpoint searches and all gain trials."""
        for d, tw in measured.items():
            self.optimizer.constraints[f'{d:+.4f}'].function.update_tunes(tw)
        step, info = self._search_endpoints(measured)
        if step is None and self.settings.bpm_repair_fractions:
            return self.repair_proposal(measured, info)
        return step, info

    def _search_endpoints(self, measured):
        """Try a longer feasible step only if the standard bound blocks the solve."""
        limit = self.settings.step_limit
        step, first = self._solve_endpoint(measured, limit)
        if step is not None:
            return step, first

        # Approach a distant feasible point without exceeding the physical step limit.
        endpoint, info = self._solve_endpoint(measured, 2 * limit)
        info.update(first_attempt=first, search_bound=2 * limit, step_limit=limit)
        if endpoint is None:
            return None, info
        peak = self.optimizer.max_scaled_step(endpoint)
        fraction = limit / peak if peak > limit else 1.
        info.update(endpoint_max=peak, step_fraction=fraction)
        return fraction * endpoint, info

    def _solve_endpoint(self, measured, bound):
        """Solve at one bound, checking feasibility before accepting a warning."""
        optimizer = self.optimizer
        dk, info = self._constrained_step(measured, bound)
        info['active_offsets'] = info.pop('active_constraints')
        if info.get('rejected'):
            info['rejected'] = 'Nonlinear C- constraints'
            return None, info
        if info['success']:
            return dk, info

        # A solver warning is acceptable only for a verified feasible descent step.
        endpoint = optimizer.response_values(measured) + optimizer.response.matrix @ dk
        feasible = (np.all(np.isfinite(endpoint)) and optimizer.max_scaled_step(dk) <= bound
                    and all(_distance(endpoint, g) <= g['radius'] * (1 + 1e-7)
                            for c in optimizer.constraints if c.kind != 'callable'
                            for g in c.groups()))
        if feasible and self.predicted_objective(measured, dk, return_change=True) < 0:
            info['fallback'] = 'feasible descent'
            return dk, info
        info['rejected'] = 'No feasible descent step'
        return None, info

    def repair_proposal(self, measured, failure):
        """Temporarily relax only the predicted BPM RDT limits."""
        values = self.optimizer.response_values(measured)
        distances = {c: np.linalg.norm(values[c.indices] - c.center)
                     for c in self.optimizer.constraints if c.tag.endswith(('bpm_f1001', 'bpm_f1010'))}
        for fraction in self.settings.bpm_repair_fractions:
            original = {c: c.limit for c, distance in distances.items() if fraction * distance > c.limit}
            if not original:
                continue
            try:
                for c in original:
                    c.limit = fraction * distances[c]
                step, info = self._search_endpoints(measured)
            finally:
                for c, limit in original.items():
                    c.limit = limit
            if step is not None:
                info.update(bpm_repair_fraction=fraction, standard_failure=failure)
                return step, info
        return None, failure

    def violations(self, measured):
        values = self.optimizer.response_values(measured)
        return np.array([max(0., _distance(values, g)/g['radius'] - 1.)
                         for g in self.constraint_groups])


def _distance(values, group):
    return np.linalg.norm(values[group['indices']] - group['center'])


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


def skew_probe_sources():
    """Identify the chromatic Dy and coupling model used during calibration."""
    return (ChromaticDyAndCouplingCorrection.__init__,
            ChromaticDyAndCouplingCorrection.set, build_chromatic_dy_and_coupling_targets,
            build_chromatic_dy_and_coupling_vary, build_chromatic_dy_and_coupling_constraints,
            check_inner_feedback)
