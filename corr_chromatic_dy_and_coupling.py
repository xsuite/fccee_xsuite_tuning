"""Chromatic Dy and coupling correction starting at the IP waist checkpoint.

100c and 101 share one set of target, vary and constraint declarations.
"""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import xtrack as xt

from constraints import Constraint
from correction import MultiMomentumCorrection
from corr_orbit import rms
from measurement import MultiMomentumMeasurement
from orbit_tune_feedback import CHROMATIC_FEEDBACK, IPFeedbackSettings, check_inner_feedback
from ip_references import IPS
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
            raise ValueError('Invalid joint fit settings')


def skew_preservation_settings(settings, incoming):
    """Freeze the skew guard at the measured waist, keeping the 101 targets intact."""
    alpha = incoming['max_ip_alpha']
    beta = incoming['max_ip_beta_relative_error']
    require_finite([alpha, beta], 'incoming waist')
    return replace(settings,
        waist_alpha_tolerance=max(settings.waist_alpha_tolerance, alpha) + .001,
        waist_beta_relative_tolerance=max(settings.waist_beta_relative_tolerance, beta) + .0001)


def build_chromatic_dy_and_coupling_correction(line, reference, feedback, settings, fit, *, response, spec):
    """Preserve the incoming waist during the fit and report against absolute IP goals."""
    guard = skew_preservation_settings(settings, ip_metrics(feedback.base, reference))
    correction = ChromaticDyAndCouplingCorrection(line, reference, feedback, guard, fit)
    correction.ip_settings = settings
    correction.default_gains = fit.gains

    # Check the actual skew layout before binding the nominal response.
    optimizer = correction.build_optimizer(
        response, spec, name='Chromatic Dy and coupling', reference_twiss=correction.last_twiss)

    # Keep the measured limits, then tighten only the optimizer's bound copies.
    correction.constraints = []
    for constraint in optimizer.constraints:
        if constraint.kind == 'callable':
            continue
        correction.constraints.extend(dict(name=constraint.tag, **g) for g in constraint.groups())
        if constraint.tag in ('ip_dy', 'f1001', 'f1010'):
            constraint.limit = constraint.limit * (1 - fit.skew_margin)
    return correction


class ChromaticDyAndCouplingCorrection(MultiMomentumCorrection):
    """Use identical cached rows for the first IP fit and later refinement."""

    refresh_at_start = False  # The waist scan already includes feedback.

    def __init__(self, line, reference, feedback, settings, fit, *, nominal=False):
        self.fit = fit
        super().__init__(line, reference, feedback, settings, nominal=nominal,
                         stage='chromatic_dy_and_coupling', measurement=ChromaticDyAndCouplingMeasurement,
                         vary=build_chromatic_dy_and_coupling_vary(line, reference.twiss))

    def acquire(self, *, ideal=False):
        acquisition = super().acquire(ideal=ideal or self.nominal)
        if not self.feedback.settings.joint:
            # Joint feedback checks its own limits on the synchronous Twiss.
            check_inner_feedback(acquisition.iterations)
        return acquisition

    def correct(self, *, report=None):
        """Start from the retained scan and verify measured C- only after the fit."""
        self._started = perf_counter()
        self.validate_measurement(self.measured)
        self.fit_failures = self.check_goals(self.measured, verify_c_minus=False)
        result = super().correct(report=report)
        verification = self.check_goals(self.measured)
        result.update(fit_failures=self.fit_failures, verification_failures=verification,
                      failures=list(dict.fromkeys(self.fit_failures + verification)),
                      metrics=self.retained_metrics)
        return result

    def _propose(self, measured):
        """Freeze tune splits through both endpoint searches and all gain trials."""
        for d, tw in measured.items():
            self.optimizer.constraints[f'{d:+.4f}'].function.update_tunes(tw)
        step, info = self._search_endpoints(measured)
        if step is None and self.fit.bpm_repair_fractions:
            return self.repair_proposal(measured, info)
        return step, info

    def is_accepted(self, candidate, measured, *, current_cost=None, current_failures=None,
                    return_info=False):
        """Prefer feasibility, then lower cost. Allow bounded progress during repair."""
        self.validate_measurement(candidate)
        if current_cost is None:
            current_cost = self.objective(measured)
        if current_failures is None:
            current_failures = self.check_goals(measured, verify_c_minus=False)
        cost = self.objective(candidate)
        failures = self.check_goals(candidate, verify_c_minus=False)
        violation = np.linalg.norm(self.violations(candidate))
        previous = np.linalg.norm(self.violations(measured)) if current_failures else 0.
        accepted = improves(current_failures, failures, previous, violation, current_cost, cost)
        if return_info:
            return bool(accepted), dict(objective=cost, metrics=self.metrics(candidate),
                                        failures=failures, violation=violation)
        return bool(accepted)

    def check_goals(self, measured=None, *, verify_c_minus=True):
        """Use the same measured limits for a trial, verification and the final report."""
        issues = target_issues('chromatic_dy_and_coupling', self.metrics(measured), self.settings,
                               self.fit, self.metrics(self.entrance), verify_c_minus=verify_c_minus)
        return [_failure_message(issue) for issue in issues]

    def validate_measurement(self, measured=None):
        measured = self.measured if measured is None else measured
        if not np.isfinite(measured.value).all():
            raise ValueError('Nonfinite optics or coupling')
        # Discontinuous mode assignment has produced implausible tunes on
        # some full-radiation maps. Never score such a trial as an improvement.
        for d, ref in self.clean_off.items():
            tw = measured[d]
            if not all(abs(tw[k] - ref[k]) < .5 for k in ('qx', 'qy')):
                raise ValueError(f'Inconsistent off-momentum modes at {d:+.4f}')

    def validate_checkpoint(self, candidate):
        """Check the saved skew machine without disturbing the retained optimizer or line."""
        check = self._read_checkpoint(candidate)
        check.validate_measurement()
        check.settings = self.ip_settings  # Restore the absolute waist limits for the reload.
        failures = list(dict.fromkeys(self.result['failures'] + check.check_goals()))

        # Use the same feedback check for acceptance, final warnings and recovery.
        tw, base = check.last_twiss, self.feedback.base
        feedback = dict(reload_checked=True, reloaded_orbit_rms_m=self.feedback.errors(tw),
                        reloaded_tune_errors=[tw.qx - base.qx, tw.qy - base.qy],
                        orbit_tolerance_m=self.fit.feedback.orbit_tolerance_m,
                        tune_tolerance=self.fit.feedback.tune_tolerance)
        for issue in reloaded_feedback_issues(feedback):
            if issue['observable'] == 'orbit_rms_m':
                failures.append(f"Reloaded orbit RMS exceeds {issue['limit'] * 1e9:g} nm")
            else:
                failures.append(f"Reloaded tune error exceeds {issue['limit']:g}")
        limits = dict(max_ip_alpha=self.settings.waist_alpha_tolerance,
                      max_ip_beta_relative_error=self.settings.waist_beta_relative_tolerance)
        return dict(metrics=check.metrics(), target_met=not failures, acceptance_failures=failures,
                    waist_preservation_limits=limits, **feedback)

    def _scan_options(self, dk, current_cost):
        """Compare the frozen model and measured coupling at each gain."""
        if current_cost is None:
            return {}
        measured = self.measured
        prediction = self.optimizer.response.matrix @ dk
        phase = {c.tag: c for c in self.optimizer.constraints if c.kind == 'callable'}

        def add_diagnostics(row, trial, candidate):
            gain = row['gain']
            predicted = measured.value + gain * prediction
            row['predicted'] = self.predicted_objective(measured, gain * dk)
            row['predicted_c_minus'] = {
                k: c.evaluate(predicted[c.indices]) for k, c in phase.items()}
            if candidate is not None:
                row['feedback'] = candidate.feedback
                row['measured_c_minus'] = {f'{d:+.4f}': tw.c_minus for d, tw in candidate.items()}

        return dict(current_cost=current_cost, diagnostics=add_diagnostics, current_failures=self.fit_failures)

    def _finish_step(self, row, solver, previous):
        was_feasible = not self.fit_failures
        if row['accepted']:
            self.fit_failures = row['trials'][-1]['failures']
        row.update(solver=solver, failures=self.fit_failures,
                   elapsed_s=perf_counter() - self._started)
        if self.direction is None:
            return 'no_feasible_proposal'
        threshold = self.fit.minimum_relative_improvement * max(1., previous)
        if row['accepted'] and was_feasible and previous - row['objective'] < threshold:
            return 'small_improvement'

    def violations(self, measured):
        return np.array([max(0., _distance(measured.value, g)/g['radius'] - 1.)
                         for g in self.constraints])

    def _search_endpoints(self, measured):
        """Try a longer feasible step only if the standard bound blocks the solve."""
        limit = self.fit.step_limit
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
        endpoint = measured.value + optimizer.response.matrix @ dk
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
        distances = {c: np.linalg.norm(measured.value[c.indices] - c.center)
                     for c in self.optimizer.constraints if c.tag.endswith(('bpm_f1001', 'bpm_f1010'))}
        for fraction in self.fit.bpm_repair_fractions:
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

    def _compute_metrics(self, measured):
        sync = measured[0.]
        bpm, ip = self.reference.bpm_indices, self.reference.ip_indices
        result = chromatic_metrics(measured, self.reference, self.clean_off)
        for d, base in self.base_off.items():
            tw = measured[d]
            result['off_momentum'][f'{d:+.4f}'].update(
                before_c_minus=float(base.c_minus), before_dy_rms_m=rms(base.dy[bpm]),
                max_ip_y_shift_m=float(max(abs(tw.y[ip]-sync.y[ip]))),
                max_ip_f1001=float(max(abs(tw.f1001[ip]))),
                max_ip_f1010=float(max(abs(tw.f1010[ip]))),
                qx=float(tw.qx), qy=float(tw.qy),
                beta_change_rms={k: rms(tw[k][bpm]/base[k][bpm]-1) for k in ('betx', 'bety')})
        return result


# Measurement, knobs, targets and constraints shared by 100c and 101.

class ChromaticDyAndCouplingMeasurement(MultiMomentumMeasurement):
    def declarations(self):
        yield (build_chromatic_dy_and_coupling_targets(self),
               build_chromatic_dy_and_coupling_constraints(self))

    def read(self, acquisition):
        measured = super().read(acquisition)
        rows = acquisition.iterations
        measured.feedback = rows[-1] if rows else None
        if rows and self.evaluation.feedback.settings.joint:
            measured.feedback = dict(rows[-1], tune_iterations=len(rows)-1)
        return measured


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


def build_chromatic_dy_and_coupling_constraints(measurement):
    """Physical bounds before applying prediction margins to the IP skew limits."""
    ev = measurement.evaluation
    settings, fit = ev.settings, ev.fit
    rows = measurement.rows
    limits = measurement.ip_constraints(settings)
    limits.append(Constraint.rms(rows('bpm_dy'), limit=fit.dy_limit_m, tag='bpm_dy'))

    bounds = {d: (a, b) for d, a, b in fit.bpm_rdt_limits}
    for d, tw in [(0., ev.base), *ev.base_off.items()]:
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
        limit = settings.off_c_minus_limit(tw.c_minus) if d else settings.c_minus_tolerance
        phase = BPMCoupling(tw)
        limits.append(Constraint.from_callable(components, function=phase,
            gradient=phase.gradient, upper=limit*(1-fit.phase_margin), tag=f'{d:+.4f}'))
    return limits


def skew_probe_sources():
    """Identify the chromatic Dy and coupling model used during calibration."""
    return (ChromaticDyAndCouplingCorrection.__init__, ChromaticDyAndCouplingCorrection.acquire,
            ChromaticDyAndCouplingMeasurement, build_chromatic_dy_and_coupling_targets,
            build_chromatic_dy_and_coupling_vary, build_chromatic_dy_and_coupling_constraints,
            check_inner_feedback)


def _failure_message(issue):
    name, d = issue['observable'], issue['delta']
    if name in ('bpm_f1001_rms', 'bpm_f1010_rms'):
        prefix = f'off_{d:+.4f}_' if d else ''
        return 'BPM RDT=' + prefix + name.removesuffix('_rms')
    if name == 'dy_rms_m':
        return 'On-momentum BPM Dy'
    if d:
        label = 'C-' if name == 'c_minus' else name.removesuffix('_rms').replace('_', ' ')
        return f'Off-momentum {label} {d:+.4f}'
    return f"{name}={issue['value']:.6g} exceeds {issue['limit']:.6g}"


def _distance(values, group):
    return np.linalg.norm(values[group['indices']] - group['center'])


def improves(old_failures, failures, old_violation, violation, cost, trial_cost):
    """Never leave feasibility. Until then require progress in physical limits."""
    if not np.isfinite(trial_cost):
        return False
    if not failures:
        return bool(old_failures) or trial_cost < cost
    if not old_failures or not (violation < .999 * old_violation and trial_cost < cost):
        return False

    # Repair may trade skew violations, never introduce a new waist or optics failure.
    allowed = {'c_minus', 'BPM RDT', 'max_ip_f1001', 'max_ip_f1010', 'max_ip_dy_m'}
    allowed.update(f.partition('=')[0] for f in old_failures)
    return all(f.partition('=')[0] in allowed for f in failures)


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
