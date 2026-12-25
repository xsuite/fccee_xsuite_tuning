"""Chromatic Dy and coupling correction starting at the IP waist checkpoint.

100c and 101 share one set of target, vary and constraint declarations.
"""
from copy import copy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import xtrack as xt

from constraints import Constraint
from correction import MultiMomentumCorrection
from corr_orbit import rms
from measurement import IPOpticsMeasurement, MultiMomentumAcquisition, MultiMomentumMeasurement
from orbit_tune_feedback import CHROMATIC_FEEDBACK, IPFeedbackSettings, check_inner_feedback
from ip_references import IPS, skew_response_spec
from machine_preparation import load_correction_line
from optics import ip_twiss
from correction_quality import ip_metrics, require_finite


__all__ = [
    'build_chromatic_dy_and_coupling_correction',
    'ChromaticDyAndCouplingCorrection',
    'ChromaticDyAndCouplingSettings',
    'skew_preservation_settings',
    'validate_skew_checkpoint',
]


def build_chromatic_dy_and_coupling_correction(line, reference, feedback, settings, fit, *, response, spec):
    """Check the actual skew layout before binding the nominal response."""
    correction = ChromaticDyAndCouplingCorrection(line, reference, feedback, settings, fit)
    if correction.spec != spec:
        keys = sorted(k for k in set(spec) | set(correction.spec) if correction.spec.get(k) != spec.get(k))
        raise ValueError(f'Chromatic Dy and coupling response metadata mismatch: {keys}')
    optimizer = correction.build_optimizer(
        response, name='Chromatic Dy and coupling', reference_twiss=correction.last_twiss,
        settings=fit, goal=goal)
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

    @property
    def default_gains(self):
        return self.fit.gains

    def __init__(self, line, reference, feedback, settings, fit, *, nominal=False):
        self.line, self.reference, self.orbit_tune_feedback = line, reference, feedback
        self.settings, self.fit, self.nominal = settings, fit, nominal
        obs = reference.bpm_indices
        optics = IPOpticsMeasurement(line, reference.twiss, observation_names=reference.twiss.name[obs])
        vary = build_chromatic_dy_and_coupling_vary(line, reference.twiss)
        self.knobs = [v.name for v in vary]
        initial = self.scan(feedback.base, ideal=nominal)
        entrance = optics.read(initial)
        self.baseline = entrance[0.]
        self.base_off = {d: entrance[d] for d in settings.momentum_offsets}
        if nominal:
            self.clean_off = self.base_off
        else:
            clean = optics.read(MultiMomentumAcquisition(
                {0.: reference.twiss, **reference.off_momentum}, ideal=True))
            self.clean_off = {d: clean[d] for d in self.base_off}
        self.measurement = ChromaticDyAndCouplingMeasurement(self, optics, entrance)
        self.measurement.declare_fit(vary)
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
        self.retain(self.measurement.read(self.scan(sync, ideal=True)))
        self.validate()

    def violations(self, measured):
        return np.array([max(0., _distance(measured.value, g)/g['radius'] - 1.)
                         for g in self.constraints])

    def correction_direction(self, measured, *, return_info=False):
        """Freeze tune splits through both endpoint searches and all gain trials."""
        for d, tw in measured.items():
            self.optimizer.constraints[f'{d:+.4f}'].function.update_tunes(tw)
        step, info = propose(self, measured)
        if step is None and self.fit.bpm_repair_fractions:
            step, info = self.repair_proposal(measured, info)
        if step is None and not return_info:
            raise RuntimeError('No feasible chromatic Dy and coupling proposal')
        return (step, info) if return_info else step

    def correct(self, *, report=None):
        """Start from the retained scan and verify measured C- only after the fit."""
        self._reset_iterations()
        self._started = perf_counter()
        self.validate(self.measured)
        cost = self.objective(self.measured)
        self.fit_failures = self.trial_failures(self.measured)
        result = self._iterate(max_iterations=self.optimizer.settings.max_iterations,
                               initial_objective=cost, report=report)
        verification = self.acceptance(self.measured)
        result.update(fit_failures=self.fit_failures, verification_failures=verification,
                      failures=list(dict.fromkeys(self.fit_failures + verification)),
                      metrics=self.retained_metrics)
        return result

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

    def repair_proposal(self, measured, failure):
        """Temporarily relax only the predicted BPM RDT limits."""
        for fraction in self.fit.bpm_repair_fractions:
            original = {}
            try:
                for constraint in self.optimizer.constraints:
                    if not constraint.tag.endswith(('bpm_f1001', 'bpm_f1010')):
                        continue
                    values = measured.value[constraint.indices]
                    radius = fraction * np.linalg.norm(values - constraint.center)
                    if radius > constraint.limit:
                        original[constraint] = constraint.limit
                        constraint.limit = radius
                if not original:
                    continue
                step, info = propose(self, measured)
            finally:
                for constraint, limit in original.items():
                    constraint.limit = limit
            if step is not None:
                info.update(bpm_repair_fraction=fraction, standard_failure=failure)
                return step, info
        return None, failure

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
        violation = np.linalg.norm(self.violations(candidate))
        previous = np.linalg.norm(self.violations(measured)) if current_failures else 0.
        accepted = improves(current_failures, failures, previous, violation, current_cost, cost)
        if return_info:
            return bool(accepted), dict(objective=cost, metrics=self.metrics(candidate),
                                        failures=failures, violation=violation)
        return bool(accepted)

    def acceptance(self, measured=None, *, verify_c_minus=True):
        if measured is None:
            measured = self.measured
        metrics = self.metrics(measured)
        failures = self.settings.acceptance_failures(metrics)
        if not verify_c_minus:
            failures = [error for error in failures if not error.startswith('c_minus=')]
        for group in self.constraints:
            if group['name'].endswith(('bpm_f1001', 'bpm_f1010')):
                if _distance(measured.value, group) > group['radius'] * (1 + 1e-7):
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
        if not np.isfinite(measured.value).all():
            raise ValueError('Nonfinite optics or coupling')
        # Discontinuous mode assignment has produced implausible tunes on
        # some full-radiation maps. Never score such a trial as an improvement.
        for d, ref in self.clean_off.items():
            tw = measured[d]
            if not all(abs(tw[k] - ref[k]) < .5 for k in ('qx', 'qy')):
                raise ValueError(f'Inconsistent off-momentum modes at {d:+.4f}')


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


def _distance(values, group):
    return np.linalg.norm(values[group['indices']] - group['center'])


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


def skew_probe_sources():
    """Identify the chromatic Dy and coupling model used during calibration."""
    return (ChromaticDyAndCouplingCorrection.__init__, ChromaticDyAndCouplingCorrection.acquire,
            ChromaticDyAndCouplingMeasurement, build_chromatic_dy_and_coupling_targets,
            build_chromatic_dy_and_coupling_vary, build_chromatic_dy_and_coupling_constraints,
            check_inner_feedback)


def goal(optimizer, measured):
    """Include the final C- check, even when gain trials defer it."""
    return not optimizer.correction.acceptance(measured)


def propose(correction, measured):
    """Solve for a physical increment, scaling long repairs to a bounded step."""
    fit = correction.fit

    step, info = _solve_endpoint(correction, measured, fit.step_limit)
    if step is not None:
        return step, info

    # The current optics may be more than one step from feasibility. Keep
    # the same endpoint constraints and apply only a bounded fraction. The
    # line search checks the actual Twiss and the next fit starts there.
    search_bound = 2 * fit.step_limit
    endpoint, retry = _solve_endpoint(correction, measured, search_bound)
    retry.update(first_attempt=info, search_bound=search_bound, step_limit=fit.step_limit)
    if endpoint is None:
        return None, retry
    peak = correction.optimizer.max_scaled_step(endpoint)
    fraction = fit.step_limit / peak if peak > fit.step_limit else 1.
    retry.update(endpoint_max=peak, step_fraction=fraction)
    return fraction * endpoint, retry


def _solve_endpoint(correction, measured, bound):
    """Solve at one bound, checking feasibility before accepting a warning."""
    optimizer = correction.optimizer
    dk, info = correction._constrained_step(measured, max_scaled_step=bound, return_info=True)
    info['active_offsets'] = info.pop('active_constraints')
    if info.get('rejected'):
        info['rejected'] = 'Nonlinear C- constraints'
        return None, info
    if not info['success']:
        # SLSQP sometimes stops on a boundary with a line-search warning.
        # Retain a verified feasible descent direction as a trial only.
        endpoint = measured.value + optimizer.response.matrix @ dk
        feasible = (np.all(np.isfinite(endpoint)) and optimizer.max_scaled_step(dk) <= bound
                    and all(_distance(endpoint, g) <= g['radius'] * (1 + 1e-7)
                            for c in optimizer.constraints if c.kind != 'callable'
                            for g in c.groups()))
        if feasible and correction.predicted_objective(measured, dk, return_change=True) < 0:
            info['fallback'] = 'feasible descent'
            return dk, info
        info['rejected'] = 'No feasible descent step'
        return None, info
    return dk, info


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


# Phase-sensitive C- constraint on cached BPM RDTs (doc/rdt_cminus.tex).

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
