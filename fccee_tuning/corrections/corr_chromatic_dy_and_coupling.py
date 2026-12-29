"""Correct vertical dispersion and coupling with skew quadrupoles.

Preserve the incoming waist and orbit. At each momentum, predict C- from
the BPM RDTs and use their measured RMS limits to select a gain.
Check C- on the retained scan and absolute IP goals on the reloaded machine.
"""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import xtrack as xt

from fccee_tuning.corrections.constraints import Constraint
from fccee_tuning.corrections.correction import Correction, IP_KNOB_REGULARIZATION_WEIGHT
from fccee_tuning.corrections.correction_optimizer import CorrectionOptimizer
from fccee_tuning.corrections.corr_orbit import rms
from fccee_tuning.corrections.measurement import MultiMomentumMeasurement
from fccee_tuning.corrections.orbit_tune_feedback import (
    CHROMATIC_FEEDBACK, IPFeedbackSettings, check_inner_feedback)
from fccee_tuning.responses.ip_references import chromatic_response_spec
from fccee_tuning.commissioning.correction_quality import (
    chromatic_metrics, ip_metrics, reloaded_feedback_issues, require_finite, target_issues)


__all__ = [
    'ChromaticDyAndCouplingSettings',
    'build_chromatic_dy_and_coupling_correction',
    'ChromaticDyAndCouplingCorrection',
    'skew_preservation_settings',
]


class ChromaticDyAndCouplingCorrection(Correction):
    """Correct vertical dispersion and coupling on and off momentum with skew quadrupoles.

    The fit protects the incoming waist, orbit and tunes. For each trial,
    set() resets orbit/tune feedback and installs the proposed skew trims.
    measure() then runs feedback and reads all momenta with the same settings.
    """

    knob_regularization_weight = IP_KNOB_REGULARIZATION_WEIGHT
    trial_errors = (ValueError, RuntimeError)
    retry_set_errors = False
    error_format = staticmethod(repr)

    def __init__(self, line, reference, feedback, ip_settings, settings, *, nominal=False, response_spec=None):
        self.default_gains = settings.gains
        self.preservation_limits = ip_settings if nominal else skew_preservation_settings(
            ip_settings=ip_settings,
            incoming=ip_metrics(reading_or_twiss=feedback.incoming_twiss, reference=reference))
        self.line, self.reference, self.orbit_tune_feedback = line, reference, feedback
        self.settings, self.ip_settings = settings, ip_settings
        self.momentum_offsets = tuple(ip_settings.momentum_offsets)

        # Vary skew trims, scaled by the beta functions at the first magnet in each family.
        coupling = line.metadata['correction_knobs']['coupling']
        reference_twiss = reference.twiss
        self.vary = []
        for knob, group in zip(coupling['knobs'], coupling['magnet_groups'], strict=True):
            magnet = group[0]
            if magnet.startswith(('sdy', 'sdm', 'sfm', 'sfx', 'scrab')):
                scale = 1e-3 / np.sqrt(reference_twiss['betx', magnet] * reference_twiss['bety', magnet])
                self.vary.append(xt.Vary(knob, weight=scale, step=.25*scale))
        self.knobs = [v.name for v in self.vary]

        measurement = self.measurement = MultiMomentumMeasurement(
            line=line, reference=reference, feedback=feedback,
            offsets=self.momentum_offsets, knobs=self.knobs,
            check_feedback=None if feedback.settings.joint else check_inner_feedback)

        # Reuse the waist checkpoint without rerunning orbit/tune feedback.
        acquisition = measurement.scan(on_momentum_twiss=feedback.incoming_twiss, ideal=nominal)
        initial_reading = measurement.read(acquisition=acquisition)
        self.retain_initial(reading=initial_reading)
        if nominal:
            reference.off_momentum_twiss = self.initial_reading.off_momentum_twiss
            self.reference_reading = self.initial_reading
        else:
            self.reference_reading = measurement.read_reference()

        target = measurement.target
        ip, bpm, norm = reference.ip_indices, reference.bpm_indices, reference.bpm_norm

        # On momentum, preserve tunes and BPM optics, restore the design waist and
        # drive coupling and IP vertical dispersion to zero.
        incoming = self.initial_reading[0.]
        self.targets = [
            target(lambda reading: [reading[0.].qx, reading[0.].qy],
                   value=[incoming.qx, incoming.qy], weight=1/1e-4, tag='tunes'),
            target(lambda reading: reading[0.].x[bpm],
                   value=incoming.x[bpm], weight=1/(2e-6*norm), tag='bpm_x'),
            target(lambda reading: reading[0.].y[bpm],
                   value=incoming.y[bpm], weight=1/(2e-6*norm), tag='bpm_y'),
            target(lambda reading: np.log(reading[0.].betx[bpm]),
                   value=np.log(incoming.betx[bpm]), weight=1/(.01*norm), tag='bpm_log_betx'),
            target(lambda reading: np.log(reading[0.].bety[bpm]),
                   value=np.log(incoming.bety[bpm]), weight=1/(.01*norm), tag='bpm_log_bety'),
            target(lambda reading: reading[0.].mux[bpm],
                   value=incoming.mux[bpm], weight=1/(1e-3*norm), tag='bpm_mux'),
            target(lambda reading: reading[0.].muy[bpm],
                   value=incoming.muy[bpm], weight=1/(1e-3*norm), tag='bpm_muy'),

            target(lambda reading: reading[0.].alfx[ip], value=0., weight=1/.01, tag='ip_alfx'),
            target(lambda reading: reading[0.].alfy[ip], value=0., weight=1/.01, tag='ip_alfy'),
            target(lambda reading: np.log(reading[0.].betx[ip]),
                   value=np.log(reference_twiss.betx[ip]), weight=1/.005, tag='ip_log_betx'),
            target(lambda reading: np.log(reading[0.].bety[ip]),
                   value=np.log(reference_twiss.bety[ip]), weight=1/.005, tag='ip_log_bety'),

            target(lambda reading: reading[0.].f1001.real[ip],
                   value=0., weight=1/3e-4, tag='ip_f1001_real'),
            target(lambda reading: reading[0.].f1001.real[bpm],
                   value=0., weight=1/(2e-3*norm), tag='bpm_f1001_real'),
            target(lambda reading: reading[0.].f1001.imag[ip],
                   value=0., weight=1/3e-4, tag='ip_f1001_imag'),
            target(lambda reading: reading[0.].f1001.imag[bpm],
                   value=0., weight=1/(2e-3*norm), tag='bpm_f1001_imag'),

            target(lambda reading: reading[0.].f1010.real[ip],
                   value=0., weight=1/3e-4, tag='ip_f1010_real'),
            target(lambda reading: reading[0.].f1010.real[bpm],
                   value=0., weight=1/(2e-3*norm), tag='bpm_f1010_real'),
            target(lambda reading: reading[0.].f1010.imag[ip],
                   value=0., weight=1/3e-4, tag='ip_f1010_imag'),
            target(lambda reading: reading[0.].f1010.imag[bpm],
                   value=0., weight=1/(2e-3*norm), tag='bpm_f1010_imag'),

            target(lambda reading: reading[0.].dy[ip], value=0., weight=1/1e-6, tag='ip_dy'),
            target(lambda reading: reading[0.].dpy[ip], value=0., weight=1/1e-4, tag='ip_dpy'),
            target(lambda reading: reading[0.].dy[bpm],
                   value=incoming.dy[bpm], weight=1/(1e-4*norm), tag='bpm_dy'),
        ]

        # Off momentum, measure IP shifts from the synchronous orbit in half beam sizes.
        beta = reference_twiss.bety[ip]
        emittance = ip_settings.vertical_reference_emittance
        sigma_y = np.sqrt(beta * emittance)
        sigma_py = np.sqrt(emittance / beta)
        for d in self.momentum_offsets:
            reference_reading = self.reference_reading[d]
            prefix = f'off_{d:+.4f}_'
            self.targets.extend([
                target(lambda reading, d=d: reading[d].dy[bpm], value=0., weight=1/(.003*norm), tag=prefix+'dy'),
                target(lambda reading, d=d: reading[d].y[ip] - reading[0.].y[ip], value=0., weight=1/(.5*sigma_y),
                       labels=reference_twiss.name[ip], tag=prefix+'ip_y'),
                target(lambda reading, d=d: reading[d].py[ip] - reading[0.].py[ip], value=0., weight=1/(.5*sigma_py),
                       labels=reference_twiss.name[ip], tag=prefix+'ip_py'),

                target(lambda reading, d=d: reading[d].f1001.real[ip],
                       value=0., weight=1/.003, tag=prefix+'ip_f1001_real'),
                target(lambda reading, d=d: reading[d].f1001.real[bpm],
                       value=0., weight=1/(.003*norm), tag=prefix+'bpm_f1001_real'),
                target(lambda reading, d=d: reading[d].f1001.imag[ip],
                       value=0., weight=1/.003, tag=prefix+'ip_f1001_imag'),
                target(lambda reading, d=d: reading[d].f1001.imag[bpm],
                       value=0., weight=1/(.003*norm), tag=prefix+'bpm_f1001_imag'),

                target(lambda reading, d=d: reading[d].f1010.real[ip],
                       value=0., weight=1/.003, tag=prefix+'ip_f1010_real'),
                target(lambda reading, d=d: reading[d].f1010.real[bpm],
                       value=0., weight=1/(.003*norm), tag=prefix+'bpm_f1010_real'),
                target(lambda reading, d=d: reading[d].f1010.imag[ip],
                       value=0., weight=1/.003, tag=prefix+'ip_f1010_imag'),
                target(lambda reading, d=d: reading[d].f1010.imag[bpm],
                       value=0., weight=1/(.003*norm), tag=prefix+'bpm_f1010_imag'),

                target(lambda reading, d=d: np.log(reading[d].betx[bpm]),
                       value=np.log(reference_reading.betx[bpm]), weight=1/(.01*norm), tag=prefix+'log_betx'),
                target(lambda reading, d=d: np.log(reading[d].bety[bpm]),
                       value=np.log(reference_reading.bety[bpm]), weight=1/(.01*norm), tag=prefix+'log_bety'),
            ])

        # Protect the incoming waist and bound on-momentum dispersion and coupling.
        # Some targets are used in both the objective and the constraints.
        target_by_tag = {t.tag: t for t in self.targets}
        limits = self.preservation_limits.limits()
        alpha_limit = limits['max_ip_alpha']
        ip_dy_limit = limits['max_ip_dy_m']

        # Convert the relative IP beta tolerance to bounds on log beta.
        beta_tolerance = limits['max_ip_beta_relative_error']
        if beta_tolerance < 1:
            min_log_betx = np.log(reference_twiss.betx[ip] * (1 - beta_tolerance))
            min_log_bety = np.log(reference_twiss.bety[ip] * (1 - beta_tolerance))
        else:
            # A relative tolerance of 100% or more leaves no positive lower bound.
            min_log_betx = min_log_bety = np.log(np.finfo(float).tiny)
        max_log_betx = np.log(reference_twiss.betx[ip] * (1 + beta_tolerance))
        max_log_bety = np.log(reference_twiss.bety[ip] * (1 + beta_tolerance))

        self.constraints = [
            Constraint.bounds(targets=target_by_tag['ip_alfx'],
                              lower=-alpha_limit, upper=alpha_limit, tag='ip_alfx'),
            Constraint.bounds(targets=target_by_tag['ip_alfy'],
                              lower=-alpha_limit, upper=alpha_limit, tag='ip_alfy'),

            Constraint.bounds(targets=target_by_tag['ip_log_betx'],
                              lower=min_log_betx, upper=max_log_betx, tag='ip_log_betx'),
            Constraint.bounds(targets=target_by_tag['ip_log_bety'],
                              lower=min_log_bety, upper=max_log_bety, tag='ip_log_bety'),

            Constraint.bounds(targets=target_by_tag['ip_dy'],
                              lower=-ip_dy_limit, upper=ip_dy_limit, tag='ip_dy'),
            Constraint.norm(targets=[target_by_tag['ip_f1001_real'], target_by_tag['ip_f1001_imag']],
                            limit=limits['max_ip_f1001'], per_component=True, tag='f1001'),
            Constraint.norm(targets=[target_by_tag['ip_f1010_real'], target_by_tag['ip_f1010_imag']],
                            limit=limits['max_ip_f1010'], per_component=True, tag='f1010'),
            Constraint.rms(targets=target_by_tag['bpm_dy'], limit=settings.dy_limit_m, tag='bpm_dy'),
        ]

        # At each momentum the same four BPM vectors give two RMS bounds and the C- prediction.
        limits_by_offset = {offset: (f1001, f1010) for offset, f1001, f1010 in settings.bpm_rdt_limits}
        self.bpm_coupling = {}
        c_minus = {}
        for d in (0., *self.momentum_offsets):
            if abs(d) not in limits_by_offset:
                raise ValueError(f'Missing BPM RDT limits at {d:+.4f}')
            f1001_limit, f1010_limit = limits_by_offset[abs(d)]
            prefix = f'off_{d:+.4f}_' if d else ''
            bpm_f1001 = [target_by_tag[prefix+'bpm_f1001_real'], target_by_tag[prefix+'bpm_f1001_imag']]
            bpm_f1010 = [target_by_tag[prefix+'bpm_f1010_real'], target_by_tag[prefix+'bpm_f1010_imag']]

            initial_reading = self.initial_reading[d]
            c_minus_from_bpm_rdts = BPMCoupling(reading=initial_reading)
            self.bpm_coupling[d] = c_minus_from_bpm_rdts
            if d:
                c_minus_limit = self.preservation_limits.off_c_minus_limit(incoming=initial_reading.c_minus)
            else:
                c_minus_limit = self.preservation_limits.c_minus_tolerance
            c_minus[d] = Constraint.nonlinear(
                targets=bpm_f1001 + bpm_f1010,
                function=c_minus_from_bpm_rdts,
                gradient=c_minus_from_bpm_rdts.gradient,
                upper=c_minus_limit*(1-settings.phase_margin), tag=prefix+'c_minus')

            self.constraints.extend([
                Constraint.norm(targets=bpm_f1001, limit=f1001_limit*norm, tag=prefix+'bpm_f1001'),
                Constraint.norm(targets=bpm_f1010, limit=f1010_limit*norm, tag=prefix+'bpm_f1010'),
                c_minus[d],
            ])

        self.optimizer = CorrectionOptimizer(
            line=line, name='Chromatic Dy and coupling', reference_twiss=self.initial_reading.twiss, settings=settings,
            vary=self.vary, targets=self.targets, constraints=self.constraints,
            action_results={measurement: self.initial_reading},
            goal=lambda opt, reading: not self.check_goals(reading),
            compute_metrics=lambda opt, reading: self.metrics(reading))
        # Keep the optimizer's bound copies for predictions in response row order.
        bound = dict(zip(self.constraints, self.optimizer.constraints, strict=True))
        self.c_minus_constraints = {d: bound[c] for d, c in c_minus.items()}
        self.response_spec = chromatic_response_spec(
            correction=self, stage='chromatic_dy_and_coupling', saved=response_spec)

    def correct(self, *, report=None):
        """Run the skew correction on the live line and return the fit results.

        Each iteration keeps the first acceptable gain or restores the previous
        settings. If supplied, report receives each iteration record. The result
        includes the stop reason, final metrics and a separate measured C- check.
        """
        started = perf_counter()
        self.validate_reading()
        self.fit_issues = self.check_goals(verify_c_minus=False)
        self._reset_iterations()
        initial_cost = self.retained_objective = self.objective(self.retained_reading)
        self.retained_metrics = self.metrics(self.retained_reading)

        for iteration in range(self.settings.max_iterations):
            previous = self.retained_objective
            was_feasible = not self.fit_issues
            self.iterations_attempted += 1
            self.direction, solver = self.correction_direction(self.retained_reading, return_info=True)
            if self.direction is None:
                accepted, trials = False, []
            else:
                # Keep the first gain passing is_accepted, or restore trims and feedback.
                accepted, trials = self.scan_gains(dk=self.direction, iteration_cost=previous)

            if accepted:
                self.accepted_steps += 1
                self.fit_issues = trials[-1]['failures']
            row = dict(iteration=iteration, accepted=accepted, accepted_steps=self.accepted_steps,
                       objective=self.retained_objective, metrics=self.retained_metrics,
                       solver=solver, trials=trials, failures=self.fit_issues,
                       elapsed_s=perf_counter() - started)
            self.history.append(row)
            if report is not None:
                report(row)

            if not accepted:
                reason = 'no_feasible_proposal' if self.direction is None else 'stalled'
                break
            # A step that restores feasibility can increase the cost. Continue from it.
            threshold = self.settings.minimum_relative_improvement * max(1., previous)
            if was_feasible and previous - self.retained_objective < threshold:
                reason = 'small_improvement'
                break
        else:
            reason = 'iteration_limit'

        # Gain decisions use the BPM RDTs. Now check measured C- independently.
        result = self._result(initial_objective=initial_cost, reason=reason)
        verification = self.check_goals()
        coupling = [issue for issue in verification if issue['observable'] == 'c_minus']
        result.update(fit_failures=self.fit_issues, verification_failures=verification,
                      failures=self.fit_issues + coupling, metrics=self.retained_metrics)
        return result

    def is_accepted(self, candidate_reading, reading, *, current_cost=None, current_issues=None,
                    return_info=False):
        """Decide whether a measured trial should replace the current reading.

        Prefer a trial that brings all observables within the fit limits. If
        both readings pass, require a lower objective. A partial repair must
        reduce both cost and violation without introducing new waist or optics
        failures. With return_info=True, also return the trial diagnostics.
        """
        self.validate_reading(candidate_reading)
        if current_cost is None:
            current_cost = self.objective(reading)
        if current_issues is None:
            current_issues = self.check_goals(reading, verify_c_minus=False)
        cost = self.objective(candidate_reading)
        failures = self.check_goals(candidate_reading, verify_c_minus=False)
        violation = np.linalg.norm(self.violations(candidate_reading))

        if not np.isfinite(cost):
            accepted = False
        elif not failures:
            # Becoming feasible takes priority over reducing the objective.
            accepted = bool(current_issues) or cost < current_cost
        elif current_issues and cost < current_cost:
            # During partial repair, skew errors may trade against each other.
            # No new waist or optics miss is allowed at any momentum.
            previous = np.linalg.norm(self.violations(reading))
            allowed = {(issue['observable'], issue['delta']) for issue in current_issues}
            allowed.update((name, 0.) for name in ('c_minus', 'max_ip_f1001', 'max_ip_f1010', 'max_ip_dy_m'))
            accepted = violation < .999 * previous and all(
                issue['observable'] in ('bpm_f1001_rms', 'bpm_f1010_rms')
                or (issue['observable'], issue['delta']) in allowed for issue in failures)
        else:
            accepted = False

        if return_info:
            return bool(accepted), dict(objective=cost, metrics=self.metrics(candidate_reading),
                                        failures=failures, violation=violation)
        return bool(accepted)

    def correction_direction(self, reading, *, return_info=False):
        """Compute proposed skew trim increments from a scan without applying them.

        Use the cached response for a constrained least-squares step. Hold
        each measured tune split fixed for C- predictions through the gain scan.

        With return_info=True, return (step, solver_info) and use None for
        the step if the search fails. Otherwise a failed search raises RuntimeError.
        """
        for d, c_minus_from_bpm_rdts in self.bpm_coupling.items():
            c_minus_from_bpm_rdts.update_tunes(reading=reading[d])
        step, info = self._search_endpoints(reading=reading)
        if step is None and self.settings.bpm_repair_fractions:
            step, info = self.repair_proposal(reading=reading, failure=info)
        if step is None:
            if return_info:
                return None, info
            raise RuntimeError(f'No feasible {self.optimizer.name} proposal')
        if not np.all(np.isfinite(step)):
            raise ValueError('Non-finite correction direction')
        return (step, info) if return_info else step

    # Measured limits and independent checkpoint validation

    def check_goals(self, reading=None, *, verify_c_minus=True, absolute=False):
        """List the limits exceeded by the supplied scan or the retained scan.

        The default waist limits account for the incoming error. Set absolute=True
        to check the design tolerances. Gain trials use verify_c_minus=False
        to defer the measured C- check while enforcing the BPM RDT limits.
        """
        limits = self.ip_settings if absolute else self.preservation_limits
        return target_issues(
            stage='chromatic_dy_and_coupling', metrics=self.metrics(reading), ip=limits,
            skew_settings=self.settings, waist=self.metrics(self.initial_reading),
            verify_c_minus=verify_c_minus)

    def validate_reading(self, reading=None):
        """Reject scans with nonfinite observables or inconsistent off-momentum tunes.

        Raise ValueError if any response row is nonfinite or if an off-momentum
        tune differs from its reference by half a tune unit or more.
        """
        reading = self.retained_reading if reading is None else reading
        if not np.isfinite(self.optimizer.response_values(reading)).all():
            raise ValueError('Nonfinite optics or coupling')
        # Discontinuous mode assignment has produced implausible tunes on
        # some full-radiation maps. Never score such a trial as an improvement.
        for d in self.momentum_offsets:
            offset_reading, reference_reading = reading[d], self.reference_reading[d]
            if not all(abs(offset_reading[k] - reference_reading[k]) < .5 for k in ('qx', 'qy')):
                raise ValueError(f'Inconsistent off-momentum modes at {d:+.4f}')

    def validate_checkpoint(self, checkpoint_path):
        """Reload the saved machine on a separate line and return its acceptance report.

        Combine failures from the fit with the absolute IP checks and the
        orbit and tune errors measured after reload. Leave the live line and
        retained reading unchanged.
        """
        reloaded_reading = self.measurement.measure_checkpoint(checkpoint_path=checkpoint_path)
        self.validate_reading(reloaded_reading)
        failures = self.result['failures'] + self.check_goals(reloaded_reading, absolute=True)

        # Use the same feedback check for acceptance, final warnings and recovery.
        reloaded_twiss, incoming_twiss = reloaded_reading.twiss, self.feedback.incoming_twiss
        feedback = dict(reload_checked=True, reloaded_orbit_rms_m=self.feedback.errors(reloaded_twiss),
                        reloaded_tune_errors=[reloaded_twiss.qx - incoming_twiss.qx,
                                              reloaded_twiss.qy - incoming_twiss.qy],
                        orbit_tolerance_m=self.settings.feedback.orbit_tolerance_m,
                        tune_tolerance=self.settings.feedback.tune_tolerance)
        failures.extend(reloaded_feedback_issues(feedback))
        limits = dict(max_ip_alpha=self.preservation_limits.waist_alpha_tolerance,
                      max_ip_beta_relative_error=self.preservation_limits.waist_beta_relative_tolerance)
        return dict(metrics=self.metrics(reloaded_reading), target_met=not failures, acceptance_failures=failures,
                    waist_preservation_limits=limits, **feedback)

    def metrics(self, reading=None):
        """Return IP and BPM diagnostics for each momentum, cached on the reading.

        Use the retained scan by default. Off-momentum beta errors use the
        design optics, while beta changes use the scan at entry.
        """
        reading = self.retained_reading if reading is None else reading
        if reading.metrics is not None:
            return reading.metrics

        on_momentum = reading[0.]
        bpm, ip = self.reference.bpm_indices, self.reference.ip_indices
        result = chromatic_metrics(
            reading=reading, reference=self.reference, reference_reading=self.reference_reading)
        for d in self.momentum_offsets:
            offset_reading, initial_reading = reading[d], self.initial_reading[d]
            result['off_momentum'][f'{d:+.4f}'].update(
                before_c_minus=float(initial_reading.c_minus), before_dy_rms_m=rms(initial_reading.dy[bpm]),
                max_ip_y_shift_m=float(max(abs(offset_reading.y[ip]-on_momentum.y[ip]))),
                max_ip_f1001=float(max(abs(offset_reading.f1001[ip]))),
                max_ip_f1010=float(max(abs(offset_reading.f1010[ip]))),
                qx=float(offset_reading.qx), qy=float(offset_reading.qy),
                beta_change_rms={k: rms(offset_reading[k][bpm]/initial_reading[k][bpm]-1) for k in ('betx', 'bety')})
        reading.metrics = result
        return result

    # Gain trials and prediction diagnostics

    def set(self, values):
        self.feedback.reset()
        self.line.set(self.knobs, values)

    def measure(self, *, ideal=False):
        """Run orbit/tune feedback and return a fresh scan without retaining it."""
        return self.measurement.measure(ideal=ideal)

    def _scan_options(self, dk, current_cost):
        """Return the gain scan's acceptance inputs and callback for logging cost and C-."""
        if current_cost is None:
            return {}
        reading = self.retained_reading
        values = self.optimizer.response_values(reading)
        prediction = self.optimizer.response.matrix @ dk

        def add_diagnostics(row, trial, candidate_reading):
            gain = row['gain']
            predicted = values + gain * prediction
            row['predicted'] = self.predicted_objective(reading=reading, dk=gain * dk)
            row['predicted_c_minus'] = {
                f'{d:+.4f}': c.evaluate(predicted[c.indices]) for d, c in self.c_minus_constraints.items()}
            if candidate_reading is not None:
                history = candidate_reading.acquisition.feedback_history
                row['feedback'] = history[-1] if history else None
                if history and self.feedback.settings.joint:
                    row['feedback'] = dict(history[-1], tune_iterations=len(history)-1)
                row['measured_c_minus'] = {
                    f'{d:+.4f}': offset_reading.c_minus for d, offset_reading in candidate_reading.items()}

        return dict(current_cost=current_cost, diagnostics=add_diagnostics, current_issues=self.fit_issues)

    # Constrained step and skew recovery

    def _search_endpoints(self, reading):
        """Find a skew trim step within the configured limit and return solver details.

        If the first solve fails, search up to twice the limit for a feasible
        endpoint. Scale the step back to the original limit before testing gains.
        """
        limit = self.settings.step_limit
        step, first = self._solve_endpoint(reading=reading, bound=limit)
        if step is not None:
            return step, first

        # Approach a distant feasible point without exceeding the physical step limit.
        endpoint, info = self._solve_endpoint(reading=reading, bound=2 * limit)
        info.update(first_attempt=first, search_bound=2 * limit, step_limit=limit)
        if endpoint is None:
            return None, info
        peak = self.optimizer.max_scaled_step(endpoint)
        fraction = limit / peak if peak > limit else 1.
        info.update(endpoint_max=peak, step_fraction=fraction)
        return fraction * endpoint, info

    def _solve_endpoint(self, reading, bound):
        """Solve for skew trim increments with a bound on each scaled knob change.

        Return the step and solver diagnostics, or (None, diagnostics) on
        rejection. After a solver warning, keep the step only if it passes
        the feasibility checks and reduces the predicted objective.
        """
        optimizer = self.optimizer
        dk, info = optimizer.compute_constrained_lstsq_step(
            action_results=[reading], max_scaled_step=bound, return_info=True,
            **self._fit_options(reading))
        if info.get('rejected'):
            return None, info
        if info['success']:
            return dk, info

        # A solver warning is acceptable only for a verified feasible descent step.
        endpoint = optimizer.response_values(reading) + optimizer.response.matrix @ dk
        feasible = (np.all(np.isfinite(endpoint)) and optimizer.max_scaled_step(dk) <= bound
                    and all(_distance(endpoint, g) <= g['radius'] * (1 + 1e-7)
                            for c in optimizer.constraints if c.kind != 'nonlinear'
                            for g in c.groups()))
        if feasible and self.predicted_objective(reading=reading, dk=dk, return_change=True) < 0:
            info['fallback'] = 'feasible descent'
            return dk, info
        info['rejected'] = 'No feasible descent step'
        return None, info

    def repair_proposal(self, reading, failure):
        """Retry a failed skew step search with relaxed BPM RDT limits.

        Try the configured fractions of the current RDT norms in order.
        Restore the original prediction limits after each attempt. Return
        the first step and its diagnostics, or (None, failure) if all retries fail.
        """
        values = self.optimizer.response_values(reading)
        distances = {c: np.linalg.norm(values[c.indices] - c.center)
                     for c in self.optimizer.constraints if c.tag.endswith(('bpm_f1001', 'bpm_f1010'))}
        for fraction in self.settings.bpm_repair_fractions:
            original = {c: c.limit for c, distance in distances.items() if fraction * distance > c.limit}
            if not original:
                continue
            try:
                for c in original:
                    c.limit = fraction * distances[c]
                step, info = self._search_endpoints(reading=reading)
            finally:
                for c, limit in original.items():
                    c.limit = limit
            if step is not None:
                info.update(bpm_repair_fraction=fraction, standard_failure=failure)
                return step, info
        return None, failure

    def violations(self, reading):
        """Return a vector of fractional limit violations for the repair decision.

        Each entry is zero within the measured limit. This check uses the
        original limits before solver margins and excludes C- predictions.
        """
        values = self.optimizer.response_values(reading)
        return np.array([max(0., _distance(values, g)/g['radius'] - 1.)
                         for g in self.constraint_groups])


def skew_preservation_settings(ip_settings, incoming):
    """Freeze the skew guard at the measured waist, keeping the 101 targets intact."""
    alpha = incoming['max_ip_alpha']
    beta = incoming['max_ip_beta_relative_error']
    require_finite([alpha, beta], 'incoming waist')
    return replace(ip_settings,
        waist_alpha_tolerance=max(ip_settings.waist_alpha_tolerance, alpha) + .001,
        waist_beta_relative_tolerance=max(ip_settings.waist_beta_relative_tolerance, beta) + .0001)


def build_chromatic_dy_and_coupling_correction(line, reference, feedback, ip_settings, settings, *,
                                              response, response_spec):
    """Preserve the incoming waist during the fit and report against absolute IP goals."""
    correction = ChromaticDyAndCouplingCorrection(
        line=line, reference=reference, feedback=feedback,
        ip_settings=ip_settings, settings=settings, response_spec=response_spec)

    correction.optimizer.set_response(response['matrix'])

    # Keep the measured limits, then tighten only the optimizer's bound copies.
    correction.constraint_groups = []
    for constraint in correction.optimizer.constraints:
        if constraint.kind == 'nonlinear':
            continue
        correction.constraint_groups.extend(dict(name=constraint.tag, **g) for g in constraint.groups())
        if constraint.tag in ('ip_dy', 'f1001', 'f1010'):
            constraint.limit = constraint.limit * (1 - settings.skew_margin)
    return correction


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

    def __init__(self, reading):
        self.update_tunes(reading=reading)

    def update_tunes(self, reading):
        # Freeze this momentum's split throughout the solve and gain trials.
        self.tune_split = abs(reading.qx % 1 - reading.qy % 1)
        if not np.isfinite(self.tune_split) or self.tune_split <= 0:
            raise ValueError('Invalid C- tune split')
        self._values = None

    def __call__(self, values):
        if self._values is None or not np.array_equal(values, self._values):
            fr, fi, gr, gi = np.split(values, 4)
            components = (fr - gr, fi - gi, fi + gi)
            self._value, self._gradient = coupling_and_gradient(components=components, tune_split=self.tune_split)
            self._values = values.copy()
        return self._value

    def gradient(self, values):
        self(values)
        dx, dy, dz = self._gradient
        return np.concatenate([dx, dy + dz, -dx, dz - dy])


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


def skew_probe_sources():
    """Identify the chromatic Dy and coupling model used during calibration."""
    return (ChromaticDyAndCouplingCorrection.__init__, ChromaticDyAndCouplingCorrection.set,
            check_inner_feedback)
