"""Restore off-momentum phase advances, Dx and tunes with normal IR quadrupoles.

The clean optics set the goals. The scan at entry sets the preservation limits.
Each gain gets fresh orbit/tune feedback and a scan at the same trim settings.
The workflow keeps the incoming machine if no gain improves the cost or if the
saved candidate fails the independent, wider momentum scan.
"""
from dataclasses import asdict, dataclass
import re

import numpy as np
import xtrack as xt

from fccee_tuning.corrections.constraints import Constraint
from fccee_tuning.corrections.correction import Correction, IP_KNOB_REGULARIZATION_WEIGHT, IP_GAINS
from fccee_tuning.corrections.correction_optimizer import CorrectionOptimizer
from fccee_tuning.corrections.corr_orbit import rms
from fccee_tuning.commissioning.correction_progress import optics_failure_message
from fccee_tuning.commissioning.correction_quality import (
    chromatic_metrics, regressions, target_issues, warning_issues)
from fccee_tuning.corrections.measurement import MultiMomentumMeasurement


__all__ = [
    'ChromaticOpticsSettings',
    'build_chromatic_optics_correction',
    'ChromaticOpticsCorrection',
]


class ChromaticOpticsCorrection(Correction):
    """Own the machine, entry conditions and retained chromatic optics reading."""

    knob_regularization_weight = IP_KNOB_REGULARIZATION_WEIGHT
    trial_errors = (ValueError, RuntimeError)
    retry_set_errors = False
    error_format = staticmethod(repr)
    default_gains = IP_GAINS

    def __init__(self, line, reference, feedback, settings, ip_settings, response_spec=None, *,
                 incoming_off_momentum_twiss=None, nominal=False):
        from fccee_tuning.responses.ip_references import chromatic_response_spec

        self.line, self.reference, self.orbit_tune_feedback = line, reference, feedback
        self.settings, self.ip_settings = settings, ip_settings
        self.momentum_offsets = tuple(settings.momentum_offsets)

        # Vary the normal IR quadrupoles from Q0 through Q20.
        optics = line.metadata['correction_knobs']['optics']
        reference_twiss = reference.twiss
        self.vary = []
        for knob, magnet in zip(optics['knobs'], optics['quadrupoles'], strict=True):
            if re.fullmatch(r'q[fd](?:0[ab]|1[abcd]|[2-9]|1\d|20)[lr]\.\d+\.p', magnet):
                beta = max(reference_twiss['betx', magnet], reference_twiss['bety', magnet])
                scale = 1e-3 / (float(line[magnet].length) * beta)
                self.vary.append(xt.Vary(knob, weight=scale, step=.25*scale))
        self.knobs = [v.name for v in self.vary]

        measurement = self.measurement = MultiMomentumMeasurement(
            line=line, reference=reference, feedback=feedback,
            offsets=self.momentum_offsets, knobs=self.knobs)

        # Reuse the skew correction's offset tables when available.
        acquisition = measurement.scan(
            on_momentum_twiss=feedback.incoming_twiss,
            off_momentum_twiss=incoming_off_momentum_twiss, ideal=nominal)
        initial_reading = measurement.read(acquisition=acquisition)
        self.retain_initial(reading=initial_reading)
        if nominal:
            reference.off_momentum_twiss = self.initial_reading.off_momentum_twiss
            self.reference_reading = self.initial_reading
        else:
            self.reference_reading = measurement.read_reference()

        target = measurement.target
        ip, bpm, norm = reference.ip_indices, reference.bpm_indices, reference.bpm_norm

        # On momentum, preserve the incoming orbit, waist, dispersion, phases and coupling.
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

            target(lambda reading: reading[0.].alfx[ip], value=incoming.alfx[ip], weight=1/.01, tag='ip_alfx'),
            target(lambda reading: reading[0.].alfy[ip], value=incoming.alfy[ip], weight=1/.01, tag='ip_alfy'),
            target(lambda reading: np.log(reading[0.].betx[ip]),
                   value=np.log(incoming.betx[ip]), weight=1/.005, tag='ip_log_betx'),
            target(lambda reading: np.log(reading[0.].bety[ip]),
                   value=np.log(incoming.bety[ip]), weight=1/.005, tag='ip_log_bety'),

            target(lambda reading: reading[0.].f1001.real[ip],
                   value=incoming.f1001.real[ip], weight=1/3e-4, tag='ip_f1001_real'),
            target(lambda reading: reading[0.].f1001.real[bpm],
                   value=incoming.f1001.real[bpm], weight=1/(2e-3*norm), tag='bpm_f1001_real'),
            target(lambda reading: reading[0.].f1001.imag[ip],
                   value=incoming.f1001.imag[ip], weight=1/3e-4, tag='ip_f1001_imag'),
            target(lambda reading: reading[0.].f1001.imag[bpm],
                   value=incoming.f1001.imag[bpm], weight=1/(2e-3*norm), tag='bpm_f1001_imag'),

            target(lambda reading: reading[0.].f1010.real[ip],
                   value=incoming.f1010.real[ip], weight=1/3e-4, tag='ip_f1010_real'),
            target(lambda reading: reading[0.].f1010.real[bpm],
                   value=incoming.f1010.real[bpm], weight=1/(2e-3*norm), tag='bpm_f1010_real'),
            target(lambda reading: reading[0.].f1010.imag[ip],
                   value=incoming.f1010.imag[ip], weight=1/3e-4, tag='ip_f1010_imag'),
            target(lambda reading: reading[0.].f1010.imag[bpm],
                   value=incoming.f1010.imag[bpm], weight=1/(2e-3*norm), tag='bpm_f1010_imag'),

            target(lambda reading: reading[0.].dy[ip], value=incoming.dy[ip], weight=1/1e-6, tag='ip_dy'),
            target(lambda reading: reading[0.].dpy[ip], value=incoming.dpy[ip], weight=1/1e-4, tag='ip_dpy'),
            target(lambda reading: reading[0.].dy[bpm],
                   value=incoming.dy[bpm], weight=1/(1e-4*norm), tag='bpm_dy'),
            target(lambda reading: [reading[0.].c_minus_re_0, reading[0.].c_minus_im_0],
                   value=[incoming.c_minus_re_0, incoming.c_minus_im_0], weight=1/3e-4, tag='global_cminus'),
            target(lambda reading: reading[0.].dx[bpm],
                   value=incoming.dx[bpm], weight=1/(.0002*norm), tag='on_dx'),
        ]

        # Enforce absolute IP limits and bound changes from the incoming BPM readings.
        # Some targets are used in both the objective and the constraints.
        target_by_tag = {t.tag: t for t in self.targets}
        limits = ip_settings.limits()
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
            Constraint.rms(targets=target_by_tag['bpm_log_betx'], center=np.log(incoming.betx[bpm]),
                           limit=settings.on_beta_change_rms, tag='bpm_log_betx'),
            Constraint.bounds(targets=target_by_tag['ip_log_bety'],
                              lower=min_log_bety, upper=max_log_bety, tag='ip_log_bety'),
            Constraint.rms(targets=target_by_tag['bpm_log_bety'], center=np.log(incoming.bety[bpm]),
                           limit=settings.on_beta_change_rms, tag='bpm_log_bety'),

            Constraint.bounds(targets=target_by_tag['ip_dy'],
                              lower=-ip_dy_limit, upper=ip_dy_limit, tag='ip_dy'),
            Constraint.norm(targets=target_by_tag['global_cminus'],
                            limit=limits['c_minus'], tag='global_cminus'),
            Constraint.norm(targets=[target_by_tag['ip_f1001_real'], target_by_tag['ip_f1001_imag']],
                            limit=limits['max_ip_f1001'], per_component=True, tag='f1001'),
            Constraint.norm(targets=[target_by_tag['ip_f1010_real'], target_by_tag['ip_f1010_imag']],
                            limit=limits['max_ip_f1010'], per_component=True, tag='f1010'),

            Constraint.rms(targets=target_by_tag['on_dx'], center=incoming.dx[bpm],
                           limit=settings.on_dx_change_rms_m, tag='on_dx'),
            Constraint.rms(targets=target_by_tag['bpm_mux'], center=incoming.mux[bpm],
                           limit=settings.on_phase_change_rms, tag='bpm_mux'),
            Constraint.rms(targets=target_by_tag['bpm_muy'], center=incoming.muy[bpm],
                           limit=settings.on_phase_change_rms, tag='bpm_muy'),
        ]

        # Off momentum, restore design phase advances, Dx and tunes.
        for d in self.momentum_offsets:
            reference_reading = self.reference_reading[d]
            initial_reading = self.initial_reading[d]
            prefix = f'off_{d:+.4f}_'
            self.targets.extend([
                target(lambda reading, d=d: reading[d].dmux[bpm], value=reference_reading.dmux[bpm],
                       weight=1/(1e-3*norm), tag=prefix+'phase_x'),
                target(lambda reading, d=d: reading[d].dmuy[bpm], value=reference_reading.dmuy[bpm],
                       weight=1/(1e-3*norm), tag=prefix+'phase_y'),
                target(lambda reading, d=d: reading[d].dx[bpm], value=reference_reading.dx[bpm],
                       weight=1/(.01*norm), tag=prefix+'dx'),
                target(lambda reading, d=d: [reading[d].qx, reading[d].qy],
                       value=[reference_reading.qx, reference_reading.qy], weight=1/.003, tag=prefix+'tunes'),
            ])

            # Constraint-only rows retain their numerical scales and contribute no cost.
            c_minus = target(lambda reading, d=d: [reading[d].c_minus_re_0, reading[d].c_minus_im_0],
                             value=None, weight=1/.001, tag=prefix+'cminus')
            dy = target(lambda reading, d=d: reading[d].dy[bpm],
                        value=None, weight=1/(.003*norm), tag=prefix+'dy')
            log_betx = target(lambda reading, d=d: np.log(reading[d].betx[bpm]),
                              value=None, weight=1/(.01*norm), tag=prefix+'log_betx')
            log_bety = target(lambda reading, d=d: np.log(reading[d].bety[bpm]),
                              value=None, weight=1/(.01*norm), tag=prefix+'log_bety')

            c_minus_limit = max(ip_settings.c_minus_tolerance,
                                settings.off_coupling_growth * float(initial_reading.c_minus))
            dy_limit = max(settings.off_dy_floor_m, settings.off_dy_growth * rms(initial_reading.dy[bpm]))

            # Predict log beta. The measured trial checks relative beta error directly.
            log_betx_error = np.log(initial_reading.betx[bpm] / reference_reading.betx[bpm])
            log_bety_error = np.log(initial_reading.bety[bpm] / reference_reading.bety[bpm])
            betx_limit = max(settings.off_beta_error_floor * norm,
                             settings.off_beta_error_growth * np.linalg.norm(log_betx_error))
            bety_limit = max(settings.off_beta_error_floor * norm,
                             settings.off_beta_error_growth * np.linalg.norm(log_bety_error))

            self.constraints.extend([
                Constraint.norm(targets=c_minus, limit=c_minus_limit, tag=c_minus.tag),
                Constraint.rms(targets=dy, limit=dy_limit, tag=dy.tag),
                Constraint.norm(targets=log_betx, center=np.log(reference_reading.betx[bpm]),
                                limit=betx_limit, tag=log_betx.tag),
                Constraint.norm(targets=log_bety, center=np.log(reference_reading.bety[bpm]),
                                limit=bety_limit, tag=log_bety.tag),
            ])

        self.optimizer = CorrectionOptimizer(
            line=line, name='Chromatic optics', reference_twiss=self.initial_reading.twiss, settings=settings,
            vary=self.vary, targets=self.targets, constraints=self.constraints,
            action_results={measurement: self.initial_reading},
            goal=lambda opt, reading: not self.check_goals(reading),
            compute_metrics=lambda opt, reading: self.metrics(reading))
        self.response_spec = chromatic_response_spec(
            correction=self, stage='chromatic_optics', saved=response_spec)

    def correct(self, *, report=None):
        """Repeat constrained steps until no gain gives an acceptable improvement."""
        self._reset_iterations()
        self.retain(self.measure())  # Refresh feedback without changing the entry limits.
        initial_cost = self.retained_objective = self.objective(self.retained_reading)
        self.retained_metrics = self.metrics(self.retained_reading)

        for iteration in range(self.settings.max_iterations):
            self.iterations_attempted += 1
            self.direction, solver = self.correction_direction(self.retained_reading, return_info=True)
            if self.direction is None:
                self.restore()
                accepted, trials = False, []
            else:
                # scan_gains keeps the first trial passing is_accepted, or restores
                # both quadrupoles and feedback if every gain fails.
                accepted, trials = self.scan_gains(dk=self.direction, iteration_cost=self.retained_objective)

            if accepted:
                self.accepted_steps += 1
            failures = trials[-1]['failures'] if accepted else self.check_goals(self.retained_reading)
            row = dict(iteration=iteration, accepted=accepted, accepted_steps=self.accepted_steps,
                       objective=self.retained_objective, metrics=self.retained_metrics,
                       solver=solver, trials=trials, acceptance_failures=failures)
            self.history.append(row)
            if report is not None:
                report(row)
            if not accepted:
                reason = 'solver_failed' if self.direction is None else 'no_improving_trial'
                return self._result(initial_objective=initial_cost, reason=reason)

        return self._result(initial_objective=initial_cost, reason='iteration_limit')

    def is_accepted(self, candidate_reading, reading, *, current_cost=None, return_info=False):
        """Keep a cheaper candidate only if its measured optics pass every check."""
        if current_cost is None:
            current_cost = self.objective(reading)
        failures = self.check_goals(candidate_reading)
        cost = self.objective(candidate_reading)
        accepted = bool(np.isfinite(cost) and cost < current_cost and not failures)
        if return_info:
            return accepted, dict(objective=cost, metrics=self.metrics(candidate_reading), failures=failures)
        return accepted

    def correction_direction(self, reading, *, return_info=False):
        """Limit the proposed change to 20 Vary weights per quadrupole."""
        step, info = self.optimizer.compute_constrained_lstsq_step(
            action_results=[reading], max_scaled_step=20., return_info=True,
            **self._fit_options(reading))
        if not info['success'] or step is None:
            if return_info:
                return None, info
            raise RuntimeError(f'No feasible {self.optimizer.name} proposal')
        if not np.all(np.isfinite(step)):
            raise ValueError('Non-finite correction direction')
        return (step, info) if return_info else step

    # Checks on the measured machine

    def check_goals(self, reading=None, *, absolute_ip_only=False):
        """List acceptance failures for the supplied scan or the retained scan.

        Check optics preservation, new or worsening IP violations, orbit/tune
        feedback and mode consistency. With absolute_ip_only=True, return only
        the IP violations, including those already present at entry.
        """
        reading = self.retained_reading if reading is None else reading
        metrics = self.metrics(reading)
        ip_issues = target_issues(
            stage='chromatic_optics', metrics=metrics, ip=self.ip_settings,
            skew_settings=self.skew_settings, waist=self.waist)
        if absolute_ip_only:
            return ip_issues

        settings = self.settings
        issues = []

        def check(name, value, limit, delta=0.):
            if value > limit:
                issues.append(_issue(name, value, limit, delta))

        # Preserve the optics at entry, even after accepting a gain.
        check('tune_change', metrics['tune_change'], settings.on_tune_change)
        check('beta_change_rms', max(metrics['beta_change_rms'].values()), settings.on_beta_change_rms)
        check('dx_change_rms_m', metrics['dx_change_rms_m'], settings.on_dx_change_rms_m)
        check('phase_change_rms', max(metrics['phase_change_rms'].values()), settings.on_phase_change_rms)
        check('orbit_change_rms_m', max(metrics['orbit_change_rms_m'].values()), settings.on_orbit_change_rms_m)

        # C- and Dy use the solver limits. Measure relative beta error directly,
        # since only the prediction uses log beta.
        initial_metrics = self.metrics(self.initial_reading)['off_momentum']
        limits = self.optimizer.constraints
        for d in self.momentum_offsets:
            initial_row, row = initial_metrics[f'{d:+.4f}'], metrics['off_momentum'][f'{d:+.4f}']
            check('off_c_minus_growth', row['c_minus'], limits[f'off_{d:+.4f}_cminus'].limit, d)
            check('off_dy_growth', row['dy_rms_m'], limits[f'off_{d:+.4f}_dy'].limit, d)
            for key in ('betx', 'bety'):
                limit = max(settings.off_beta_error_floor,
                            settings.off_beta_error_growth * initial_row['beta_error_rms'][key])
                check(f'off_{key}_growth', row['beta_error_rms'][key], limit, d)

        # An inherited IP violation may stay unchanged or improve.
        issues.extend(regressions(incoming=self.incoming_ip_issues, trial=ip_issues))

        # Check orbit/tune feedback independently of the preservation limits.
        feedback = self.feedback
        check('inner_tune_error', metrics['tune_change'], feedback.settings.tune_tolerance)
        check('inner_orbit_rms_m', max(feedback.errors(reading[0.]).values()), feedback.settings.orbit_tolerance_m)

        # A shift of half a tune unit or more indicates inconsistent modes.
        for d in self.momentum_offsets:
            reference_reading = self.reference_reading[d]
            shifts = [abs(reading[d][k] - reference_reading[k]) for k in ('qx', 'qy')]
            if not all(shift < .5 for shift in shifts):
                issues.append(_issue('mode_tune_change', np.max(shifts), .5, d))
        return issues

    def metrics(self, reading=None):
        reading = self.retained_reading if reading is None else reading
        if reading.metrics is not None:
            return reading.metrics

        bpm = self.reference.bpm_indices
        on_momentum = reading[0.]
        initial_on_momentum = self.initial_reading[0.]
        metrics = chromatic_metrics(
            reading=reading, reference=self.reference, reference_reading=self.reference_reading)
        metrics.update(
            tune_change=float(max(abs(on_momentum.qx - initial_on_momentum.qx),
                                  abs(on_momentum.qy - initial_on_momentum.qy))),
            beta_change_rms={k: rms(on_momentum[k][bpm]/initial_on_momentum[k][bpm]-1) for k in ('betx', 'bety')},
            dx_change_rms_m=rms(on_momentum.dx[bpm]-initial_on_momentum.dx[bpm]),
            phase_change_rms={p: rms(on_momentum['dmu'+p][bpm]-initial_on_momentum['dmu'+p][bpm]) for p in 'xy'},
            orbit_change_rms_m={p: rms(on_momentum[p][bpm]-initial_on_momentum[p][bpm]) for p in 'xy'})
        # Plot the synchronous point against clean optics too. The change
        # limits above still compare against the incoming machine.
        for d, offset_reading in reading.items():
            reference_reading = self.reference_reading[d]
            row = metrics if not d else metrics['off_momentum'][f'{d:+.4f}']
            row.update(
                phase_error_rms={p: rms(offset_reading['dmu'+p][bpm]-reference_reading['dmu'+p][bpm]) for p in 'xy'},
                dx_error_rms_m=rms(offset_reading.dx[bpm]-reference_reading.dx[bpm]),
                tune_errors=[float(offset_reading.qx - reference_reading.qx),
                             float(offset_reading.qy - reference_reading.qy)])
        reading.metrics = metrics
        return metrics

    # Independent checks of the input and saved candidate

    def validate_input(self, report):
        """The incoming machine must remain a valid fallback if the fit stalls."""
        report['before'] = self.metrics(self.initial_reading)
        report['input_validation'] = self.validation_grid(self.initial_reading)
        for offset, row in report['input_validation'].items():
            if 'error' in row:
                raise ValueError(f"Invalid input optics at {offset}: {row['error']}")
        report['issues'] = self.incoming_ip_issues
        report['warnings'] = warning_issues(report['issues'])
        report['targets_met'] = not report['issues']
        failures = self.check_goals(self.initial_reading)
        if failures:
            messages = [optics_failure_message(issue) for issue in failures]
            raise ValueError(f'Invalid joint input: {messages}')
        report['initial_objective'] = self.objective(self.initial_reading)
        if not np.isfinite(report['initial_objective']):
            raise ValueError('Nonfinite input objective')

    def validate_checkpoint(self, checkpoint_path):
        """Check the serialized candidate on an independent line with its saved taper."""
        reloaded_reading = self.measurement.measure_checkpoint(checkpoint_path=checkpoint_path)
        failures = self.check_goals(reloaded_reading)
        final = self.objective(reloaded_reading)
        if not np.isfinite(final) or final >= self.result['initial_objective']:
            failures.append(_issue('objective', final, self.result['initial_objective']))
        actual = self.metrics(reloaded_reading)
        stages = {name: self.ip_settings.targets_met(stage=name, metrics=actual)
                  for name in ('waist', 'chromatic_dy_and_coupling')}
        grid = [dict(offset=float(key), status='failed' if 'error' in row else 'ok', **row)
                for key, row in self.validation_grid(reloaded_reading).items()]
        failures.extend(_issue('invalid_optics', row['error'], None, row['offset']) for row in grid if 'error' in row)
        ip_issues = self.check_goals(reading=reloaded_reading, absolute_ip_only=True)
        return dict(validation=grid, ip_targets_met=stages, ip_issues=ip_issues, metrics=actual,
                    objective=final, failures=failures)

    def validation_grid(self, reading=None):
        """Solve extra offsets while the source line is still at the measured settings."""
        reading = self.retained_reading if reading is None else reading
        rows = {}
        for d in self.settings.validation_offsets:
            try:
                twiss = self.measurement.validation_twiss(reading=reading, offset=d)
                if not all(abs(twiss[k] - reading.twiss[k]) < .5 for k in ('qx', 'qy')):
                    raise ValueError('Inconsistent tunes')
                if not np.isfinite([twiss.c_minus, *twiss.dy[self.reference.bpm_indices]]).all():
                    raise ValueError('Nonfinite coupling or dispersion')
                rows[f'{d:+.4f}'] = dict(qx=twiss.qx, qy=twiss.qy, c_minus=twiss.c_minus,
                                          dy_rms_m=rms(twiss.dy[self.reference.bpm_indices]))
            except (RuntimeError, ValueError, xt.twiss.ClosedOrbitSearchError) as error:
                rows[f'{d:+.4f}'] = dict(error=repr(error))
        return rows

    # Gain trials

    def set(self, values):
        self.feedback.reset()
        self.line.set(self.knobs, values)

    def measure(self, *, ideal=False):
        return self.measurement.measure(ideal=ideal)

    def _scan_options(self, dk, current_cost):
        return {} if current_cost is None else dict(current_cost=current_cost)


def build_chromatic_optics_correction(line, reference, feedback, settings, ip_settings, *,
                                     response, response_spec, waist, skew_settings,
                                     incoming_off_momentum_twiss=None):
    """Bind the nominal response and the guards from the preceding IP stages."""
    correction = ChromaticOpticsCorrection(
        line=line, reference=reference, feedback=feedback,
        settings=settings, ip_settings=ip_settings, response_spec=response_spec,
        incoming_off_momentum_twiss=incoming_off_momentum_twiss)
    correction.waist = waist
    correction.skew_settings = skew_settings
    correction.incoming_ip_issues = correction.check_goals(
        reading=correction.initial_reading, absolute_ip_only=True)

    correction.optimizer.set_response(response['matrix'])
    return correction


def _issue(observable, value, limit, delta=0.):
    return dict(stage='chromatic_optics', observable=observable, delta=delta, value=value, limit=limit)


@dataclass(frozen=True)
class ChromaticOpticsSettings:
    momentum_offsets: tuple = (-.003, .003, -.006, .006)
    validation_offsets: tuple = (-.009, -.008, -.006, -.003, 0., .003, .006, .008, .009)
    max_iterations: int = 10
    response_workers: int = 3
    on_tune_change: float = 2e-6
    on_beta_change_rms: float = .005
    on_dx_change_rms_m: float = .0002
    on_phase_change_rms: float = 1e-4
    on_orbit_change_rms_m: float = 2e-6
    off_coupling_growth: float = 1.2
    off_dy_floor_m: float = .003
    off_dy_growth: float = 1.2
    off_beta_error_floor: float = .02
    off_beta_error_growth: float = 1.1

    def __post_init__(self):
        if not self.momentum_offsets or len(set(self.momentum_offsets)) != len(self.momentum_offsets):
            raise ValueError('Distinct nonempty momentum offsets required')
        if any(not np.isfinite(d) or d == 0 for d in self.momentum_offsets):
            raise ValueError('Fit offsets must be finite and nonzero')
        if self.max_iterations < 1 or self.response_workers < 1:
            raise ValueError('Positive iteration and worker counts required')
        for key, value in asdict(self).items():
            if key not in ('momentum_offsets', 'validation_offsets', 'max_iterations', 'response_workers'):
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f'Invalid {key}')
