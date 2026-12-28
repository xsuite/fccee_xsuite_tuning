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

from constraints import Constraint
from correction import Correction, IP_KNOB_REGULARIZATION_WEIGHT, IP_GAINS
from correction_optimizer import CorrectionOptimizer
from corr_orbit import rms
from correction_progress import optics_failure_message
from correction_quality import chromatic_metrics, regressions, target_issues, warning_issues
from measurement import MultiMomentumMeasurement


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

    def __init__(self, line, reference, feedback, settings, ip_settings, spec=None, *,
                 incoming_off_momentum_twiss=None, nominal=False):
        from ip_references import chromatic_response_spec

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
        by_tag = {t.tag: t for t in self.targets}
        limits = ip_settings.limits()
        alpha_limit = limits['max_ip_alpha']
        self.constraints = [
            Constraint.bounds(targets=by_tag[name], lower=-alpha_limit, upper=alpha_limit, tag=name)
            for name in ('ip_alfx', 'ip_alfy')
        ]
        beta_tolerance = limits['max_ip_beta_relative_error']
        for key in ('betx', 'bety'):
            name = 'ip_log_'+key
            log_beta = np.log(reference_twiss[key][ip])
            # A relative tolerance of 100% or more leaves no positive lower bound.
            lower = log_beta + np.log1p(-beta_tolerance) if beta_tolerance < 1 else np.log(np.finfo(float).tiny)
            upper = log_beta + np.log1p(beta_tolerance)
            self.constraints.append(Constraint.bounds(targets=by_tag[name], lower=lower, upper=upper, tag=name))
            name = 'bpm_log_'+key
            self.constraints.append(Constraint.rms(
                targets=by_tag[name], center=np.log(incoming[key][bpm]),
                limit=settings.on_beta_change_rms, tag=name))

        dy_limit = limits['max_ip_dy_m']
        self.constraints.append(Constraint.bounds(
            targets=by_tag['ip_dy'], lower=-dy_limit, upper=dy_limit, tag='ip_dy'))
        self.constraints.append(Constraint.norm(
            targets=by_tag['global_cminus'], limit=limits['c_minus'], tag='global_cminus'))
        for key in ('f1001', 'f1010'):
            pair = [by_tag['ip_'+key+'_real'], by_tag['ip_'+key+'_imag']]
            self.constraints.append(Constraint.norm(
                targets=pair, limit=limits['max_ip_'+key], per_component=True, tag=key))

        self.constraints.append(Constraint.rms(
            targets=by_tag['on_dx'], center=incoming.dx[bpm],
            limit=settings.on_dx_change_rms_m, tag='on_dx'))
        for plane in ('mux', 'muy'):
            phase = by_tag['bpm_'+plane]
            self.constraints.append(Constraint.rms(
                targets=phase, center=incoming[plane][bpm],
                limit=settings.on_phase_change_rms, tag=phase.tag))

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
            cminus = target(lambda reading, d=d: [reading[d].c_minus_re_0, reading[d].c_minus_im_0],
                            value=None, weight=1/.001, tag=prefix+'cminus')
            c_limit = max(ip_settings.c_minus_tolerance, settings.off_coupling_growth * float(initial_reading.c_minus))
            self.constraints.append(Constraint.norm(targets=cminus, limit=c_limit, tag=cminus.tag))

            dy = target(lambda reading, d=d: reading[d].dy[bpm], value=None, weight=1/(.003*norm), tag=prefix+'dy')
            dy_limit = max(settings.off_dy_floor_m, settings.off_dy_growth * rms(initial_reading.dy[bpm]))
            self.constraints.append(Constraint.rms(targets=dy, limit=dy_limit, tag=dy.tag))

            # Predict log beta. The measured trial checks relative beta error directly.
            for key in ('betx', 'bety'):
                beta = target(lambda reading, d=d, k=key: np.log(reading[d][k][bpm]),
                              value=None, weight=1/(.01*norm), tag=prefix+'log_'+key)
                error = np.log(initial_reading[key][bpm] / reference_reading[key][bpm])
                radius = max(settings.off_beta_error_floor * norm,
                             settings.off_beta_error_growth * np.linalg.norm(error))
                self.constraints.append(Constraint.norm(
                    targets=beta, center=np.log(reference_reading[key][bpm]), limit=radius, tag=beta.tag))

        self.optimizer = CorrectionOptimizer(
            line=line, name='Chromatic optics', reference_twiss=self.initial_reading.twiss, settings=settings,
            vary=self.vary, targets=self.targets, constraints=self.constraints,
            action_results={measurement: self.initial_reading},
            goal=lambda opt, reading: not self.check_goals(reading),
            compute_metrics=lambda opt, reading: self.metrics(reading))
        self.spec = chromatic_response_spec(correction=self, stage='chromatic_optics', saved=spec)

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

    def check_goals(self, reading=None):
        """Check changes from entry and reject new or worsening IP violations."""
        reading = self.retained_reading if reading is None else reading
        metrics = self.metrics(reading)
        issues = self.preservation_issues(metrics)
        issues.extend(regressions(incoming=self.incoming_ip_issues, trial=self.ip_issues(metrics)))

        # Check feedback independently of the on-momentum preservation limits.
        feedback = self.feedback
        if metrics['tune_change'] > feedback.settings.tune_tolerance:
            issues.append(_issue('inner_tune_error', metrics['tune_change'], feedback.settings.tune_tolerance))
        orbit = max(feedback.errors(reading[0.]).values())
        if orbit > feedback.settings.orbit_tolerance_m:
            issues.append(_issue('inner_orbit_rms_m', orbit, feedback.settings.orbit_tolerance_m))
        for d in self.momentum_offsets:
            reference_reading = self.reference_reading[d]
            shifts = [abs(reading[d][k] - reference_reading[k]) for k in ('qx', 'qy')]
            if not all(shift < .5 for shift in shifts):
                issues.append(_issue('mode_tune_change', np.max(shifts), .5, d))
        return issues

    def preservation_issues(self, metrics):
        """Compare each trial to the same incoming machine, including after an accepted gain."""
        settings = self.settings
        issues = []

        def check(name, value, limit, delta=0.):
            if value > limit:
                issues.append(_issue(name, value, limit, delta))

        # Preserve the on-momentum optics.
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
        return issues

    def ip_issues(self, metrics):
        """Absolute IP misses, including any already present at the start of this stage."""
        return target_issues(
            stage='chromatic_optics', metrics=metrics, ip=self.ip_settings,
            skew_settings=self.skew_settings, waist=self.waist)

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
        for d in self.momentum_offsets:
            reference_reading = self.reference_reading[d]
            offset_reading = reading[d]
            metrics['off_momentum'][f'{d:+.4f}'].update(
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
        return dict(validation=grid, ip_targets_met=stages, metrics=actual,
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
                                     response, spec, waist, skew_settings, incoming_off_momentum_twiss=None):
    """Bind the nominal response and the guards from the preceding IP stages."""
    correction = ChromaticOpticsCorrection(
        line=line, reference=reference, feedback=feedback,
        settings=settings, ip_settings=ip_settings, spec=spec,
        incoming_off_momentum_twiss=incoming_off_momentum_twiss)
    correction.waist = waist
    correction.skew_settings = skew_settings
    correction.incoming_ip_issues = correction.ip_issues(correction.metrics())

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
