"""Restore off-momentum phase advances, Dx and tunes with normal IR quadrupoles.

The clean optics set the goals. The scan at entry sets the preservation limits.
Each gain gets fresh orbit and tune feedback and a scan at the same trim settings.
The workflow keeps the incoming machine if no gain improves the cost or if the
saved candidate fails the independent, wider momentum scan.
"""
from dataclasses import asdict, dataclass
import re

import numpy as np
import xtrack as xt

from chromatic_targets import ip_constraints, on_momentum_targets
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
                 initial_off=None, nominal=False):
        from ip_references import chromatic_response_spec

        self.line, self.reference, self.orbit_tune_feedback = line, reference, feedback
        self.settings, self.ip_settings = settings, ip_settings
        self.momentum_offsets = tuple(settings.momentum_offsets)

        # Vary the normal IR quadrupoles from Q0 through Q20.
        self.vary = build_chromatic_optics_vary(line, reference.twiss)
        self.knobs = [v.name for v in self.vary]
        measurement = self.measurement = MultiMomentumMeasurement(
            line, reference, feedback, offsets=self.momentum_offsets, knobs=self.knobs,
            nominal=nominal, initial_off=initial_off)
        self.reference_optics = measurement.reference_optics
        self.retain_initial(measurement.initial)

        self.targets, self.constraints = [], []
        for delta in (0., *self.momentum_offsets):
            targets, constraints = self._targets_and_constraints_at_momentum(delta)
            self.targets.extend(targets)
            self.constraints.extend(constraints)

        self.optimizer = CorrectionOptimizer(
            line=line, name='Chromatic optics', reference_twiss=self.initial[0.], settings=settings,
            vary=self.vary, targets=self.targets, constraints=self.constraints,
            action_results={measurement: self.initial},
            goal=lambda opt, measured: not self.check_goals(measured),
            compute_metrics=lambda opt, measured: self.metrics(measured))
        self.spec = chromatic_response_spec(self, 'chromatic_optics', spec)

    def correct(self, *, report=None):
        """Repeat constrained steps until no gain gives an acceptable improvement."""
        self._reset_iterations()
        self.retain(self.measure())  # Refresh feedback without changing the entry limits.
        initial_cost = self.retained_objective = self.objective(self.measured)
        self.retained_metrics = self.metrics(self.measured)

        for iteration in range(self.settings.max_iterations):
            self.iterations_attempted += 1
            self.direction, solver = self.correction_direction(self.measured, return_info=True)
            if self.direction is None:
                self.restore()
                accepted, trials = False, []
            else:
                # scan_gains keeps the first trial passing is_accepted, or restores
                # both quadrupoles and feedback if every gain fails.
                accepted, trials = self.scan_gains(self.direction, iteration_cost=self.retained_objective)

            if accepted:
                self.accepted_steps += 1
            row = dict(iteration=iteration, accepted=accepted, accepted_steps=self.accepted_steps,
                       objective=self.retained_objective, metrics=self.retained_metrics,
                       solver=solver, trials=trials,
                       acceptance_failures=trials[-1]['failures'] if accepted else self.check_goals(self.measured))
            self.history.append(row)
            if report is not None:
                report(row)
            if not accepted:
                reason = 'solver_failed' if self.direction is None else 'no_improving_trial'
                return self._result(initial_cost, reason)

        return self._result(initial_cost, 'iteration_limit')

    def is_accepted(self, candidate, measured, *, current_cost=None, return_info=False):
        """Keep a cheaper candidate only if its measured optics pass every check."""
        if current_cost is None:
            current_cost = self.objective(measured)
        failures = self.check_goals(candidate)
        cost = self.objective(candidate)
        accepted = bool(np.isfinite(cost) and cost < current_cost and not failures)
        if return_info:
            return accepted, dict(objective=cost, metrics=self.metrics(candidate), failures=failures)
        return accepted

    def correction_direction(self, measured, *, return_info=False):
        """Limit the proposed change to 20 Vary weights per quadrupole."""
        step, info = self.optimizer.compute_constrained_lstsq_step(
            action_results=[measured], max_scaled_step=20., return_info=True,
            **self._fit_options(measured))
        if not info['success'] or step is None:
            if return_info:
                return None, info
            raise RuntimeError(f'No feasible {self.optimizer.name} proposal')
        if not np.all(np.isfinite(step)):
            raise ValueError('Non-finite correction direction')
        return (step, info) if return_info else step

    # The same fit defines nominal probes and live correction.

    def _targets_and_constraints_at_momentum(self, d):
        """Declare objectives and prediction limits together for one measured table."""
        target = self.measurement.target
        bpm, norm = self.reference.bpm_indices, self.reference.bpm_norm
        incoming = self.initial[d]
        cfg = self.settings

        if d == 0.:
            # Preserve the incoming orbit, waist, dispersion, phases and coupling.
            dx = target(lambda m: m[0.].dx[bpm], 'preserve', weight=1/(.0002*norm), tag='on_dx')
            targets = [
                *on_momentum_targets(self.measurement, match_ip=False),
                target(lambda m: [m[0.].c_minus_re_0, m[0.].c_minus_im_0],
                       'preserve', weight=1/3e-4, tag='global_cminus'),
                dx,
            ]
            by_tag = {t.tag: t for t in targets}
            limits = ip_constraints(self.measurement, by_tag, self.ip_settings, optics=cfg)
            limits.append(Constraint.rms(dx, center=incoming.dx[bpm], limit=cfg.on_dx_change_rms_m, tag=dx.tag))
            for plane in ('mux', 'muy'):
                phase = by_tag['bpm_'+plane]
                limits.append(Constraint.rms(phase, center=incoming[plane][bpm],
                                             limit=cfg.on_phase_change_rms, tag=phase.tag))
            return targets, limits

        # At each nonzero offset restore phase advances, horizontal dispersion and tunes.
        ref = self.reference_optics[d]
        prefix = f'off_{d:+.4f}_'
        targets = [
            target(lambda m: m[d].dmux[bpm], ref.dmux[bpm], weight=1/(1e-3*norm), tag=prefix+'phase_x'),
            target(lambda m: m[d].dmuy[bpm], ref.dmuy[bpm], weight=1/(1e-3*norm), tag=prefix+'phase_y'),
            target(lambda m: m[d].dx[bpm], ref.dx[bpm], weight=1/(.01*norm), tag=prefix+'dx'),
            target(lambda m: [m[d].qx, m[d].qy], [ref.qx, ref.qy], weight=1/.003, tag=prefix+'tunes'),
        ]

        # Constraint-only rows retain their numerical scales and contribute no cost.
        cminus = target(lambda m: [m[d].c_minus_re_0, m[d].c_minus_im_0],
                        value=None, weight=1/.001, tag=prefix+'cminus')
        c_limit = max(self.ip_settings.c_minus_tolerance, cfg.off_coupling_growth * float(incoming.c_minus))
        limits = [Constraint.norm(cminus, limit=c_limit, tag=cminus.tag)]

        dy = target(lambda m: m[d].dy[bpm], value=None, weight=1/(.003*norm), tag=prefix+'dy')
        dy_limit = max(cfg.off_dy_floor_m, cfg.off_dy_growth * rms(incoming.dy[bpm]))
        limits.append(Constraint.rms(dy, limit=dy_limit, tag=dy.tag))

        # Predict log beta. The measured trial checks relative beta error directly.
        for key in ('betx', 'bety'):
            beta = target(lambda m, k=key: np.log(m[d][k][bpm]),
                          value=None, weight=1/(.01*norm), tag=prefix+'log_'+key)
            error = np.log(incoming[key][bpm] / ref[key][bpm])
            radius = max(cfg.off_beta_error_floor * norm, cfg.off_beta_error_growth * np.linalg.norm(error))
            limits.append(Constraint.norm(beta, center=np.log(ref[key][bpm]), limit=radius, tag=beta.tag))
        return targets, limits

    # Checks on the measured machine

    def check_goals(self, measured=None):
        """Check changes from entry and reject new or worsening IP violations."""
        measured = self.measured if measured is None else measured
        metrics = self.metrics(measured)
        issues = self.preservation_issues(metrics)
        issues.extend(regressions(self.incoming_ip_issues, self.ip_issues(metrics)))

        # Check feedback independently of the on-momentum preservation limits.
        feedback = self.feedback
        if metrics['tune_change'] > feedback.settings.tune_tolerance:
            issues.append(_issue('inner_tune_error', metrics['tune_change'], feedback.settings.tune_tolerance))
        orbit = max(feedback.errors(measured[0.]).values())
        if orbit > feedback.settings.orbit_tolerance_m:
            issues.append(_issue('inner_orbit_rms_m', orbit, feedback.settings.orbit_tolerance_m))
        for d in self.momentum_offsets:
            ref = self.reference_optics[d]
            shifts = [abs(measured[d][k] - ref[k]) for k in ('qx', 'qy')]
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
        initial = self.metrics(self.initial)['off_momentum']
        limits = self.optimizer.constraints
        for d in self.momentum_offsets:
            base, row = initial[f'{d:+.4f}'], metrics['off_momentum'][f'{d:+.4f}']
            check('off_c_minus_growth', row['c_minus'], limits[f'off_{d:+.4f}_cminus'].limit, d)
            check('off_dy_growth', row['dy_rms_m'], limits[f'off_{d:+.4f}_dy'].limit, d)
            for key in ('betx', 'bety'):
                limit = max(settings.off_beta_error_floor, settings.off_beta_error_growth * base['beta_error_rms'][key])
                check(f'off_{key}_growth', row['beta_error_rms'][key], limit, d)
        return issues

    def ip_issues(self, metrics):
        """Absolute IP misses, including any already present at the start of this stage."""
        return target_issues('chromatic_optics', metrics, self.ip_settings, self.skew_settings, self.waist)

    def metrics(self, measured=None):
        measured = self.measured if measured is None else measured
        if measured.metrics is not None:
            return measured.metrics

        sync, base, bpm = measured[0.], self.initial[0.], self.reference.bpm_indices
        metrics = chromatic_metrics(measured, self.reference, self.reference_optics)
        metrics.update(
            tune_change=float(max(abs(sync.qx-base.qx), abs(sync.qy-base.qy))),
            beta_change_rms={k: rms(sync[k][bpm]/base[k][bpm]-1) for k in ('betx', 'bety')},
            dx_change_rms_m=rms(sync.dx[bpm]-base.dx[bpm]),
            phase_change_rms={p: rms(sync['dmu'+p][bpm]-base['dmu'+p][bpm]) for p in 'xy'},
            orbit_change_rms_m={p: rms(sync[p][bpm]-base[p][bpm]) for p in 'xy'})
        for d in self.momentum_offsets:
            ref = self.reference_optics[d]
            tw = measured[d]
            metrics['off_momentum'][f'{d:+.4f}'].update(
                phase_error_rms={p: rms(tw['dmu'+p][bpm]-ref['dmu'+p][bpm]) for p in 'xy'},
                dx_error_rms_m=rms(tw.dx[bpm]-ref.dx[bpm]),
                tune_errors=[float(tw.qx-ref.qx), float(tw.qy-ref.qy)])
        measured.metrics = metrics
        return metrics

    # Independent checks of the input and saved candidate

    def validate_input(self, report):
        """The incoming machine must remain a valid fallback if the fit stalls."""
        report['before'] = self.metrics(self.initial)
        report['input_validation'] = self.validation_grid(self.initial)
        for offset, row in report['input_validation'].items():
            if 'error' in row:
                raise ValueError(f"Invalid input optics at {offset}: {row['error']}")
        report['issues'] = self.incoming_ip_issues
        report['warnings'] = warning_issues(report['issues'])
        report['targets_met'] = not report['issues']
        failures = self.check_goals(self.initial)
        if failures:
            messages = [optics_failure_message(issue) for issue in failures]
            raise ValueError(f'Invalid joint input: {messages}')
        report['initial_objective'] = self.objective(self.initial)
        if not np.isfinite(report['initial_objective']):
            raise ValueError('Nonfinite input objective')

    def validate_checkpoint(self, candidate):
        """Check the serialized candidate on an independent line with its saved taper."""
        measured = self.measurement.measure_checkpoint(candidate)
        failures = self.check_goals(measured)
        final = self.objective(measured)
        if not np.isfinite(final) or final >= self.result['initial_objective']:
            failures.append(_issue('objective', final, self.result['initial_objective']))
        actual = self.metrics(measured)
        stages = {name: self.ip_settings.targets_met(name, actual)
                  for name in ('waist', 'chromatic_dy_and_coupling')}
        grid = [dict(offset=float(key), status='failed' if 'error' in row else 'ok', **row)
                for key, row in self.validation_grid(measured).items()]
        failures.extend(_issue('invalid_optics', row['error'], None, row['offset']) for row in grid if 'error' in row)
        return dict(validation=grid, ip_targets_met=stages, metrics=actual,
                    objective=final, failures=failures)

    def validation_grid(self, measured=None):
        """Solve extra offsets while the source line is still at the measured settings."""
        measured = self.measured if measured is None else measured
        rows = {}
        for d in self.settings.validation_offsets:
            try:
                tw = self.measurement.validation_twiss(measured, d)
                if not all(abs(tw[k] - measured.twiss[k]) < .5 for k in ('qx', 'qy')):
                    raise ValueError('Inconsistent tunes')
                if not np.isfinite([tw.c_minus, *tw.dy[self.reference.bpm_indices]]).all():
                    raise ValueError('Nonfinite coupling or dispersion')
                rows[f'{d:+.4f}'] = dict(qx=tw.qx, qy=tw.qy, c_minus=tw.c_minus,
                                          dy_rms_m=rms(tw.dy[self.reference.bpm_indices]))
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
                                     response, spec, waist, skew_settings, initial_off=None):
    """Bind the nominal response and the guards from the preceding IP stages."""
    correction = ChromaticOpticsCorrection(
        line, reference, feedback, settings, ip_settings, spec, initial_off=initial_off)
    correction.waist = waist
    correction.skew_settings = skew_settings
    correction.incoming_ip_issues = correction.ip_issues(correction.metrics())

    correction.optimizer.set_response(response['matrix'])
    return correction


def build_chromatic_optics_vary(line, reference):
    """Select IR quadrupoles and set their physical probe steps."""
    optics = line.metadata['correction_knobs']['optics']
    vary = []
    for knob, magnet in zip(optics['knobs'], optics['quadrupoles'], strict=True):
        if re.fullmatch(r'q[fd](?:0[ab]|1[abcd]|[2-9]|1\d|20)[lr]\.\d+\.p', magnet):
            beta = max(reference['betx', magnet], reference['bety', magnet])
            scale = 1e-3 / (float(line[magnet].length) * beta)
            vary.append(xt.Vary(knob, weight=scale, step=.25*scale))
    return vary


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
