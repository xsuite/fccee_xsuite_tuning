"""Chromatic optics correction with normal quadrupoles and independent acceptance checks.

Responses are prepared on the clean reference only. Actual trials restore the
BPM orbit and tunes and must pass independently evaluated optics guards.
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


# Measurement and fit declarations shared by preparation and commissioning.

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


def build_chromatic_optics_targets(measurement, delta):
    """Preserve the incoming machine on momentum and restore clean optics off momentum."""
    target = measurement.target
    norm, bpm = measurement.reference.bpm_norm, measurement.reference.bpm_indices
    if delta:
        ref = measurement.reference_optics[delta]
        prefix = f'off_{delta:+.4f}_'
        return [
            target(lambda m: m[delta].dmux[bpm], ref.dmux[bpm], weight=1/(1e-3*norm), tag=prefix+'phase_x'),
            target(lambda m: m[delta].dmuy[bpm], ref.dmuy[bpm], weight=1/(1e-3*norm), tag=prefix+'phase_y'),
            target(lambda m: m[delta].dx[bpm], ref.dx[bpm], weight=1/(.01*norm), tag=prefix+'dx'),
            target(lambda m: [m[delta].qx, m[delta].qy], [ref.qx, ref.qy], weight=1/.003, tag=prefix+'tunes'),
        ]
    return [
        *on_momentum_targets(measurement, match_ip=False),
        target(lambda m: [m[0.].c_minus_re_0, m[0.].c_minus_im_0], 'preserve', weight=1/3e-4, tag='global_cminus'),
        target(lambda m: m[0.].dx[bpm], 'preserve', weight=1/(.0002*norm), tag='on_dx'),
    ]


def build_chromatic_optics_constraints(measurement, delta, targets, cfg, ip):
    """Prediction limits in physical units. Actual Twiss checks remain independent."""
    bpm, norm = measurement.reference.bpm_indices, measurement.reference.bpm_norm
    if delta:
        limits = []
        tw, ref = measurement.initial[delta], measurement.reference_optics[delta]
        prefix = f'off_{delta:+.4f}_'
        c_limit = max(ip.c_minus_tolerance, cfg.off_coupling_growth * float(tw.c_minus))
        dy_limit = max(cfg.off_dy_floor_m, cfg.off_dy_growth * rms(tw.dy[bpm]))
        # Keep the calibration scales in the weighted Jacobian. These rows
        # contribute only to the physical predictions, never to the fit cost.
        cminus = measurement.target(lambda m: [m[delta].c_minus_re_0, m[delta].c_minus_im_0],
                                    value=None, weight=1/.001, tag=prefix+'cminus')
        dy = measurement.target(lambda m: m[delta].dy[bpm], value=None, weight=1/(.003*norm), tag=prefix+'dy')
        limits.append(Constraint.norm(cminus, limit=c_limit, tag=prefix+'cminus'))
        limits.append(Constraint.rms(dy, limit=dy_limit, tag=prefix+'dy'))
        for key in ('betx', 'bety'):
            name = prefix+'log_'+key
            error = np.log(tw[key][bpm] / ref[key][bpm])
            radius = max(cfg.off_beta_error_floor * norm,
                         cfg.off_beta_error_growth * np.linalg.norm(error))
            beta = measurement.target(lambda m, k=key: np.log(m[delta][k][bpm]),
                                      value=None, weight=1/(.01*norm), tag=name)
            limits.append(Constraint.norm(beta, center=np.log(ref[key][bpm]), limit=radius, tag=name))
        return limits

    limits = ip_constraints(measurement, targets, ip, optics=cfg)
    limits.append(Constraint.rms(targets['on_dx'], center=measurement.initial[0.].dx[bpm],
                                 limit=cfg.on_dx_change_rms_m, tag='on_dx'))
    for key in ('mux', 'muy'):
        name = 'bpm_'+key
        limits.append(Constraint.rms(targets[name], center=measurement.initial[0.][key][bpm],
                                     limit=cfg.on_phase_change_rms, tag=name))
    return limits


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

        # Select the knobs before acquiring their initial values and optics.
        self.vary = build_chromatic_optics_vary(line, reference.twiss)
        self.knobs = [v.name for v in self.vary]
        measurement = self.measurement = MultiMomentumMeasurement(
            line, reference, feedback, offsets=self.momentum_offsets, knobs=self.knobs,
            nominal=nominal, initial_off=initial_off)
        self.reference_optics = measurement.reference_optics

        self.targets, self.constraints = [], []
        for delta in (0., *self.momentum_offsets):
            targets = build_chromatic_optics_targets(measurement, delta)
            self.targets.extend(targets)
            self.constraints.extend(build_chromatic_optics_constraints(
                measurement, delta, {t.tag: t for t in targets}, settings, ip_settings))
        self.retain_initial(measurement.initial)
        self.optimizer = CorrectionOptimizer(
            line=line, name='Chromatic optics', reference_twiss=self.initial[0.], settings=settings,
            vary=self.vary, targets=self.targets, constraints=self.constraints,
            action_results={measurement: self.initial},
            goal=lambda opt, measured: not self.check_goals(measured),
            compute_metrics=lambda opt, measured: self.metrics(measured))
        self.spec = chromatic_response_spec(self, 'chromatic_optics', spec)

    def set(self, values):
        self.feedback.reset()
        self.line.set(self.knobs, values)

    def measure(self, *, ideal=False):
        return self.measurement.measure(ideal=ideal)

    # Measured goals and acceptance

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

    def is_accepted(self, candidate, measured, *, current_cost=None, return_info=False):
        """Require a finite improvement and all guards on the actual optics."""
        if current_cost is None:
            current_cost = self.objective(measured)
        failures = self.check_goals(candidate)
        cost = self.objective(candidate)
        accepted = bool(np.isfinite(cost) and not failures and cost < current_cost)
        if return_info:
            return accepted, dict(objective=cost, metrics=self.metrics(candidate), failures=failures)
        return accepted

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

    # Constrained step and stopping criteria

    def correct(self, *, report=None):
        """Refresh feedback before the first quadrupole step and minimize until stalled."""
        self._reset_iterations()
        self.retain(self.measure())
        return self._iterate(max_iterations=self.settings.max_iterations, stop_on_goal=False,
                             initial_objective=self.objective(self.measured), report=report)

    def _scan_options(self, dk, current_cost):
        return {} if current_cost is None else dict(current_cost=current_cost)

    def _propose(self, measured):
        step, info = self._constrained_step(measured, 20.)
        return (step if info['success'] else None), info

    def _finish_step(self, row, solver, previous):
        if not row['accepted'] and not solver['success']:
            self.restore()
        failures = row['trials'][-1]['failures'] if row['accepted'] else self.check_goals(self.measured)
        row.update(solver=solver, acceptance_failures=failures)
        if not row['accepted']:
            return 'no_improving_trial' if solver['success'] else 'solver_failed'


def _issue(observable, value, limit, delta=0.):
    return dict(stage='chromatic_optics', observable=observable, delta=delta, value=value, limit=limit)
