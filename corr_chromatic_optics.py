"""Chromatic optics correction with normal quadrupoles and independent acceptance checks.

Responses are prepared on the clean reference only. Actual trials restore the
BPM orbit and tunes and must pass independently evaluated optics guards.
"""
from dataclasses import asdict, dataclass
import json
import re

import numpy as np
import xtrack as xt

from constraints import Constraint
from correction import MultiMomentumCorrection
from corr_orbit import rms
from correction_quality import chromatic_metrics, regressions, require_finite, target_issues, warning_issues
from measurement import IPOpticsMeasurement, MultiMomentumAcquisition, MultiMomentumMeasurement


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

    def validate(self):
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
                                     response, spec, waist, joint_fit, initial_off=None):
    """Bind the nominal response and the guards from the preceding IP stages."""
    correction = ChromaticOpticsCorrection(
        line, reference, feedback, settings, ip_settings, spec, initial_off=initial_off)
    correction.waist = waist
    correction.joint_fit = joint_fit
    correction.incoming_issues = correction.issues(correction.metrics())

    correction.build_optimizer(response, name='Chromatic optics', reference_twiss=correction.base,
                               settings=settings)
    return correction


class ChromaticOpticsCorrection(MultiMomentumCorrection):
    """Own the machine, entry conditions and retained chromatic optics reading."""

    stage = 'chromatic_optics'
    incoming_issues = None

    def __init__(self, line, reference, feedback, settings, ip_settings, spec=None, *,
                 initial_off=None, nominal=False):
        self.settings, self.ip_settings = settings, ip_settings
        self.line, self.reference, self.orbit_tune_feedback = line, reference, feedback
        self.vary = build_chromatic_optics_vary(line, reference.twiss)
        self.knobs = [v.name for v in self.vary]
        optics = IPOpticsMeasurement(line, reference.twiss,
                                     observation_names=reference.twiss.name[reference.bpm_indices])
        if nominal:
            reference.off_momentum = self.off(reference.twiss)
        if tuple(reference.off_momentum) != tuple(settings.momentum_offsets):
            raise ValueError('Nominal off-momentum reference offsets differ')
        clean = optics.read(MultiMomentumAcquisition(
            {0.: reference.twiss, **reference.off_momentum}, ideal=True))
        self.clean_off = {d: clean[d] for d in settings.momentum_offsets}

        # Share only the raw tables. This stage has its own instruments and trims.
        if initial_off is not None and tuple(initial_off) != tuple(settings.momentum_offsets):
            raise ValueError('Incoming off-momentum offsets differ')
        initial = self.scan(feedback.base, off=initial_off, ideal=nominal)
        entrance = optics.read(initial)
        self.base = entrance[0.]
        self.base_off = {d: entrance[d] for d in settings.momentum_offsets}
        self.measurement = ChromaticOpticsMeasurement(self, optics, entrance)
        self.measurement.declare_fit(self.vary)
        self.retain_entrance(initial)
        self.spec = self.response_spec()
        if spec is not None:
            if spec != self.spec:
                keys = sorted(k for k in set(spec) | set(self.spec) if spec.get(k) != self.spec.get(k))
                raise ValueError(f'Chromatic optics response mismatch {keys}. Run 100d_prepare_off_momentum_responses.py.')
            self.spec = spec

    def correct(self, *, report=None):
        """Refresh the optics with feedback before proposing quadrupole changes."""
        self._reset_iterations()
        self.retain(self.measure())
        return self._iterate(max_iterations=self.optimizer.settings.max_iterations,
                             initial_objective=self.objective(self.measured), report=report)

    def correction_direction(self, measured, *, return_info=False):
        """Return physical quadrupole increments for the supplied reading."""
        result = self._constrained_step(measured, max_scaled_step=20., return_info=return_info)
        if return_info:
            dk, solver = result
            return (dk if solver['success'] else None), solver
        return result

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

    def check_goals(self, measured=None):
        """Return unmet limits, allowing pre-existing IP excesses only if they do not grow."""
        measured = self.measured if measured is None else measured
        metrics = self.metrics(measured)
        errors = self.change_failures(metrics)
        # Standalone fits have no incoming IP result to compare against.
        if self.incoming_issues is None:
            return self.ip_settings.acceptance_failures(metrics) + errors
        for issue in regressions(self.incoming_issues, self.issues(metrics)):
            errors.append(f"{issue['observable']} {issue['delta']:+.4f}")
        if metrics['tune_change'] > self.feedback.settings.tune_tolerance:
            errors.append('Inner tune tolerance')
        if max(self.feedback.errors(measured[0.]).values()) > self.feedback.settings.orbit_tolerance_m:
            errors.append('Inner orbit tolerance')
        for d, ref in self.clean_off.items():
            if not all(abs(measured[d][k] - ref[k]) < .5 for k in ('qx', 'qy')):
                errors.append(f'Inconsistent modes {d:+.4f}')
        return errors

    def validate_input(self, report):
        """The incoming machine must remain a valid fallback if the fit stalls."""
        report['before'] = self.metrics()
        require_finite(report['before'])
        report['input_validation'] = self.validation_grid()
        for offset, row in report['input_validation'].items():
            if 'error' in row:
                raise ValueError(f"Invalid input optics at {offset}: {row['error']}")
        report['issues'] = self.incoming_issues
        report['warnings'] = warning_issues(report['issues'])
        report['targets_met'] = not report['issues']
        failures = self.check_goals()
        if failures:
            raise ValueError(f'Invalid joint input: {failures}')
        report['initial_objective'] = self.objective(self.entrance)
        if not np.isfinite(report['initial_objective']):
            raise ValueError('Nonfinite input objective')

    def validate_checkpoint(self, candidate):
        """Check the serialized candidate on an independent line with its saved taper."""
        check = self._read_checkpoint(candidate)
        failures = check.check_goals()
        final = check.objective(check.measured)
        if not np.isfinite(final) or final >= self.result['initial_objective']:
            failures.append('No objective improvement after reload')
        actual = check.metrics()
        stages = {name: check.ip_settings.targets_met(name, actual)
                  for name in ('waist', 'chromatic_dy_and_coupling')}
        grid = [dict(offset=float(key), status='failed' if 'error' in row else 'ok', **row)
                for key, row in check.validation_grid().items()]
        failures.extend(f"Invalid optics at {row['offset']:+.4f}" for row in grid if 'error' in row)
        return dict(validation=grid, ip_targets_met=stages, metrics=actual,
                    objective=final, failures=failures)

    def validation_grid(self):
        """Check the standard validation grid, including off-grid mode assignment."""
        rows = {}
        measured = {0.: self.last_twiss, **self.last_off}
        for d in self.settings.validation_offsets:
            try:
                if d in measured:
                    tw = measured[d]
                else:
                    # At the septum, dispersion puts the outer orbits far from the central orbit.
                    # Use the closest measured orbit as the guess, still solving at the requested d.
                    nearest = min(measured, key=lambda offset: abs(offset - d))
                    tw = self.off(measured[nearest], offsets=(d,))[d]
                if not all(abs(tw[k] - self.last_twiss[k]) < .5 for k in ('qx', 'qy')):
                    raise ValueError('Inconsistent tunes')
                if not np.isfinite([tw.c_minus, *tw.dy[self.reference.bpm_indices]]).all():
                    raise ValueError('Nonfinite coupling or dispersion')
                rows[f'{d:+.4f}'] = dict(qx=tw.qx, qy=tw.qy, c_minus=tw.c_minus,
                                          dy_rms_m=rms(tw.dy[self.reference.bpm_indices]))
            except (RuntimeError, ValueError, xt.twiss.ClosedOrbitSearchError) as error:
                rows[f'{d:+.4f}'] = dict(error=repr(error))
        return rows

    def _finish_step(self, row, solver, previous):
        if not row['accepted'] and not solver['success']:
            self.restore()
        failures = row['trials'][-1]['failures'] if row['accepted'] else self.check_goals(self.measured)
        row.update(solver=solver, acceptance_failures=failures)
        if not row['accepted']:
            return 'no_improving_trial' if solver['success'] else 'solver_failed'

    def change_failures(self, metrics):
        cfg, bpm = self.settings, self.reference.bpm_indices
        fail = []

        try:
            require_finite(metrics)
        except ValueError:
            fail.append('Nonfinite optics metrics')
        if metrics['tune_change'] > cfg.on_tune_change:
            fail.append('On-momentum tune change')
        if max(metrics['beta_change_rms'].values()) > cfg.on_beta_change_rms:
            fail.append('On-momentum beta RMS change')
        if metrics['dx_change_rms_m'] > cfg.on_dx_change_rms_m:
            fail.append('On-momentum Dx change')
        if max(metrics['phase_change_rms'].values()) > cfg.on_phase_change_rms:
            fail.append('On-momentum phase change')
        if max(metrics['orbit_change_rms_m'].values()) > cfg.on_orbit_change_rms_m:
            fail.append('On-momentum orbit change')

        for d, base in self.base_off.items():
            row = metrics['off_momentum'][f'{d:+.4f}']
            ref = self.clean_off[d]
            if row['c_minus'] > max(self.ip_settings.c_minus_tolerance,
                                    cfg.off_coupling_growth * float(base.c_minus)):
                fail.append(f'C- {d}')
            if row['dy_rms_m'] > max(cfg.off_dy_floor_m, cfg.off_dy_growth * rms(base.dy[bpm])):
                fail.append(f'Dy {d}')
            for key in ('betx', 'bety'):
                baseline = rms(base[key][bpm]/ref[key][bpm]-1)
                limit = max(cfg.off_beta_error_floor, cfg.off_beta_error_growth * baseline)
                if row['beta_error_rms'][key] > limit:
                    fail.append(f'{key} {d}')
        return fail

    def issues(self, metrics):
        return target_issues('chromatic_optics', metrics, self.ip_settings, self.joint_fit, self.waist)

    def _compute_metrics(self, measured):
        sync, base, bpm = measured[0.], self.base, self.reference.bpm_indices
        metrics = chromatic_metrics(measured, self.reference)
        metrics.update(
            tune_change=float(max(abs(sync.qx-base.qx), abs(sync.qy-base.qy))),
            beta_change_rms={k: rms(sync[k][bpm]/base[k][bpm]-1) for k in ('betx', 'bety')},
            dx_change_rms_m=rms(sync.dx[bpm]-base.dx[bpm]),
            phase_change_rms={p: rms(sync['dmu'+p][bpm]-base['dmu'+p][bpm]) for p in 'xy'},
            orbit_change_rms_m={p: rms(sync[p][bpm]-base[p][bpm]) for p in 'xy'})
        for d, ref in self.clean_off.items():
            tw = measured[d]
            metrics['off_momentum'][f'{d:+.4f}'].update(
                beta_error_rms={k: rms(tw[k][bpm]/ref[k][bpm]-1) for k in ('betx', 'bety')},
                phase_error_rms={p: rms(tw['dmu'+p][bpm]-ref['dmu'+p][bpm]) for p in 'xy'},
                dx_error_rms_m=rms(tw.dx[bpm]-ref.dx[bpm]),
                tune_errors=[float(tw.qx-ref.qx), float(tw.qy-ref.qy)])
        return metrics

    def response_spec(self):
        from ip_references import chromatic_optics_implementation

        ref = self.reference
        optics = self.line.metadata['correction_knobs']['optics']
        magnets = dict(zip(optics['knobs'], optics['quadrupoles'], strict=True))
        reference = json.loads((ref.reference_dir/'reference.json').read_text())
        steps = [v.step for v in self.vary]
        scales = np.array([v.weight for v in self.vary])
        if not self.knobs or len(set(self.knobs)) != len(self.knobs):
            raise ValueError('Expected distinct chromatic optics knobs')
        if not all(np.isfinite(x) and x > 0 for x in [*steps, *scales]):
            raise ValueError('Expected positive chromatic optics weights and probe steps')
        probes = (dict(finite_difference_step=.25) if np.array_equal(steps, .25*scales)
                  else dict(probe_steps=steps))
        return dict(version=1, knobs=self.knobs, magnets=[magnets.get(k) for k in self.knobs],
            scales=scales.tolist(), reference_sha256=reference['reference_sha256'],
            implementation_sha256=chromatic_optics_implementation(),
            xtrack_version=xt.__version__, offsets=list(self.settings.momentum_offsets),
            start=ref.twiss.name[0], method='6d reference, 5d correction at nominal local delta plus offset',
            radiation_method=ref.twiss_kwargs['radiation_method'], delta0=ref.twiss_kwargs['delta0'],
            taper=self.line.metadata['commissioning']['fixed_taper_sha256'],
            inner_feedback='restore baseline BPM orbit and tunes', **probes,
            bpm_names=list(ref.twiss.name[ref.bpm_indices]), blocks=self.measurement.layout)


# Measurement, knobs, targets and constraints shared by 100d and 101.

class ChromaticOpticsMeasurement(MultiMomentumMeasurement):
    def declarations(self):
        for delta in (0., *self.evaluation.base_off):
            yield build_chromatic_optics_targets(self, delta), build_chromatic_optics_constraints(self, delta)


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
    ev = measurement.evaluation
    targets = measurement.targets
    norm, bpm = ev.reference.bpm_norm, ev.reference.bpm_indices
    if delta:
        ref = ev.clean_off[delta]
        prefix = f'off_{delta:+.4f}_'
        return [
            *targets(prefix+'phase_x', lambda t: t[delta].dmux[bpm], value=ref.dmux[bpm], scale=1e-3*norm),
            *targets(prefix+'phase_y', lambda t: t[delta].dmuy[bpm], value=ref.dmuy[bpm], scale=1e-3*norm),
            *targets(prefix+'dx', lambda t: t[delta].dx[bpm], value=ref.dx[bpm], scale=.01*norm),
            *targets(prefix+'tunes', lambda t: [t[delta].qx, t[delta].qy],
                     value=[ref.qx, ref.qy], scale=.003),
        ]
    return [
        *measurement.on_momentum_targets(match_ip=False),
        *targets('global_cminus', lambda t: [t[0.].c_minus_re_0, t[0.].c_minus_im_0], scale=3e-4),
        *targets('on_dx', lambda t: t[0.].dx[bpm], scale=.0002*norm),
    ]


def build_chromatic_optics_constraints(measurement, delta):
    """Prediction limits in physical units. Actual Twiss checks remain independent."""
    ev = measurement.evaluation
    cfg, ip = ev.settings, ev.ip_settings
    bpm = ev.reference.bpm_indices
    rows = measurement.rows
    limits = []
    if delta:
        tw, ref = ev.base_off[delta], ev.clean_off[delta]
        prefix = f'off_{delta:+.4f}_'
        c_limit = max(ip.c_minus_tolerance, cfg.off_coupling_growth * float(tw.c_minus))
        dy_limit = max(cfg.off_dy_floor_m, cfg.off_dy_growth * rms(tw.dy[bpm]))
        cminus = rows(prefix+'cminus', lambda t: [t[delta].c_minus_re_0, t[delta].c_minus_im_0], scale=.001)
        dy = rows(prefix+'dy', lambda t: t[delta].dy[bpm], scale=.003*ev.reference.bpm_norm)
        limits.append(Constraint.norm(cminus, limit=c_limit, tag=prefix+'cminus'))
        limits.append(Constraint.rms(dy, limit=dy_limit, tag=prefix+'dy'))
        for key in ('betx', 'bety'):
            name = prefix+'log_'+key
            error = np.log(tw[key][bpm] / ref[key][bpm])
            radius = max(cfg.off_beta_error_floor * ev.reference.bpm_norm,
                         cfg.off_beta_error_growth * np.linalg.norm(error))
            beta = rows(name, lambda t, k=key: np.log(t[delta][k][bpm]), scale=.01*ev.reference.bpm_norm)
            limits.append(Constraint.norm(beta, center=np.log(ref[key][bpm]), limit=radius, tag=name))
        return limits

    for name in ('ip_alfx', 'ip_alfy'):
        tol = ip.waist_alpha_tolerance
        limits.append(Constraint.bounds(rows(name), lower=-tol, upper=tol, tag=name))
    for key in ('betx', 'bety'):
        name = 'ip_log_'+key
        beta = ev.reference.twiss[key][ev.reference.ip_indices]
        tol = ip.waist_beta_relative_tolerance
        limits.append(Constraint.bounds(rows(name), lower=np.log(beta*(1-tol)),
                                        upper=np.log(beta*(1+tol)), tag=name))
        name = 'bpm_log_'+key
        limits.append(Constraint.rms(rows(name), center=np.log(ev.base[key][bpm]),
                                     limit=cfg.on_beta_change_rms, tag=name))
    tol = ip.ip_dy_tolerance
    limits.append(Constraint.bounds(rows('ip_dy'), lower=-tol, upper=tol, tag='ip_dy'))
    limits.append(Constraint.norm(rows('global_cminus'), limit=ip.c_minus_tolerance, tag='global_cminus'))
    for key in ('f1001', 'f1010'):
        for real, imag in zip(rows('ip_'+key+'_real'), rows('ip_'+key+'_imag'), strict=True):
            limits.append(Constraint.norm([real, imag], limit=ip.ip_rdt_tolerance, tag=key))
    limits.append(Constraint.rms(rows('on_dx'), center=ev.base.dx[bpm],
                                 limit=cfg.on_dx_change_rms_m, tag='on_dx'))
    for key in ('mux', 'muy'):
        name = 'bpm_'+key
        limits.append(Constraint.rms(rows(name), center=ev.base[key][bpm],
                                     limit=cfg.on_phase_change_rms, tag=name))
    return limits
