"""Chromatic optics correction with normal quadrupoles and independent acceptance checks.

Responses are prepared on the clean reference only. Actual trials restore the
BPM orbit and tunes and must pass independently evaluated optics guards.
"""
from copy import copy
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import inspect
import json
import re

import numpy as np
import xtrack as xt
from commissioning_settings import commissioning_ip_settings
from commissioning_radiation import ip_twiss
from ip_references import IP_SOURCES, nominal_ip_line, nominal_feedback
from correction_progress import optics_event
from corr_chromatic_dy_and_coupling import rms
from constraints import Constraint
from beam_measurements import IPOpticsMeasurement, phase_advances
from correction_optimizer import CorrectionOptimizer
from ip_acquisition import MultiMomentumCorrection, MultiMomentumMeasurement
from measurement import Measurement, MultiMomentumAcquisition
import ip_response_cache as cache
from correction_quality import ip_metrics, target_issues, regressions, require_finite, warning_issues


@dataclass(frozen=True)
class ChromaticOpticsSettings:
    momentum_offsets: tuple = (-.003,.003,-.006,.006)
    validation_offsets: tuple = (-.009,-.008,-.006,-.003,0.,.003,.006,.008,.009)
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
        if not self.momentum_offsets or len(set(self.momentum_offsets))!=len(self.momentum_offsets):
            raise ValueError('Distinct nonempty momentum offsets required')
        if any(not np.isfinite(d) or d==0 for d in self.momentum_offsets):
            raise ValueError('Fit offsets must be finite and nonzero')
        if self.max_iterations<1 or self.response_workers<1:
            raise ValueError('Positive iteration and worker counts required')
        for key,value in asdict(self).items():
            if key not in ('momentum_offsets','validation_offsets','max_iterations','response_workers'):
                if not np.isfinite(value) or value<=0:raise ValueError(f'Invalid {key}')


def phase(tw, indices, plane):
    if 'dmu'+plane in tw:
        return tw['dmu'+plane][indices]
    return phase_advances(tw, indices, plane)


def build_chromatic_optics_targets(measurement, delta):
    """Preserve the incoming machine on momentum and restore clean optics off momentum."""
    ev = measurement.evaluation
    targets = measurement.targets
    norm, bpm = ev.reference.bpm_norm, ev.reference.bpm_indices
    if delta:
        ref = ev.clean_off[delta]
        prefix = f'off_{delta:+.4f}_'
        return [
            *targets(prefix+'phase_x', lambda t: phase(t[delta], bpm, 'x'),
                     value=phase(ref, bpm, 'x'), scale=1e-3*norm),
            *targets(prefix+'phase_y', lambda t: phase(t[delta], bpm, 'y'),
                     value=phase(ref, bpm, 'y'), scale=1e-3*norm),
            *targets(prefix+'dx', lambda t: t[delta].dx[bpm], value=ref.dx[bpm], scale=.01*norm),
            *targets(prefix+'tunes', lambda t: [t[delta].qx, t[delta].qy],
                     value=[ref.qx, ref.qy], scale=.003),
        ]
    return [
        *measurement.on_momentum_targets(match_ip=False),
        *targets('global_cminus', lambda t: [t[0.].c_minus_re_0, t[0.].c_minus_im_0], scale=3e-4),
        *targets('on_dx', lambda t: t[0.].dx[bpm], scale=.0002*norm),
    ]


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
            # Keep the original norm calculation before conversion to an RMS limit.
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


class ChromaticOpticsCorrection(MultiMomentumCorrection):
    """Own the machine, entry conditions and retained chromatic optics reading."""

    stage = 'chromatic_optics'

    def __init__(self, line, reference, feedback, settings, ip_settings, spec=None, *,
                 initial_off=None, nominal=False):
        self.settings, self.ip_settings = settings, ip_settings
        self.line, self.reference, self.feedback = line, reference, feedback
        self.vary = build_chromatic_optics_vary(line, reference.twiss)
        self.knobs = [v.name for v in self.vary]
        self.scales = np.array([v.weight for v in self.vary])
        optics = IPOpticsMeasurement(line, reference.twiss,
                                     observation_names=reference.twiss.name[reference.bpm_indices])
        if nominal:
            reference.off_momentum = self.off(reference.twiss)
        if tuple(reference.off_momentum) != tuple(settings.momentum_offsets):
            raise ValueError('Nominal off-momentum reference offsets differ')
        clean = optics.from_acquisition(MultiMomentumAcquisition(
            {0.: reference.twiss, **reference.off_momentum}, ideal=True))
        self.clean_off = {d: clean[d] for d in settings.momentum_offsets}

        # Share only the raw tables. This stage has its own instruments and trims.
        if initial_off is not None and tuple(initial_off) != tuple(settings.momentum_offsets):
            raise ValueError('Incoming off-momentum offsets differ')
        initial = self.scan(feedback.base, off=initial_off, ideal=nominal)
        entrance = optics.from_acquisition(initial)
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

    def response_spec(self):
        ref = self.reference
        optics = self.line.metadata['correction_knobs']['optics']
        magnets = dict(zip(optics['knobs'], optics['quadrupoles'], strict=True))
        reference = json.loads((ref.reference_dir/'reference.json').read_text())
        steps = [v.step for v in self.vary]
        if not self.knobs or len(set(self.knobs)) != len(self.knobs):
            raise ValueError('Expected distinct chromatic optics knobs')
        if not all(np.isfinite(x) and x > 0 for x in [*steps, *self.scales]):
            raise ValueError('Expected positive chromatic optics weights and probe steps')
        probes = (dict(finite_difference_step=.25) if np.array_equal(steps, .25*self.scales)
                  else dict(probe_steps=steps))
        return dict(version=1, knobs=self.knobs, magnets=[magnets.get(k) for k in self.knobs],
            scales=self.scales.tolist(), reference_sha256=reference['reference_sha256'],
            implementation_sha256=chromatic_optics_implementation(),
            xtrack_version=xt.__version__, offsets=list(self.settings.momentum_offsets),
            start=self.ip_settings.start, method='6d reference, 5d correction at nominal local delta plus offset',
            radiation_method=ref.twiss_kwargs['radiation_method'], delta0=ref.twiss_kwargs['delta0'],
            taper=self.line.metadata['commissioning']['fixed_taper_sha256'],
            inner_feedback='restore baseline BPM orbit and tunes', **probes,
            bpm_names=list(ref.twiss.name[ref.bpm_indices]), blocks=self.measurement.layout)

    @property
    def last(self):
        """Synchronous Twiss for the independent validation scan."""
        return self.last_twiss

    def evaluate(self, *, ideal=False):
        """Compatibility with array-based probes and standalone studies."""
        self.retain(self.measure(ideal=ideal))
        return self.measured.vector

    def readback(self):
        """Independently check a reloaded candidate without changing its trims."""
        acquisition = self.scan(ip_twiss(self.line, self.reference), ideal=True)
        self.retain(self.measurement.from_acquisition(acquisition))
        return self.measured.vector

    def correction_direction(self, measured, *, return_info=False):
        """Return physical quadrupole increments for the supplied reading."""
        return _propose(self.optimizer, measured, measured.acquisition.knob_values,
                        self.entrance.acquisition.knob_values, return_info=return_info)

    def correct(self, *, report=None):
        """Refresh the optics with feedback before proposing quadrupole changes."""
        self.retain(self.measure())
        return self._run_iterations(self.objective(self.measured), report)

    def _finish_step(self, row, trials, solver, previous):
        if not row['accepted'] and not solver['success']:
            self.restore()
        failures = trials[-1]['failures'] if row['accepted'] else self.failures(self.measured)
        row.update(solver=solver, trials=trials, acceptance_failures=failures)
        if not row['accepted']:
            return 'no_improving_trial' if solver['success'] else 'solver_failed'

    def is_accepted(self, candidate, measured, *, current_cost=None, return_info=False):
        """Require a finite improvement and all guards on the actual optics."""
        if current_cost is None:
            current_cost = self.objective(measured)
        failures = self.failures(candidate)
        cost = self.objective(candidate)
        accepted = bool(np.isfinite(cost) and not failures and cost < current_cost)
        if return_info:
            return accepted, dict(objective=cost, failures=failures)
        return accepted

    def _compute_metrics(self, measured):
        sync, base, bpm = measured[0.], self.base, self.reference.bpm_indices
        metrics = ip_metrics(sync, self.reference)
        metrics.update(
            tune_change=float(max(abs(sync.qx-base.qx), abs(sync.qy-base.qy))),
            beta_change_rms={k: rms(sync[k][bpm]/base[k][bpm]-1) for k in ('betx', 'bety')},
            dx_change_rms_m=rms(sync.dx[bpm]-base.dx[bpm]),
            phase_change_rms={p: rms(phase(sync, bpm, p)-phase(base, bpm, p)) for p in 'xy'},
            orbit_change_rms_m={p: rms(sync[p][bpm]-base[p][bpm]) for p in 'xy'},
            off_momentum={})
        for d, ref in self.clean_off.items():
            tw = measured[d]
            metrics['off_momentum'][f'{d:+.4f}'] = dict(
                c_minus=float(tw.c_minus), dy_rms_m=rms(tw.dy[bpm]),
                beta_error_rms={k: rms(tw[k][bpm]/ref[k][bpm]-1) for k in ('betx', 'bety')},
                phase_error_rms={p: rms(phase(tw, bpm, p)-phase(ref, bpm, p)) for p in 'xy'},
                dx_error_rms_m=rms(tw.dx[bpm]-ref.dx[bpm]),
                tune_errors=[float(tw.qx-ref.qx), float(tw.qy-ref.qy)])
        return metrics

    def failures(self, measured=None):
        metrics = self.metrics(measured)
        return self.ip_settings.acceptance_failures(metrics) + self.change_failures(metrics)

    def change_failures(self, metrics):
        cfg, bpm = self.settings, self.reference.bpm_indices
        fail = []

        def finite_tree(value):
            if isinstance(value, dict):
                return all(finite_tree(v) for v in value.values())
            return bool(np.all(np.isfinite(value)))

        if not finite_tree(metrics):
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


class ChromaticOpticsEvaluation(ChromaticOpticsCorrection):
    """Keep the nominal response layout. Check the extra guards on actual optics."""

    def __init__(self, *args, waist, joint_fit, initial_off=None):
        super().__init__(*args, initial_off=initial_off)
        self.waist = waist
        self.joint_fit = joint_fit
        self.incoming_issues = self.issues(self.metrics())

    def issues(self, metrics):
        return target_issues('chromatic_optics', metrics, self.ip_settings, self.joint_fit, self.waist)

    def _compute_metrics(self, measured):
        result = super()._compute_metrics(measured)
        obs = self.reference.bpm_indices
        result['dy_rms_m'] = rms(measured[0.].dy[obs])
        for d, tw in measured.items():
            row = result['off_momentum'][f'{d:+.4f}'] if d else result
            row['bpm_rdt_rms'] = {k: rms(abs(tw[k][obs])) for k in ('f1001', 'f1010')}
        return result

    def failures(self, measured=None):
        measured = self.measured if measured is None else measured
        metrics = self.metrics(measured)
        # Compare absolute IP and waist limits against the incoming issues once.
        errors = self.change_failures(metrics)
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


def validation(ev):
    """Check the standard validation grid, including off-grid mode assignment."""
    rows = {}
    for d in ev.settings.validation_offsets:
        try:
            if d == 0:
                tw = ev.last
            elif d in ev.last_off:
                tw = ev.last_off[d]
            else:
                tw = ev.off(ev.last, offsets=(d,))[d]
            if not all(abs(tw[k] - ev.last[k]) < .5 for k in ('qx', 'qy')):
                raise ValueError('Inconsistent tunes')
            if not np.isfinite([tw.c_minus, *tw.dy[ev.reference.bpm_indices]]).all():
                raise ValueError('Nonfinite coupling or dispersion')
            rows[f'{d:+.4f}'] = dict(qx=tw.qx, qy=tw.qy, c_minus=tw.c_minus,
                                      dy_rms_m=rms(tw.dy[ev.reference.bpm_indices]))
        except (RuntimeError, ValueError) as error:
            rows[f'{d:+.4f}'] = dict(error=repr(error))
    return rows


def probe_chromatic_optics_column(evaluation, values, index):
    """Centered physical Vary step, per unit scaled knob change."""
    vary = evaluation.vary[index]
    dv = np.zeros(len(values))
    dv[index] = vary.step
    try:
        evaluation.set(values+dv)
        plus = evaluation.evaluate(ideal=True)
        evaluation.set(values-dv)
        minus = evaluation.evaluate(ideal=True)
        return (plus-minus) / (2 * vary.step / vary.weight)
    finally:
        evaluation.set(values)


def chromatic_optics_implementation():
    """Check declarations before starting a seed, then check the actual layout at binding."""
    from beam_measurements import (BetaMeasurement, CouplingMeasurement, DispersionMeasurement,
                                   PhaseMeasurement, TuneMeasurement)
    from corr_orbit import OrbitMeasurement
    from measurement import Acquisition
    sources = (Acquisition, MultiMomentumAcquisition, Measurement, *IP_SOURCES,
               IPOpticsMeasurement, BetaMeasurement, CouplingMeasurement,
               DispersionMeasurement, OrbitMeasurement, PhaseMeasurement, TuneMeasurement, phase_advances,
               ChromaticOpticsCorrection, ChromaticOpticsMeasurement,
               probe_chromatic_optics_column,
               build_chromatic_optics_targets, build_chromatic_optics_vary,
               build_chromatic_optics_constraints, phase)
    return hashlib.sha256(''.join(inspect.getsource(f) for f in sources).encode()).hexdigest()


def prepare_chromatic_optics_responses(reference_dir, *, settings=None, ip_settings=None, allow_build=True):
    """Prepare once, or strictly load the compatible nominal response."""
    settings = settings or ChromaticOpticsSettings()
    settings.validate()
    ip_settings = ip_settings or commissioning_ip_settings()
    reference_dir = Path(reference_dir)
    line, clean = nominal_ip_line(reference_dir, ip_settings)
    evaluation = ChromaticOpticsCorrection(line, clean, nominal_feedback(line, clean),
                                          settings, ip_settings, nominal=True)
    spec=evaluation.spec
    root = reference_dir/'normal_off_momentum_responses'
    directory = root/cache.fingerprint(spec)
    path = directory/'response.npz'
    if path.exists():
        response = cache.load(path, spec)
        optics_event('cached', 'Loaded nominal normal-quadrupole response', cache=str(path), columns=len(evaluation.knobs))
        return clean, spec, response, path
    if not allow_build:
        raise FileNotFoundError(f'Missing compatible chromatic optics cache: {path}. Run 100d_prepare_off_momentum_responses.py first; correction never builds responses.')
    from chromatic_optics_workers import measure_parallel
    matrix=measure_parallel(evaluation,directory,settings,ip_settings,
        report=lambda done,total:optics_event('preparing_response',f'Chromatic optics response: {done}/{total}',completed=done,total=total))
    response=cache.save(path,spec,matrix)
    optics_event('cached','Normal-quadrupole response ready',cache=str(path),columns=len(evaluation.knobs))
    return clean,spec,response,path


class ChromaticOpticsMeasurement(MultiMomentumMeasurement):
    def declarations(self):
        for delta in (0., *self.evaluation.base_off):
            yield build_chromatic_optics_targets(self, delta), build_chromatic_optics_constraints(self, delta)

    def bind_limits(self, limits):
        """Preserve the normalization used in the cached fit, including roundoff."""
        rows = self.readings
        for i, row in enumerate(rows):
            row.value = self.evaluation.target[i] * self.scales[i]
        positions = {t: i for i, t in enumerate(rows)}
        self.constraints = []
        for limit in limits:
            for group in limit.bind(positions, rows).groups():
                indices = group['indices']
                scale = self.scales[indices[0]]
                normalized = dict(name=limit.tag, indices=indices, center=group['center']/scale,
                                  radius=group['radius']/scale)
                self.constraints.append(self.constraint(normalized, rows))

    def constraint(self, group, targets):
        """Convert one cached-layout group, retaining its original physical limit."""
        indices = group['indices']
        rows = [targets[i] for i in indices]
        scale = self.scales[indices[0]]
        if not np.all(self.scales[indices] == scale):
            raise ValueError('Chromatic optics constraint mixes different observable scales')
        center = group['center'] * scale
        radius = group['radius'] * scale
        name = group['name']
        if len(rows) == 1:
            return Constraint.bounds(rows, lower=center-radius, upper=center+radius,
                                     tag=rows[0].tag)
        if name.endswith('cminus') or name in ('f1001', 'f1010'):
            return Constraint.norm(rows, center=center, limit=radius, tag=rows[0].tag)
        return Constraint.rms(rows, center=center, limit=radius/np.sqrt(len(rows)), tag=name)


def compute_metrics(optimizer, measured):
    return optimizer.correction.metrics(measured)


def goal(optimizer, measured):
    """The reading passes the independent optics guards. Cost is checked separately."""
    return not optimizer.correction.failures(measured)


def build_chromatic_optics_correction(line, reference, feedback, settings, ip_settings, *,
                                     response, spec, waist, joint_fit, initial_off=None):
    """Bind the nominal response and the guards from the preceding IP stages."""
    correction = ChromaticOpticsEvaluation(line, reference, feedback, settings, ip_settings,
                                           spec, waist=waist, joint_fit=joint_fit, initial_off=initial_off)
    build_chromatic_optics_optimizer(correction, response)
    return correction


def build_chromatic_optics_optimizer(correction, response):
    """Bind the nominal cache without reevaluating the machine or changing its layout."""
    measurement, vary = correction.measurement, correction.vary
    scales = measurement.scales
    optimizer = CorrectionOptimizer(
        line=correction.line, reference_twiss=correction.base, settings=correction.settings,
        name='Chromatic optics', vary=vary, targets=measurement.objectives,
        constraints=measurement.constraints, action_results={measurement: correction.measured},
        compute_metrics=compute_metrics, goal=goal)
    optimizer.measurement = measurement
    optimizer.correction = correction
    correction.optimizer = optimizer
    # Each target's key is its original cache row. Restore physical derivatives
    # in optimizer order before Xdeps applies Target and Vary weights.
    order = [target.tar[1] for target in optimizer.targets]
    matrix = response['matrix'][order]
    matrix *= scales[order, None]
    matrix /= correction.scales
    optimizer.set_response(matrix)
    return optimizer


def _propose(optimizer, measured, knobs, initial, *, return_info):
    result = optimizer.compute_constrained_lstsq_step(
        action_results={optimizer.measurement: measured}, knob_values=knobs,
        knob_regularization_weight=optimizer.correction.knob_regularization_weight,
        knob_regularization_target=initial,
        max_scaled_step=20., return_info=return_info)
    if return_info:
        dk, solver = result
        return (dk if solver['success'] else None), solver
    return result


def validate_chromatic_optics_input(correction, report):
    """The incoming machine must remain a valid fallback if the fit stalls."""
    report['before'] = correction.metrics()
    require_finite(report['before'])
    report['input_validation'] = validation(correction)
    for offset, row in report['input_validation'].items():
        if 'error' in row:
            raise ValueError(f"Invalid input optics at {offset}: {row['error']}")
    report['issues'] = correction.incoming_issues
    report['warnings'] = warning_issues(report['issues'])
    report['targets_met'] = not report['issues']
    failures = correction.failures()
    if failures:
        raise ValueError(f'Invalid joint input: {failures}')
    report['initial_objective'] = correction.objective(correction.entrance)
    if not np.isfinite(report['initial_objective']):
        raise ValueError('Nonfinite input objective')


def validate_chromatic_optics_checkpoint(correction, candidate):
    """Check the serialized candidate on an independent line with its saved taper."""
    line = xt.load(candidate, with_progress=False)
    line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    line.configure_radiation(model='mean')
    check = copy(correction)
    check.line = line
    check.readback()
    failures = check.failures()
    final = check.objective(check.measured)
    if not np.isfinite(final) or final >= correction.result['initial_objective']:
        failures.append('No objective improvement after reload')
    actual = check.metrics()
    stages = {name: check.ip_settings.targets_met(name, actual)
              for name in ('waist', 'chromatic_dy_and_coupling')}
    grid = [dict(offset=float(key), status='failed' if 'error' in row else 'ok', **row)
            for key, row in validation(check).items()]
    failures.extend(f"Invalid optics at {row['offset']:+.4f}" for row in grid if 'error' in row)
    return dict(validation=grid, ip_targets_met=stages, metrics=actual,
                objective=final, failures=failures)
