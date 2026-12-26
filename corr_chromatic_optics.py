"""Chromatic optics correction with normal quadrupoles and independent acceptance checks.

Responses are prepared on the clean reference only. Actual trials restore the
BPM orbit and tunes and must pass independently evaluated optics guards.
"""
from contextlib import redirect_stderr, redirect_stdout
from copy import copy
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import re

import numpy as np
import xtrack as xt
from commissioning_settings import commissioning_ip_settings
from machine_preparation import enable_mean_radiation, load_correction_line
from optics import ip_twiss, reference_twiss
from ip_references import (IPReference, chromatic_probe_fingerprint, nominal_ip_line,
                           nominal_feedback, parallel_response)
from progress_log import save_json
from correction_progress import optics_event
from constraints import Constraint
from correction import MultiMomentumCorrection
from corr_orbit import rms
from measurement import IPOpticsMeasurement, MultiMomentumAcquisition, MultiMomentumMeasurement
import response_cache as cache
from correction_quality import ip_metrics, target_issues, regressions, require_finite, warning_issues


__all__ = [
    'build_chromatic_optics_correction',
    'ChromaticOpticsCorrection',
    'ChromaticOpticsSettings',
    'prepare_chromatic_optics_responses',
    'validate_chromatic_optics_input',
    'validate_chromatic_optics_checkpoint',
]


def build_chromatic_optics_correction(line, reference, feedback, settings, ip_settings, *,
                                     response, spec, waist, joint_fit, initial_off=None):
    """Bind the nominal response and the guards from the preceding IP stages."""
    correction = ChromaticOpticsEvaluation(line, reference, feedback, settings, ip_settings,
                                           spec, waist=waist, joint_fit=joint_fit, initial_off=initial_off)
    correction.build_optimizer(response, name='Chromatic optics', reference_twiss=correction.base,
                               settings=settings, goal=goal)
    return correction


class ChromaticOpticsCorrection(MultiMomentumCorrection):
    """Own the machine, entry conditions and retained chromatic optics reading."""

    stage = 'chromatic_optics'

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

    def response_spec(self):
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

    @property
    def last(self):
        """Synchronous Twiss for the independent validation scan."""
        return self.last_twiss

    def readback(self):
        """Independently check a reloaded candidate without changing its trims."""
        acquisition = self.scan(ip_twiss(self.line, self.reference), ideal=True)
        self.retain(self.measurement.read(acquisition))
        return self.measured

    def correction_direction(self, measured, *, return_info=False):
        """Return physical quadrupole increments for the supplied reading."""
        result = self._constrained_step(measured, max_scaled_step=20., return_info=return_info)
        if return_info:
            dk, solver = result
            return (dk if solver['success'] else None), solver
        return result

    def correct(self, *, report=None):
        """Refresh the optics with feedback before proposing quadrupole changes."""
        self._reset_iterations()
        self.retain(self.measure())
        return self._iterate(max_iterations=self.optimizer.settings.max_iterations,
                             initial_objective=self.objective(self.measured), report=report)

    def _finish_step(self, row, solver, previous):
        if not row['accepted'] and not solver['success']:
            self.restore()
        failures = row['trials'][-1]['failures'] if row['accepted'] else self.failures(self.measured)
        row.update(solver=solver, acceptance_failures=failures)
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
            return accepted, dict(objective=cost, metrics=self.metrics(candidate), failures=failures)
        return accepted

    def _compute_metrics(self, measured):
        sync, base, bpm = measured[0.], self.base, self.reference.bpm_indices
        metrics = ip_metrics(sync, self.reference)
        metrics.update(
            tune_change=float(max(abs(sync.qx-base.qx), abs(sync.qy-base.qy))),
            beta_change_rms={k: rms(sync[k][bpm]/base[k][bpm]-1) for k in ('betx', 'bety')},
            dx_change_rms_m=rms(sync.dx[bpm]-base.dx[bpm]),
            phase_change_rms={p: rms(sync['dmu'+p][bpm]-base['dmu'+p][bpm]) for p in 'xy'},
            orbit_change_rms_m={p: rms(sync[p][bpm]-base[p][bpm]) for p in 'xy'},
            off_momentum={})
        for d, ref in self.clean_off.items():
            tw = measured[d]
            metrics['off_momentum'][f'{d:+.4f}'] = dict(
                c_minus=float(tw.c_minus), dy_rms_m=rms(tw.dy[bpm]),
                beta_error_rms={k: rms(tw[k][bpm]/ref[k][bpm]-1) for k in ('betx', 'bety')},
                phase_error_rms={p: rms(tw['dmu'+p][bpm]-ref['dmu'+p][bpm]) for p in 'xy'},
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


def prepare_chromatic_optics_responses(reference_dir, *, settings=None, ip_settings=None, allow_build=True):
    """Prepare once, or strictly load the compatible nominal response."""
    settings = settings or ChromaticOpticsSettings()
    settings.validate()
    ip_settings = ip_settings or commissioning_ip_settings()
    reference_dir = Path(reference_dir)
    line, clean = nominal_ip_line(reference_dir, ip_settings)
    evaluation = ChromaticOpticsCorrection(line, clean, nominal_feedback(line, clean),
                                          settings, ip_settings, nominal=True)
    spec = evaluation.spec
    directory = reference_dir/'normal_off_momentum_responses'/cache.fingerprint(spec)
    path = directory/'response.npz'
    if path.exists():
        response = cache.load_ip_response(path, spec)
        optics_event('cached', 'Loaded nominal normal-quadrupole response', cache=str(path), columns=len(evaluation.knobs))
        return clean, spec, response, path
    if not allow_build:
        raise FileNotFoundError(f'Missing compatible chromatic optics cache: {path}. Run 100d_prepare_off_momentum_responses.py first; correction never builds responses.')

    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        matrix = _prepare_optics_matrix(evaluation, directory)
        response = cache.save_ip_response(path, spec, matrix)
    optics_event('cached', 'Normal-quadrupole response ready', cache=str(path), columns=len(evaluation.knobs))
    return clean, spec, response, path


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
    ref = correction.reference
    line = load_correction_line(candidate, ref.reference_dir, start=ref.twiss.name[0])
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
    measured = {0.: ev.last, **ev.last_off}
    for d in ev.settings.validation_offsets:
        try:
            if d in measured:
                tw = measured[d]
            else:
                # At the septum, dispersion puts the outer orbits far from the central orbit.
                # Use the closest measured orbit as the guess, still solving at the requested d.
                nearest = min(measured, key=lambda offset: abs(offset - d))
                tw = ev.off(measured[nearest], offsets=(d,))[d]
            if not all(abs(tw[k] - ev.last[k]) < .5 for k in ('qx', 'qy')):
                raise ValueError('Inconsistent tunes')
            if not np.isfinite([tw.c_minus, *tw.dy[ev.reference.bpm_indices]]).all():
                raise ValueError('Nonfinite coupling or dispersion')
            rows[f'{d:+.4f}'] = dict(qx=tw.qx, qy=tw.qy, c_minus=tw.c_minus,
                                      dy_rms_m=rms(tw.dy[ev.reference.bpm_indices]))
        except (RuntimeError, ValueError, xt.twiss.ClosedOrbitSearchError) as error:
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


def _prepare_optics_matrix(evaluation, directory):
    """Keep the parent's exact local momentum and a checkpoint for each worker."""
    settings, ip_settings = evaluation.settings, evaluation.ip_settings
    reference = evaluation.reference
    evaluation.line.to_json(directory/'nominal.json.gz')
    save_json(directory/'spec.json', evaluation.spec)
    save_json(directory/'job.json', dict(reference_dir=str(reference.reference_dir.resolve()),
        twiss_kwargs=reference.twiss_kwargs, settings=asdict(settings), ip_settings=asdict(ip_settings)))
    total = len(evaluation.knobs)
    progress_files = []
    for i in range(min(settings.response_workers, total)):
        path = directory/f'worker_{i}.json'
        path.unlink(missing_ok=True)
        path.with_suffix('.npz').unlink(missing_ok=True)
        progress_files.append(path)

    def report(done):
        optics_event('preparing_response', f'Chromatic optics response: {done}/{total}',
                     completed=done, total=total)

    report(0)
    return parallel_response(_optics_columns, directory, settings, ip_settings,
                             shape=(len(evaluation.measurement.readings), total),
                             workers=settings.response_workers, report=report,
                             progress_files=progress_files)


def _optics_columns(columns, directory, settings, ip_settings):
    worker = directory/f'worker_{columns.start}'
    with worker.with_suffix('.log').open('w') as stream, redirect_stdout(stream), redirect_stderr(stream):
        job = json.loads((directory/'job.json').read_text())
        spec = json.loads((directory/'spec.json').read_text())
        line = xt.load(directory/'nominal.json.gz', with_progress=False)
        enable_mean_radiation(line)
        reference = IPReference(reference_twiss(line), Path(job['reference_dir']))
        reference.twiss_kwargs = job['twiss_kwargs']
        evaluation = ChromaticOpticsCorrection(line, reference, nominal_feedback(line, reference),
                                               settings, ip_settings, spec, nominal=True)
        values = np.array(line.get(evaluation.knobs), float)
        indices = range(len(values))[columns]
        matrix = np.empty((len(evaluation.measurement.readings), len(indices)))
        for i, j in enumerate(indices, 1):
            matrix[:, i-1] = probe_chromatic_optics_column(evaluation, values, j)
            np.savez_compressed(worker.with_suffix('.npz'), indices=indices[:i], matrix=matrix[:, :i])
            save_json(worker.with_suffix('.json'), dict(completed=i, last_column=j))
            print(f'Column {j+1}/{len(values)}', flush=True)
        return matrix


def chromatic_optics_implementation():
    """Check probe definitions before starting a seed and the actual layout at binding."""
    return chromatic_probe_fingerprint(
        ChromaticOpticsCorrection.__init__, ChromaticOpticsMeasurement, probe_chromatic_optics_column,
        _optics_columns,
        build_chromatic_optics_targets, build_chromatic_optics_vary, build_chromatic_optics_constraints)


class ChromaticOpticsMeasurement(MultiMomentumMeasurement):
    def declarations(self):
        for delta in (0., *self.evaluation.base_off):
            yield build_chromatic_optics_targets(self, delta), build_chromatic_optics_constraints(self, delta)


def goal(optimizer, measured):
    """The reading passes the independent optics guards. Cost is checked separately."""
    return not optimizer.correction.failures(measured)
