"""Chromatic optics correction with normal quadrupoles and independent acceptance checks.

Responses are prepared on the clean reference only. Actual trials restore the
BPM orbit and tunes and must pass independently evaluated optics guards.
"""
from copy import copy
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import hashlib
import inspect
import json
import logging
import re
import shutil
import time

import numpy as np
import xtrack as xt
from corr_ip import (IPSettings, Model, Feedback, nominal_model, orbit_response_data,
                     run_ip_correction)
from commissioning_radiation import load_correction_line
from radiation_tools import report_json, save_json
from corr_chromatic_dy_and_coupling import JointOrbitTuneFeedback, rms
from corr_joint_ip import load_radiating_checkpoint
from constraints import Constraint, response_targets
from correction_optimizer import CorrectionOptimizer
import ip_response_cache as cache
from correction_quality import joint_limits, target_issues, regressions, require_finite, warning_issues

logger=logging.getLogger(__name__)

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


def event(status,message,**data):
    logger.info(message,extra={'event':'chromatic_optics_progress',
        'progress':dict(status=status,message=message,**data)})


def plan_chromatic_optics():
    logger.info('Optional chromatic optics planned',extra={
        'event':'chromatic_optics_planned','progress':{}})


def phase(tw, indices, plane):
    mu=tw['mu'+plane][indices]
    return np.diff(np.r_[mu,mu[0]+tw['q'+plane]])


def build_chromatic_optics_targets(measurement, delta):
    """Preserve the incoming machine on momentum and restore clean optics off momentum."""
    ev = measurement.evaluation
    targets = measurement.targets
    norm = ev.model.norm
    if delta:
        ref = ev.clean_off[delta]
        bpm = ev.model.obs
        prefix = f'off_{delta:+.4f}_'
        return [
            *targets(prefix+'phase_x', value=phase(ref, bpm, 'x'), scale=1e-3*norm),
            *targets(prefix+'phase_y', value=phase(ref, bpm, 'y'), scale=1e-3*norm),
            *targets(prefix+'dx', value=ref.dx[bpm], scale=.01*norm),
            *targets(prefix+'tunes', value=[ref.qx, ref.qy], scale=.003),
        ]

    # With no explicit value the target is the reading at entry to this stage.
    objective = [
        *targets('tunes', scale=1e-4),
        *targets('bpm_x', scale=2e-6*norm), *targets('bpm_y', scale=2e-6*norm),
        *targets('bpm_log_betx', scale=.01*norm), *targets('bpm_log_bety', scale=.01*norm),
        *targets('bpm_mux', scale=1e-3*norm), *targets('bpm_muy', scale=1e-3*norm),
        *targets('ip_alfx', scale=.01), *targets('ip_alfy', scale=.01),
        *targets('ip_log_betx', scale=.005), *targets('ip_log_bety', scale=.005),
    ]
    for key in ('f1001', 'f1010'):
        for part in ('real', 'imag'):
            objective.extend(targets(f'ip_{key}_{part}', scale=3e-4))
            objective.extend(targets(f'bpm_{key}_{part}', scale=2e-3*norm))
    objective.extend([
        *targets('ip_dy', scale=1e-6), *targets('ip_dpy', scale=1e-4),
        *targets('bpm_dy', scale=1e-4*norm), *targets('global_cminus', scale=3e-4),
        *targets('on_dx', scale=.0002*norm),
    ])
    return objective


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
    bpm = ev.model.obs
    rows = measurement.rows
    limits = []
    if delta:
        tw, ref = ev.base_off[delta], ev.clean_off[delta]
        prefix = f'off_{delta:+.4f}_'
        c_limit = max(ip.c_minus_tolerance, cfg.off_coupling_growth * float(tw.c_minus))
        dy_limit = max(cfg.off_dy_floor_m, cfg.off_dy_growth * rms(tw.dy[bpm]))
        limits.append(Constraint.norm(rows(prefix+'cminus'), limit=c_limit, tag=prefix+'cminus'))
        limits.append(Constraint.rms(rows(prefix+'dy'), limit=dy_limit, tag=prefix+'dy'))
        for key in ('betx', 'bety'):
            name = prefix+'log_'+key
            error = np.log(tw[key][bpm] / ref[key][bpm])
            # Keep the original norm calculation before conversion to an RMS limit.
            radius = max(cfg.off_beta_error_floor * ev.model.norm,
                         cfg.off_beta_error_growth * np.linalg.norm(error))
            limits.append(Constraint.norm(rows(name), center=np.log(ref[key][bpm]), limit=radius, tag=name))
        return limits

    for name in ('ip_alfx', 'ip_alfy'):
        tol = ip.waist_alpha_tolerance
        limits.append(Constraint.bounds(rows(name), lower=-tol, upper=tol, tag=name))
    for key in ('betx', 'bety'):
        name = 'ip_log_'+key
        beta = ev.clean.ref[key][ev.model.ii]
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


class NormalEvaluation:
    def __init__(self, model, clean, feedback, settings, ip_settings, spec=None):
        self.settings, self.ip_settings = settings, ip_settings
        self.model, self.clean, self.feedback = model, clean, feedback
        self.line = model.line
        self.base = feedback.base
        self.base_off = self.off(self.base)
        self.clean_off = getattr(clean, 'off_momentum', None)
        if self.clean_off is None:
            self.clean_off = self.off(clean.ref, line=clean.line)
        if tuple(self.clean_off) != tuple(settings.momentum_offsets):
            raise ValueError('Nominal off-momentum reference offsets differ')

        self.vary = build_chromatic_optics_vary(self.line, clean.ref)
        self.knobs = [v.name for v in self.vary]
        self.scales = np.array([v.weight for v in self.vary])
        self.measurement = ChromaticOpticsMeasurement(self)
        self.measurement.declare_fit()
        self.spec = self.response_spec()
        if spec is not None:
            if spec['implementation_sha256'] in compatible_implementations():
                self.spec['implementation_sha256'] = spec['implementation_sha256']
            if spec != self.spec:
                keys = sorted(k for k in set(spec) | set(self.spec) if spec.get(k) != self.spec.get(k))
                raise ValueError(f'Chromatic optics response mismatch {keys}. Run 100d_prepare_off_momentum_responses.py.')
            self.spec = spec
        self.last, self.last_off = self.base, self.base_off

    def response_spec(self):
        model = self.model
        optics = self.line.metadata['correction_knobs']['optics']
        magnets = dict(zip(optics['knobs'], optics['quadrupoles'], strict=True))
        reference = json.loads((model.reference_dir/'reference.json').read_text())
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
            radiation_method=model.kw['radiation_method'], delta0=model.kw['delta0'],
            taper=self.line.metadata['commissioning']['fixed_taper_sha256'],
            inner_feedback='restore baseline BPM orbit and tunes', **probes,
            bpm_names=[model.names[i] for i in model.obs],
            blocks=[dict(name=name, length=sl.stop-sl.start, scale=float(scale))
                    for name, (sl, scale) in self.slices.items()])

    def off(self,sync,line=None,offsets=None):
        offsets=self.settings.momentum_offsets if offsets is None else offsets
        line=self.line if line is None else line
        result={}
        for d in offsets:
            result[d]=line.twiss(method='5d',delta0=self.model.kw['delta0']+d,
                co_guess=sync.particle_on_co,radiation_method=self.model.kw['radiation_method'],chrom=False,
                coupling_edw_teng=True,steps_R_matrix=self.model.kw['steps_R_matrix'])
        return result

    def blocks(self, sync, off):
        """Available readings and default scales for rows used only by constraints."""
        m = self.model
        blocks = m.blocks(sync, 'coupling_dispersion')
        blocks.append(('on_dx', sync.dx[m.obs], 1.))
        for d, tw in off.items():
            prefix = f'off_{d:+.4f}_'
            blocks.extend([
                (prefix+'phase_x', phase(tw, m.obs, 'x'), 1.),
                (prefix+'phase_y', phase(tw, m.obs, 'y'), 1.),
                (prefix+'dx', tw.dx[m.obs], 1.),
                (prefix+'tunes', np.array([tw.qx, tw.qy]), 1.),
                (prefix+'cminus', np.array([tw.c_minus_re_0, tw.c_minus_im_0]), .001),
                (prefix+'dy', tw.dy[m.obs], .003*m.norm),
                (prefix+'log_betx', np.log(tw.betx[m.obs]), .01*m.norm),
                (prefix+'log_bety', np.log(tw.bety[m.obs]), .01*m.norm),
            ])
        return blocks

    def vector(self,sync,off):
        values = {name: v for name, v, _ in self.blocks(sync, off)}
        return np.concatenate([values[name]/scale for name, (_, scale) in self.slices.items()])

    def set(self,values):
        self.feedback.reset();self.line.set(self.knobs,values)

    def evaluate(self):
        self.last,_=self.feedback.both()
        self.last_off=self.off(self.last)
        return self.vector(self.last,self.last_off)

    def metrics(self):
        metrics=self.model.metrics(self.last)
        metrics['tune_change']=float(max(abs(self.last.qx-self.base.qx),abs(self.last.qy-self.base.qy)))
        metrics['beta_change_rms']={k:float(np.sqrt(np.mean((self.last[k][self.model.obs]/self.base[k][self.model.obs]-1)**2))) for k in ('betx','bety')}
        metrics['dx_change_rms_m']=float(np.sqrt(np.mean((self.last.dx[self.model.obs]-self.base.dx[self.model.obs])**2)))
        metrics['phase_change_rms']={p:float(np.sqrt(np.mean((phase(self.last,self.model.obs,p)-phase(self.base,self.model.obs,p))**2))) for p in ('x','y')}
        metrics['orbit_change_rms_m']={p:float(np.sqrt(np.mean((self.last[p][self.model.obs]-self.base[p][self.model.obs])**2))) for p in ('x','y')}
        metrics['off_momentum']={}
        for d,t in self.last_off.items():
            ref=self.clean_off[d]
            metrics['off_momentum'][f'{d:+.4f}']=dict(c_minus=float(t.c_minus),
                dy_rms_m=float(np.sqrt(np.mean(t.dy[self.model.obs]**2))),
                beta_error_rms={k:float(np.sqrt(np.mean((t[k][self.model.obs]/ref[k][self.model.obs]-1)**2))) for k in ('betx','bety')},
                phase_error_rms={q:float(np.sqrt(np.mean((phase(t,self.model.obs,q)-phase(ref,self.model.obs,q))**2))) for q in ('x','y')},
                dx_error_rms_m=float(np.sqrt(np.mean((t.dx[self.model.obs]-ref.dx[self.model.obs])**2))),
                tune_errors=[float(t.qx-ref.qx),float(t.qy-ref.qy)])
        return metrics

    def failures(self):
        metrics=self.metrics();fail=self.ip_settings.acceptance_failures(metrics)
        cfg=self.settings
        def finite_tree(value):
            if isinstance(value,dict):return all(finite_tree(v) for v in value.values())
            return bool(np.all(np.isfinite(value)))
        if not finite_tree(metrics):fail.append('Nonfinite optics metrics')
        if metrics['tune_change']>cfg.on_tune_change:fail.append('On-momentum tune change')
        if max(metrics['beta_change_rms'].values())>cfg.on_beta_change_rms:fail.append('On-momentum beta RMS change')
        if metrics['dx_change_rms_m']>cfg.on_dx_change_rms_m:fail.append('On-momentum Dx change')
        if max(metrics['phase_change_rms'].values())>cfg.on_phase_change_rms:fail.append('On-momentum phase change')
        if max(metrics['orbit_change_rms_m'].values())>cfg.on_orbit_change_rms_m:fail.append('On-momentum orbit change')
        for d,t in self.base_off.items():
            row=metrics['off_momentum'][f'{d:+.4f}'];ref=self.clean_off[d]
            if row['c_minus']>max(self.ip_settings.c_minus_tolerance,self.settings.off_coupling_growth*float(t.c_minus)):fail.append(f'C- {d}')
            if row['dy_rms_m']>max(self.settings.off_dy_floor_m,self.settings.off_dy_growth*np.sqrt(np.mean(t.dy[self.model.obs]**2))):fail.append(f'Dy {d}')
            for k in ('betx','bety'):
                baseline=np.sqrt(np.mean((t[k][self.model.obs]/ref[k][self.model.obs]-1)**2))
                if row['beta_error_rms'][k]>max(cfg.off_beta_error_floor,cfg.off_beta_error_growth*baseline):fail.append(f'{k} {d}')
        return fail


def joint_failures(metrics, waist, ip, fit):
    """Strict target labels used for diagnostics and standalone comparisons."""
    return [label for _, _, value, limit, rtol, label in joint_limits(metrics, waist, ip, fit)
            if not value <= limit * (1 + rtol)]


class ChromaticOpticsEvaluation(NormalEvaluation):
    """Keep the nominal response layout. Check the extra guards on actual optics."""

    def __init__(self, *args, waist, joint_fit):
        super().__init__(*args)
        self.waist = waist
        self.joint_fit = joint_fit
        self.incoming_issues = self.issues(self.metrics())

    def issues(self, metrics):
        return target_issues('chromatic_optics', metrics, self.ip_settings, self.joint_fit, self.waist)

    def metrics(self):
        result = super().metrics()
        obs = self.model.obs
        result['dy_rms_m'] = rms(self.last.dy[obs])
        for d, tw in [(0., self.last), *self.last_off.items()]:
            row = result['off_momentum'][f'{d:+.4f}'] if d else result
            row['bpm_rdt_rms'] = {k: rms(abs(tw[k][obs])) for k in ('f1001', 'f1010')}
        return result

    def failures(self):
        metrics = self.metrics()
        # Keep the independent change guards. Apply absolute IP targets once,
        # together with the BPM and waist-relative limits at every offset.
        absolute = self.ip_settings.acceptance_failures(metrics)
        errors = [error for error in super().failures() if error not in absolute]
        for issue in regressions(self.incoming_issues, self.issues(metrics)):
            errors.append(f"{issue['observable']} {issue['delta']:+.4f}")
        if metrics['tune_change'] > self.feedback.tune_tolerance:
            errors.append('Inner tune tolerance')
        if max(self.feedback.errors(self.last).values()) > self.feedback.orbit_tolerance_m:
            errors.append('Inner orbit tolerance')
        for d, tw in self.last_off.items():
            if not all(abs(tw[k] - self.clean_off[d][k]) < .5 for k in ('qx', 'qy')):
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
            if not np.isfinite([tw.c_minus, *tw.dy[ev.model.obs]]).all():
                raise ValueError('Nonfinite coupling or dispersion')
            rows[f'{d:+.4f}'] = dict(qx=tw.qx, qy=tw.qy, c_minus=tw.c_minus,
                                      dy_rms_m=rms(tw.dy[ev.model.obs]))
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
        plus = evaluation.evaluate()
        evaluation.set(values-dv)
        minus = evaluation.evaluate()
        return (plus-minus) / (2 * vary.step / vary.weight)
    finally:
        evaluation.set(values)


def chromatic_optics_implementation():
    """Check declarations before starting a seed, then check the actual layout at binding."""
    sources = (NormalEvaluation, ChromaticOpticsMeasurement, probe_chromatic_optics_column,
               build_chromatic_optics_targets, build_chromatic_optics_vary,
               build_chromatic_optics_constraints, phase, Feedback, Model)
    return hashlib.sha256(''.join(inspect.getsource(f) for f in sources).encode()).hexdigest()


def compatible_implementations():
    """Only this exact refactor can also read the verified e0adc21 response format."""
    current = chromatic_optics_implementation()
    if current == '96c1fcbeb9cc1a5b871c944818dff6a4f83fe42583a1b99cf46d5479e1043829':
        return current, 'a35cbf7eab761437f72f9f39b4bfa79039f2f518043534eef281b5664fb1048c'
    return (current,)


def prepare_chromatic_optics_responses(reference_dir, *, settings=None, ip_settings=None, allow_build=True):
    """Prepare once, or strictly load the compatible nominal response."""
    settings=settings or ChromaticOpticsSettings();settings.validate()
    ip_settings=ip_settings or IPSettings(waist_alpha_tolerance=.03,c_minus_tolerance=5e-4)
    reference_dir=Path(reference_dir)
    clean=nominal_model(reference_dir,ip_settings)
    evaluation=NormalEvaluation(clean,clean,Feedback(clean,clean.twiss(),orbit_response_data(reference_dir)),settings,ip_settings)
    spec=evaluation.spec
    root = reference_dir/'normal_off_momentum_responses'
    for implementation in compatible_implementations():
        candidate = dict(spec, implementation_sha256=implementation)
        path = root/cache.fingerprint(candidate)/'response.npz'
        if path.exists():
            response = cache.load(path, candidate)
            event('cached', 'Loaded nominal normal-quadrupole response', cache=str(path), columns=len(evaluation.knobs))
            return clean, candidate, response, path
    directory = root/cache.fingerprint(spec)
    path = directory/'response.npz'
    if not allow_build:
        raise FileNotFoundError(f'Missing compatible chromatic optics cache: {path}. Run 100d_prepare_off_momentum_responses.py first; correction never builds responses.')
    from chromatic_optics_workers import measure_parallel
    matrix=measure_parallel(evaluation,directory,settings,ip_settings,
        report=lambda done,total:event('preparing_response',f'Chromatic optics response: {done}/{total}',completed=done,total=total))
    response=cache.save(path,spec,matrix)
    event('cached','Normal-quadrupole response ready',cache=str(path),columns=len(evaluation.knobs))
    return clean,spec,response,path


def objective(evaluation,residual,total):
    return float(residual[evaluation.fit]@residual[evaluation.fit]+.03**2*(total@total))


class ChromaticOpticsMeasurement(xt.Action):
    """Share each reading between objectives, constraints and response probes."""

    def __init__(self, evaluation):
        self.evaluation = evaluation
        self.readings = {}
        self.block_scales = {}
        self.tags = []

    def rows(self, name, *, scale=None):
        """Register an observable once, including rows used only by constraints."""
        if name not in self.readings:
            values, default_scale = self.incoming[name]
            scale = default_scale if scale is None else scale
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f'Invalid scale for {name}')
            self.block_scales[name] = scale
            self.readings[name] = [
                self.target(name, value=value, weight=1./scale, tag=f'{name}@{i}')
                for i, value in enumerate(values)]
        elif scale is not None and self.block_scales[name] != scale:
            raise ValueError(f'Conflicting scales for {name}')
        return self.readings[name]

    def targets(self, name, *, value=None, scale=None):
        """Preserve the incoming value unless supplied. Weight is 1/scale."""
        rows = self.rows(name, scale=scale)
        if value is not None:
            for target, goal in zip(rows, np.broadcast_to(value, len(rows)), strict=True):
                target.value = goal
        return rows

    def declare_fit(self):
        ev = self.evaluation
        self.incoming = {k: (v, s) for k, v, s in ev.blocks(ev.base, ev.base_off)}
        self.objectives = []
        limits = []
        blocks = {}
        # Retain the per-momentum cache order. The optimizer puts objectives first.
        for delta in (0., *ev.base_off):
            targets = build_chromatic_optics_targets(self, delta)
            constraints = build_chromatic_optics_constraints(self, delta)
            self.objectives.extend(targets)
            limits.extend(constraints)
            blocks.update(dict.fromkeys(t.tar for t in response_targets(targets, constraints)))
        if not self.objectives or not ev.vary:
            raise ValueError('Chromatic optics needs objectives and varying knobs')
        ev.slices = {}
        rows = []
        for name in blocks:
            start = len(rows)
            rows.extend(self.readings[name])
            ev.slices[name] = (slice(start, len(rows)), self.block_scales[name])
        self.scales = np.empty(len(rows))
        for sl, scale in ev.slices.values():
            self.scales[sl] = scale
        ev.target = np.array([row.value for row in rows]) / self.scales
        # Match the physical goals to the normalized cache, including roundoff.
        for i, row in enumerate(rows):
            row.tar = i
            row.value = ev.target[i] * self.scales[i]
        self.tags = [t.tag for t in rows]
        ev.fit = np.zeros(len(rows), dtype=bool)
        ev.fit[[t.tar for t in self.objectives]] = True
        self.bind_limits(limits, rows)

    def bind_limits(self, limits, rows):
        """Keep normalized groups for array callers and physical limits for Xdeps."""
        ev = self.evaluation
        positions = {t: t.tar for t in rows}
        ev.groups = []
        self.constraints = []
        for limit in limits:
            for group in limit.bind(positions, rows).groups():
                indices = group['indices']
                scale = self.scales[indices[0]]
                normalized = dict(name=limit.tag, indices=indices, center=group['center']/scale,
                                  radius=group['radius']/scale)
                ev.groups.append(normalized)
                self.constraints.append(self.constraint(normalized, rows))

    def run(self, allow_failure=False):
        return self.evaluation.evaluate() * self.scales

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


def _array_fit(ev):
    """Keep the array interface for callers supplying a preassembled fit."""
    measurement = ChromaticOpticsMeasurement(ev)
    measurement.scales = np.empty(len(ev.target))
    for name, (sl, scale) in ev.slices.items():
        measurement.scales[sl] = scale
        measurement.tags.extend(f'{name}@{i}' for i in range(sl.stop-sl.start))
    rows = [measurement.target(i, value=v*s, weight=1./s, tag=tag)
            for i, (v, s, tag) in enumerate(zip(ev.target, measurement.scales, measurement.tags, strict=True))]
    measurement.objectives = [rows[i] for i in np.flatnonzero(ev.fit)]
    measurement.constraints = [measurement.constraint(group, rows) for group in ev.groups]
    vary = [xt.Vary(k, weight=s, step=.25*s) for k, s in zip(ev.knobs, ev.scales, strict=True)]
    return measurement, vary


def build_chromatic_optics_optimizer(evaluation, response, *, settings, vector):
    """Bind the nominal cache without reevaluating the machine or changing its layout."""
    if hasattr(evaluation, 'measurement'):
        measurement, vary = evaluation.measurement, evaluation.vary
    else:
        measurement, vary = _array_fit(evaluation)
    scales = measurement.scales
    optimizer = CorrectionOptimizer(
        line=evaluation.line, reference_twiss=evaluation.base, settings=settings,
        name='Chromatic optics', vary=vary, targets=measurement.objectives,
        constraints=measurement.constraints, action_results={measurement: vector * scales},
        compute_metrics=lambda opt, measured: evaluation.metrics(),
        goal=lambda opt, measured: not evaluation.failures())
    optimizer.measurement = measurement
    # Each target's key is its original cache row. Restore physical derivatives
    # in optimizer order before Xdeps applies Target and Vary weights.
    order = [target.tar for target in optimizer.targets]
    matrix = response['matrix'][order]
    matrix *= scales[order, None]
    matrix /= evaluation.scales
    optimizer.set_response(matrix)
    return optimizer


def fit_chromatic_optics(evaluation,response,settings,report):
    """Use the cached model for proposals, and actual optics for acceptance."""
    values=np.array(evaluation.line.get(evaluation.knobs),float);u=np.zeros(len(values))
    vector=evaluation.evaluate();residual=vector-evaluation.target
    optimizer = build_chromatic_optics_optimizer(evaluation, response, settings=settings, vector=vector)
    evaluation.optimizer = optimizer
    measurement = optimizer.measurement
    current=initial=objective(evaluation,residual,u)
    accepted_steps=0;stop='iteration_limit'
    for iteration in range(settings.max_iterations):
        dk, solver = optimizer.compute_constrained_lstsq_step(
            action_results={measurement: vector * measurement.scales},
            knob_regularization_weight=.03, knob_regularization_target=values,
            max_scaled_step=20., return_info=True)
        direction = dk / evaluation.scales
        accepted=False;trials=[]
        if solver['success']:
            for gain in (1.,.5,.25,.125,.0625):
                evaluation.set(values+(u+gain*direction)*evaluation.scales)
                try:
                    v=evaluation.evaluate();r=v-evaluation.target
                    failures=evaluation.failures();cost=objective(evaluation,r,u+gain*direction)
                    trials.append(dict(gain=gain,objective=cost,failures=failures))
                    if np.isfinite(cost) and not failures and cost<current:
                        u+=gain*direction;vector,residual,current=v,r,cost
                        accepted=True;accepted_steps+=1;break
                except (RuntimeError,ValueError) as error:
                    trials.append(dict(gain=gain,error=repr(error)))
        if not accepted:
            evaluation.set(values+u*evaluation.scales)
            vector=evaluation.evaluate();residual=vector-evaluation.target
        report(dict(iteration=iteration,accepted=accepted,accepted_steps=accepted_steps,
            objective=current,solver=solver,trials=trials,metrics=evaluation.metrics(),
            acceptance_failures=evaluation.failures()))
        if not accepted:
            stop='no_improving_trial' if solver['success'] else 'solver_failed'
            break
    return dict(initial_objective=initial,objective=current,accepted_steps=accepted_steps,
        stop_reason=stop,u=u,values=values)


def run_chromatic_optics(input_file,output_dir,reference_dir,*,settings=None,ip_settings=None,prepared=None,
                      joint_fit=None, waist_metrics=None, correction=None):
    """Return the accepted candidate or the unchanged input, never a failed trial.

    Joint correction keeps the incoming taper and checks the waist-relative
    limits throughout. Only the sequential path runs IP restoration.
    """
    settings=settings or ChromaticOpticsSettings();settings.validate()
    ip_settings=ip_settings or IPSettings(waist_alpha_tolerance=.03,c_minus_tolerance=5e-4)
    if joint_fit is not None:
        if waist_metrics is None or tuple(settings.momentum_offsets) != tuple(ip_settings.momentum_offsets):
            raise ValueError('Joint chromatic optics requires waist metrics and matching IP momentum offsets')
    source=Path(input_file).resolve();output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    report=dict(status='preparing',input=str(source),output=str(source),
        input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        settings=asdict(settings),ip_limits=asdict(ip_settings),iterations=[],accepted_steps=0,
        retained_input=True,response_source='nominal cache')
    def publish(status,message,**data):
        report.update(status=status,message=message,elapsed_s=time.perf_counter()-started,**data)
        save_json(output/'progress.json',report_json(report))
        event(status,message,limits=report['settings'],**{k:v for k,v in report.items()
            if k not in ('status','message','iterations','settings') and (k!='iteration' or 'iteration' in data)})
    publish('preparing','Preparing optional chromatic optics')
    try:
        clean,spec,response,path=prepared or prepare_chromatic_optics_responses(reference_dir,settings=settings,ip_settings=ip_settings,allow_build=False)
        report['cache']=str(path)
        if joint_fit is not None:
            model = correction.model if correction is not None else load_radiating_checkpoint(source, clean)
            line = model.line
            feedback = JointOrbitTuneFeedback(model, model.twiss(), orbit_response_data(reference_dir))
            evaluation = ChromaticOpticsEvaluation(model, clean, feedback, settings, ip_settings, spec,
                                               waist=waist_metrics, joint_fit=joint_fit)
            report.update(joint_fit=asdict(joint_fit), taper_preserved=True)
        else:
            line=load_correction_line(source,reference_dir,start=ip_settings.start)
            model=Model(line,clean.ref,clean.kw,reference_dir)
            evaluation=NormalEvaluation(model,clean,Feedback(model,model.twiss(),orbit_response_data(reference_dir)),settings,ip_settings,spec)
        if correction is not None:
            correction.chromatic_optics_correction = evaluation
        baseline=evaluation.metrics();report['before']=baseline
        if joint_fit is not None:
            # This input may become the final machine if the optional fit stalls.
            require_finite(baseline)
            report['input_validation'] = validation(evaluation)
            for offset, row in report['input_validation'].items():
                if 'error' in row:
                    raise ValueError(f"Invalid input optics at {offset}: {row['error']}")
            report['issues'] = evaluation.incoming_issues
            report['warnings'] = warning_issues(report['issues'])
            report['targets_met'] = not report['issues']
        failures=evaluation.failures() if joint_fit is not None else ip_settings.acceptance_failures(baseline)
        if failures and joint_fit is not None:
            raise ValueError(f'Invalid joint input: {failures}')
        if failures:
            publish('retained','Incoming optics outside limits',stop_reason='input_limits_unmet',acceptance_failures=failures,after=baseline)
            return source,report
        initial_vector = (evaluation.vector(evaluation.last, evaluation.last_off)
                          if joint_fit is not None else evaluation.evaluate())
        report['initial_objective']=objective(evaluation,initial_vector-evaluation.target,np.zeros(len(evaluation.knobs)))
        if not np.isfinite(report['initial_objective']):
            raise ValueError('Nonfinite input objective')
        publish('correcting','Fitting BPM phases, Dx and tunes using the nominal cache',metrics=evaluation.metrics())
        def iteration(row):
            report['iterations'].append(row)
            publish('correcting','Chromatic optics trial evaluated',**row)
        fit=fit_chromatic_optics(evaluation,response,settings,iteration)
        u=fit.pop('u');values=fit.pop('values');report.update(fit)
        if joint_fit is not None:
            require_finite(fit['objective'], 'chromatic optics objective')
        if not fit['accepted_steps']:
            publish('retained','Input retained — no admissible improvement',after=baseline)
            return source,report
        candidate = output/('normal_candidate.json.gz' if joint_fit is not None else 'before_ip_restore.json.gz')
        line.to_json(candidate)
        save_json(output/'normal_trims.json',{k:dict(before=float(a),after=float(b))
            for k,a,b in zip(evaluation.knobs,values,values+u*evaluation.scales)})
        if joint_fit is not None:
            # A second taper or IP pass would invalidate the fitted skew constraints.
            restored = candidate
            publish('validating','Reloading the chromatic optics candidate with its saved taper')
        else:
            def restore_progress(stage,status,message,**data):
                publish('restoring','IP restoration: '+message,restoration_stage=stage,
                    restoration_status=status,restoration_metrics=data.get('metrics'))
            restored,ip_report=run_ip_correction(candidate,output/'ip_restore',reference_dir,
                settings=replace(ip_settings,momentum_offsets=(),allow_measured_fallback=False,check_directions=0),
                progress_callback=restore_progress,
                prepared=correction.prepared if correction is not None else None)
            if ip_report['status']!='completed':
                publish('retained','Input retained: IP restoration did not meet limits',
                    stop_reason='restoration_failed',candidate=str(restored),after=baseline,
                    acceptance_failures=ip_report.get('acceptance_failures',[]))
                return source,report
            publish('validating','Reloading and checking the restored candidate')
        check=xt.load(restored,with_progress=False);check.build_tracker()
        check.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK=False;check.configure_radiation(model='mean')
        # Isolate reload checks from the in-memory model and the retained optimizer.
        model = copy(model)
        evaluation = copy(evaluation)
        evaluation.model = model
        model.line=check;evaluation.line=check
        evaluation.last=model.twiss();evaluation.last_off=evaluation.off(evaluation.last)
        failures=evaluation.failures()
        final=objective(evaluation,evaluation.vector(evaluation.last,evaluation.last_off)-evaluation.target,u)
        if not np.isfinite(final) or final>=fit['initial_objective']:
            failures.append('No objective improvement after reload')
        actual = evaluation.metrics()
        if joint_fit is not None:
            stages = {name: ip_settings.targets_met(name, actual)
                      for name in ('waist','coupling_dispersion')}
            grid = [dict(offset=float(key), status='failed' if 'error' in row else 'ok', **row)
                    for key, row in validation(evaluation).items()]
            failures.extend(f"Invalid optics at {row['offset']:+.4f}" for row in grid if 'error' in row)
            publish('validating','Checked joint constraints and validation offsets',
                    validation=grid, ip_targets_met=stages)
        else:
            grid=[]
            for d in settings.validation_offsets:
                try:
                    tw=evaluation.last if d==0 else evaluation.off(evaluation.last,offsets=(d,))[d]
                    if not np.all(np.isfinite([tw.qx,tw.qy,tw.c_minus])):raise ValueError('Nonfinite optics')
                    grid.append(dict(offset=d,status='ok',qx=float(tw.qx),qy=float(tw.qy),c_minus=float(tw.c_minus)))
                except (ValueError,RuntimeError) as error:
                    grid.append(dict(offset=d,status='failed',error=repr(error)))
                    failures.append(f'Validation optics unavailable at {d}')
                publish('validating',f'Validation optics: Δδ={100*d:+.2f}%',validation=grid)
        report['candidate_metrics']=actual
        if failures:
            publish('retained','Input retained: final validation failed',stop_reason='validation_failed',
                candidate=str(restored),acceptance_failures=failures,after=baseline)
            return source,report
        result=output/'corrected_machine.json.gz'
        if joint_fit is not None:
            report['issues'] = evaluation.issues(actual)
            report['warnings'] = warning_issues(report['issues'])
            report['targets_met'] = not report['issues']
            shutil.copy2(candidate, result)
        else:
            check.to_json(result)
        publish('completed','Chromatic optics improvement accepted',output=str(result.resolve()),
            retained_input=False,after=actual,objective=final,acceptance_failures=[])
        return result,report
    except FileNotFoundError:
        # A configuration/preparation error must not silently disable a requested stage.
        publish('failed','Required input or cache missing; run preparation first')
        raise
    except Exception as error:
        if joint_fit is not None:
            publish('failed','Chromatic optics evaluation failed',error=repr(error))
            raise
        logger.exception('Optional chromatic optics failed; accepted input retained')
        publish('retained','Accepted input retained after optional-stage error',stop_reason='evaluation_error',
                error=repr(error),after=report.get('before'))
        return source,report
    finally:
        logger.info(report['message'],extra={'event':'chromatic_optics_finished','progress':{
            k:v for k,v in report.items() if k!='iterations'}})
