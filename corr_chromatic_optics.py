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
from constraints import Constraint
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


# This base class is part of the prepared response fingerprint.
class NormalEvaluation:
    def __init__(self,model,clean,feedback,settings,ip_settings,spec=None):
        self.settings,self.ip_settings=settings,ip_settings
        reference_dir=model.reference_dir
        self.model,self.clean,self.feedback=model,clean,feedback
        self.line=model.line
        self.base=feedback.base
        self.base_off=self.off(self.base)
        # Only offline preparation needs to track a clean line. Commissioning
        # receives the reference tables for the same local momentum offsets.
        self.clean_off = getattr(clean, 'off_momentum', None)
        if self.clean_off is None:
            self.clean_off = self.off(clean.ref, line=clean.line)
        if tuple(self.clean_off) != tuple(settings.momentum_offsets):
            raise ValueError('Nominal off-momentum reference offsets differ')
        layout=self.blocks(self.base,self.base_off)
        self.slices={};cursor=0
        for name,values,scale in layout:
            self.slices[name]=(slice(cursor,cursor+len(values)),scale)
            cursor+=len(values)
        meta=self.line.metadata['correction_knobs']['optics']
        pairs=[(k,n) for k,n in zip(meta['knobs'],meta['quadrupoles'])
            if re.fullmatch(r'q[fd](?:0[ab]|1[abcd]|[2-9]|1\d|20)[lr]\.\d+\.p',n)]
        if spec is None:
            self.knobs=[k for k,n in pairs]
            self.scales=np.array([1e-3/(float(self.line[n].length)*max(clean.ref['betx',n],clean.ref['bety',n])) for k,n in pairs])
            self.spec=dict(version=1,knobs=self.knobs,magnets=[n for k,n in pairs],scales=self.scales.tolist(),
                reference_sha256=json.loads((reference_dir/'reference.json').read_text())['reference_sha256'],
                implementation_sha256=hashlib.sha256((inspect.getsource(NormalEvaluation)+inspect.getsource(phase)+inspect.getsource(Feedback)+inspect.getsource(Model)).encode()).hexdigest(),
                xtrack_version=xt.__version__,offsets=list(settings.momentum_offsets),start=ip_settings.start,
                method='6d reference, 5d correction at nominal local delta plus offset',
                radiation_method=model.kw['radiation_method'], delta0=model.kw['delta0'],
                taper=self.line.metadata['commissioning']['fixed_taper_sha256'],
                inner_feedback='restore baseline BPM orbit and tunes',finite_difference_step=.25,
                bpm_names=[model.names[i] for i in model.obs],
                blocks=[dict(name=n,length=len(v),scale=float(s)) for n,v,s in layout])
        else:
            if [k for k,n in pairs]!=spec['knobs']:
                raise ValueError('Normal response knob ordering differs')
            if [dict(name=n,length=len(v),scale=float(s)) for n,v,s in layout]!=spec['blocks']:
                raise ValueError('Normal response observable layout differs')
            self.spec=spec;self.knobs=spec['knobs'];self.scales=np.array(spec['scales'])
        self.target=self.vector(self.base,self.base_off)
        self.fit=np.ones(len(self.target),dtype=bool)
        for d in settings.momentum_offsets:
            prefix=f'off_{d:+.4f}'
            ref=self.clean_off[d]
            for p in ('x','y'):
                sl,scale=self.slices[prefix+'_phase_'+p]
                self.target[sl]=phase(ref,model.obs,p)/scale
            sl,scale=self.slices[prefix+'_dx'];self.target[sl]=ref.dx[model.obs]/scale
            sl,scale=self.slices[prefix+'_tunes'];self.target[sl]=np.array([ref.qx,ref.qy])/scale
            for key in ('cminus','log_betx','log_bety','dy'):
                self.fit[self.slices[prefix+'_'+key][0]]=False
        self.groups=self.constraints()
        self.last=self.base;self.last_off=self.base_off

    def off(self,sync,line=None,offsets=None):
        offsets=self.settings.momentum_offsets if offsets is None else offsets
        line=self.line if line is None else line
        result={}
        for d in offsets:
            result[d]=line.twiss(method='5d',delta0=self.model.kw['delta0']+d,
                co_guess=sync.particle_on_co,radiation_method=self.model.kw['radiation_method'],chrom=False,
                coupling_edw_teng=True,steps_R_matrix=self.model.kw['steps_R_matrix'])
        return result

    def blocks(self,sync,off):
        m=self.model
        blocks=m.blocks(sync,'coupling_dispersion')
        blocks += [('on_dx',sync.dx[m.obs],.0002*m.norm)]
        for d,t in off.items():
            p=f'off_{d:+.4f}'
            blocks += [(p+'_phase_'+q,phase(t,m.obs,q),1e-3*m.norm) for q in ('x','y')]
            blocks += [(p+'_dx',t.dx[m.obs],.01*m.norm),
                (p+'_tunes',np.array([t.qx,t.qy]),.003),
                (p+'_cminus',np.array([t.c_minus_re_0,t.c_minus_im_0]),.001),
                (p+'_dy',t.dy[m.obs],.003*m.norm)]
            blocks += [(p+'_log_'+k,np.log(t[k][m.obs]),.01*m.norm) for k in ('betx','bety')]
        return blocks

    def vector(self,sync,off):
        return np.concatenate([v/s for _,v,s in self.blocks(sync,off)])

    def set(self,values):
        self.feedback.reset();self.line.set(self.knobs,values)

    def evaluate(self):
        self.last,_=self.feedback.both()
        self.last_off=self.off(self.last)
        return self.vector(self.last,self.last_off)

    def constraints(self):
        groups=[]
        ip=self.ip_settings; cfg=self.settings
        def norm(name,radius,center=None):
            sl,scale=self.slices[name]
            groups.append(dict(name=name,indices=np.arange(sl.start,sl.stop),radius=radius/scale,
                center=np.zeros(sl.stop-sl.start) if center is None else np.array(center)/scale))
        def bound(name,limits):
            sl,scale=self.slices[name]
            for j,(lo,hi) in zip(range(sl.start,sl.stop),limits):
                groups.append(dict(name=name,indices=np.array([j]),radius=(hi-lo)/2/scale,
                    center=np.array([(hi+lo)/2/scale])))
        for k in ('alfx','alfy'):bound('ip_'+k,[(-ip.waist_alpha_tolerance,ip.waist_alpha_tolerance)]*len(self.model.ii))
        for k in ('betx','bety'):
            b=self.clean.ref[k][self.model.ii]
            bound('ip_log_'+k,list(zip(np.log(b*(1-ip.waist_beta_relative_tolerance)),np.log(b*(1+ip.waist_beta_relative_tolerance)))))
            norm('bpm_log_'+k,cfg.on_beta_change_rms*self.model.norm,np.log(self.base[k][self.model.obs]))
        bound('ip_dy',[(-ip.ip_dy_tolerance,ip.ip_dy_tolerance)]*len(self.model.ii))
        norm('global_cminus',ip.c_minus_tolerance)
        for key in ('f1001','f1010'):
            r,scale=self.slices['ip_'+key+'_real'];i,_=self.slices['ip_'+key+'_imag']
            for a,b in zip(range(r.start,r.stop),range(i.start,i.stop)):
                groups.append(dict(name=key,indices=np.array([a,b]),center=np.zeros(2),radius=ip.ip_rdt_tolerance/scale))
        norm('on_dx',cfg.on_dx_change_rms_m*self.model.norm,self.base.dx[self.model.obs])
        for key in ('mux','muy'):
            norm('bpm_'+key,cfg.on_phase_change_rms*self.model.norm,self.base[key][self.model.obs])
        for d,t in self.base_off.items():
            p=f'off_{d:+.4f}';ref=self.clean_off[d]
            norm(p+'_cminus',max(self.ip_settings.c_minus_tolerance,self.settings.off_coupling_growth*float(t.c_minus)))
            norm(p+'_dy',max(self.settings.off_dy_floor_m,self.settings.off_dy_growth*np.sqrt(np.mean(t.dy[self.model.obs]**2)))*self.model.norm)
            for k in ('betx','bety'):
                error=np.log(t[k][self.model.obs]/ref[k][self.model.obs])
                norm(p+'_log_'+k,max(cfg.off_beta_error_floor*self.model.norm,cfg.off_beta_error_growth*np.linalg.norm(error)),np.log(ref[k][self.model.obs]))
        return groups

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


def prepare_chromatic_optics_responses(reference_dir, *, settings=None, ip_settings=None, allow_build=True):
    """Prepare once, or strictly load the compatible nominal response."""
    settings=settings or ChromaticOpticsSettings();settings.validate()
    ip_settings=ip_settings or IPSettings(waist_alpha_tolerance=.03,c_minus_tolerance=5e-4)
    reference_dir=Path(reference_dir)
    clean=nominal_model(reference_dir,ip_settings)
    evaluation=NormalEvaluation(clean,clean,Feedback(clean,clean.twiss(),orbit_response_data(reference_dir)),settings,ip_settings)
    spec=evaluation.spec
    directory=reference_dir/'normal_off_momentum_responses'/cache.fingerprint(spec)
    path=directory/'response.npz'
    if path.exists():
        response=cache.load(path,spec)
        event('cached','Loaded nominal normal-quadrupole response',cache=str(path),columns=len(evaluation.knobs))
        return clean,spec,response,path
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
    """Expose the cached chromatic optics layout in unweighted observable units."""

    def __init__(self, evaluation):
        self.evaluation = evaluation
        self.scales = np.empty(len(evaluation.target))
        self.tags = []
        for name, (rows, scale) in evaluation.slices.items():
            self.scales[rows] = scale
            self.tags.extend(f'{name}@{i}' for i in range(rows.stop - rows.start))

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


def build_chromatic_optics_optimizer(evaluation, response, *, settings, vector):
    """Bind the nominal cache without reevaluating the machine or changing its layout."""
    measurement = ChromaticOpticsMeasurement(evaluation)
    scales = measurement.scales
    targets = [measurement.target(i, value=value*scale, weight=1./scale, tag=tag)
               for i, (value, scale, tag) in enumerate(
                   zip(evaluation.target, scales, measurement.tags, strict=True))]
    constraints = [measurement.constraint(group, targets) for group in evaluation.groups]
    vary = [xt.Vary(k, weight=s, step=.25*s)
            for k, s in zip(evaluation.knobs, evaluation.scales, strict=True)]
    optimizer = CorrectionOptimizer(
        line=evaluation.line, reference_twiss=evaluation.base, settings=settings,
        name='Chromatic optics', vary=vary,
        targets=[targets[i] for i in np.flatnonzero(evaluation.fit)],
        constraints=constraints, action_results={measurement: vector * scales},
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
