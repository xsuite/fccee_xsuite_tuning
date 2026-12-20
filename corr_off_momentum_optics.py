"""Cached normal-quadrupole off-momentum optics, followed by IP restoration.

Responses are prepared on the clean reference only. Actual trials restore the
BPM orbit and tunes and must pass independently evaluated optics guards.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import hashlib
import inspect
import json
import logging
import re
import time

import numpy as np
import xtrack as xt
from corr_ip import (IPSettings, Model, Feedback, nominal_model, orbit_response_data,
                     prepare_radiating_line, run_ip_correction)
from radiation_tools import save_json
from ip_joint_correction import constrained_step
import ip_response_cache as cache

logger=logging.getLogger(__name__)

@dataclass(frozen=True)
class NormalOpticsSettings:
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
    logger.info(message,extra={'event':'normal_optics_progress',
        'progress':dict(status=status,message=message,**data)})


def plan_normal_optics():
    logger.info('Optional normal off-momentum optics planned',extra={
        'event':'normal_optics_planned','progress':{}})


def phase(tw, indices, plane):
    mu=tw['mu'+plane][indices]
    return np.diff(np.r_[mu,mu[0]+tw['q'+plane]])


class NormalEvaluation:
    def __init__(self,model,clean,feedback,settings,ip_settings,spec=None):
        self.settings,self.ip_settings=settings,ip_settings
        reference_dir=model.reference_dir
        self.model,self.clean,self.feedback=model,clean,feedback
        self.line=model.line
        self.base=feedback.base
        self.base_off=self.off(self.base)
        self.clean_off=self.off(clean.ref,line=clean.line)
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
                method='6d synchronous, 5d off energy; mean radiation; local sawtooth',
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
            result[d]=line.twiss(method='5d',delta0=float(sync.delta[0])+d,
                co_guess=sync.particle_on_co,radiation_method='full',chrom=False,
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


def prepare_normal_responses(reference_dir, *, settings=None, ip_settings=None, allow_build=True):
    """Prepare once, or strictly load the compatible nominal response."""
    settings=settings or NormalOpticsSettings();settings.validate()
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
        raise FileNotFoundError(f'Missing compatible normal optics cache: {path}. Run 100d_prepare_off_momentum_responses.py first; correction never builds responses.')
    from normal_optics_workers import measure_parallel
    matrix=measure_parallel(evaluation,directory,settings,ip_settings,
        report=lambda done,total:event('preparing_response',f'Normal optics response: {done}/{total}',completed=done,total=total))
    response=cache.save(path,spec,matrix)
    event('cached','Normal-quadrupole response ready',cache=str(path),columns=len(evaluation.knobs))
    return clean,spec,response,path


def report_json(value):
    """Preserve diagnostic structure while making nonfinite failures writable."""
    if isinstance(value,dict):return {k:report_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [report_json(v) for v in value]
    if hasattr(value,'tolist'):return report_json(value.tolist())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def objective(evaluation,residual,total):
    return float(residual[evaluation.fit]@residual[evaluation.fit]+.03**2*(total@total))


def fit_normal_optics(evaluation,response,settings,report):
    """Use the cached model for proposals, and actual optics for acceptance."""
    values=np.array(evaluation.line.get(evaluation.knobs),float);u=np.zeros(len(values))
    vector=evaluation.evaluate();residual=vector-evaluation.target
    current=initial=objective(evaluation,residual,u)
    accepted_steps=0;stop='iteration_limit'
    for iteration in range(settings.max_iterations):
        direction,solver=constrained_step(response['matrix'],residual,u,vector,evaluation.groups,fit=evaluation.fit)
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


def run_normal_optics(input_file,output_dir,reference_dir,*,settings=None,ip_settings=None,prepared=None):
    """Return the accepted candidate or the unchanged input, never a failed trial.

    The optional improvement is transactional across normal fitting, IP
    restoration and independent reload validation. No beam-beam is installed.
    """
    settings=settings or NormalOpticsSettings();settings.validate()
    ip_settings=ip_settings or IPSettings(waist_alpha_tolerance=.03,c_minus_tolerance=5e-4)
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
    publish('preparing','Preparing optional normal off-momentum optics')
    try:
        clean,spec,response,path=prepared or prepare_normal_responses(reference_dir,settings=settings,ip_settings=ip_settings,allow_build=False)
        report['cache']=str(path)
        line,_=prepare_radiating_line(source,'Accepted IP-corrected input',start=ip_settings.start)
        model=Model(line,clean.ref,clean.kw,reference_dir)
        evaluation=NormalEvaluation(model,clean,Feedback(model,model.twiss(),orbit_response_data(reference_dir)),settings,ip_settings,spec)
        baseline=evaluation.metrics();report['before']=baseline
        failures=ip_settings.acceptance_failures(baseline)
        if failures:
            publish('retained','Skipped: on-momentum limits unmet',stop_reason='on_momentum_targets_unmet',acceptance_failures=failures)
            return source,report
        initial_vector=evaluation.evaluate()
        report['initial_objective']=objective(evaluation,initial_vector-evaluation.target,np.zeros(len(evaluation.knobs)))
        publish('correcting','Fitting BPM phases, Dx and tunes using the nominal cache',metrics=evaluation.metrics())
        def iteration(row):
            report['iterations'].append(row)
            publish('correcting','Normal optics trial evaluated',**row)
        fit=fit_normal_optics(evaluation,response,settings,iteration)
        u=fit.pop('u');values=fit.pop('values');report.update(fit)
        if not fit['accepted_steps']:
            publish('retained','Accepted input retained — no further improvement',after=baseline)
            return source,report
        candidate=output/'before_ip_restore.json.gz';line.to_json(candidate)
        save_json(output/'normal_trims.json',{k:dict(before=float(a),after=float(b))
            for k,a,b in zip(evaluation.knobs,values,values+u*evaluation.scales)})
        def restore_progress(stage,status,message,**data):
            publish('restoring','IP restoration: '+message,restoration_stage=stage,
                restoration_status=status,restoration_metrics=data.get('metrics'))
        restored,ip_report=run_ip_correction(candidate,output/'ip_restore',reference_dir,
            settings=replace(ip_settings,momentum_offsets=(),allow_measured_fallback=False,check_directions=0),
            progress_callback=restore_progress)
        if ip_report['status']!='completed':
            publish('retained','Input retained: IP restoration did not meet limits',
                stop_reason='restoration_failed',candidate=str(restored),after=baseline,
                acceptance_failures=ip_report.get('acceptance_failures',[]))
            return source,report
        publish('validating','Reloading and checking the restored candidate')
        check=xt.load(restored,with_progress=False);check.build_tracker()
        check.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK=False;check.configure_radiation(model='mean')
        model.line=check;evaluation.line=check
        evaluation.last=model.twiss();evaluation.last_off=evaluation.off(evaluation.last)
        failures=evaluation.failures()
        final=objective(evaluation,evaluation.vector(evaluation.last,evaluation.last_off)-evaluation.target,u)
        if not np.isfinite(final) or final>=fit['initial_objective']:
            failures.append('No objective improvement after IP restoration')
        validation=[]
        for d in settings.validation_offsets:
            try:
                tw=evaluation.last if d==0 else evaluation.off(evaluation.last,offsets=(d,))[d]
                if not np.all(np.isfinite([tw.qx,tw.qy,tw.c_minus])):raise ValueError('Nonfinite optics')
                validation.append(dict(offset=d,status='ok',qx=float(tw.qx),qy=float(tw.qy),c_minus=float(tw.c_minus)))
            except (ValueError,RuntimeError) as error:
                validation.append(dict(offset=d,status='failed',error=repr(error)))
                failures.append(f'Validation optics unavailable at {d}')
            publish('validating',f'Validation optics: Δδ={100*d:+.2f}%',validation=validation)
        report['candidate_metrics']=evaluation.metrics()
        if failures:
            publish('retained','Input retained: final validation failed',stop_reason='validation_failed',
                candidate=str(restored),acceptance_failures=failures,after=baseline)
            return source,report
        result=output/'corrected_machine.json.gz';check.to_json(result)
        publish('completed','Off-momentum optics improvement accepted',output=str(result.resolve()),
            retained_input=False,after=evaluation.metrics(),objective=final,acceptance_failures=[])
        return result,report
    except FileNotFoundError:
        # A configuration/preparation error must not silently disable a requested stage.
        publish('failed','Required input or cache missing; run preparation first')
        raise
    except Exception as error:
        logger.exception('Optional normal optics failed; accepted input retained')
        publish('retained','Accepted input retained after optional-stage error',stop_reason='evaluation_error',error=repr(error))
        return source,report
    finally:
        logger.info(report['message'],extra={'event':'normal_optics_finished','progress':{
            k:v for k,v in report.items() if k!='iterations'}})
