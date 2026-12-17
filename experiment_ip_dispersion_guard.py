"""Isolated IP-correction tests; original machines and campaign stay unchanged."""
from pathlib import Path
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import numpy as np

from corr_ip import (IPSettings, Model, Feedback, Evaluation, nominal_model,
                     orbit_response_data)
from ip_correction_steps import correct_stage
import ip_response_cache as response_tools
from radiation_tools import prepare_radiating_line, save_json

ROOT=Path(__file__).resolve().parent
REFERENCE=ROOT/'experiments/minimal_reference'
OUT=ROOT/'experiments/ip_dispersion_guard_20261217'
GUARD_OFFSETS=(-.003,.003,-.006,.006)
GUARD_WORKERS=3


def prepare(seed):
    logging.getLogger('xdeps').setLevel(logging.WARNING)
    nominal=nominal_model(REFERENCE,IPSettings())
    path=ROOT/f'experiments/commissioning_{seed}/final_machine.json.gz'
    line,_=prepare_radiating_line(path,start=IPSettings().start)
    model=Model(line,nominal.ref,nominal.kw,REFERENCE)
    initial=model.twiss()
    feedback=Feedback(model,initial,orbit_response_data(REFERENCE))
    return model,initial,feedback,path


def finish_waist():
    output=OUT/'132602_waist'
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    model,initial,feedback,path=prepare(132602)
    stage='waist'
    evaluation=Evaluation(model,stage,feedback)
    spec=evaluation.spec
    values=np.asarray(model.line.get(spec['knobs']),float)
    scales=np.asarray(spec['scales'])
    saved=ROOT/'experiments/commissioning_132602/ip_correction/waist_measured_response.npz'
    with np.load(saved) as data: metadata=json.loads(str(data['metadata']))
    assert metadata['knobs']==spec['knobs']
    np.testing.assert_allclose(metadata['scales'],scales,rtol=1e-12,atol=0)
    response=response_tools.load(saved,metadata)
    check=response_tools.check(response['matrix'],evaluation.set,evaluation.evaluate,values,scales)
    report=dict(status='correcting',seed=132602,scope='Additional on-momentum waist steps only',
        input=str(path),input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        before=model.metrics(initial),response_check=check,history=[])
    save_json(output/'progress.json',report)
    print('WAIST RESPONSE CHECK',check,flush=True)
    if not check['passed']:
        raise RuntimeError('Existing measured waist response no longer validates')
    def record(item):
        report['history'].append(item)
        save_json(output/'progress.json',report)
        print('WAIST STEP',item['iteration'],item['accepted'],item['metrics'],flush=True)
    result=correct_stage(evaluation,response,values,scales,model.target(initial,stage),
        settings=IPSettings(max_iterations=6),measured=True,
        fallback=lambda *args: (_ for _ in ()).throw(RuntimeError('Unexpected response fallback')),
        target_met=lambda metrics:IPSettings().targets_met(stage,metrics),report=record)
    result.pop('u')
    metrics=result['metrics']
    preserved=(metrics['max_ip_f1001']<3e-4 and metrics['max_ip_f1010']<3e-4
        and metrics['max_ip_dy_m']<1e-6 and metrics['c_minus']<3.5e-4)
    report.update(status='completed',after=metrics,result=result,
                  waist_targets_met=result['target_met'],ip_coupling_dispersion_preserved=bool(preserved))
    model.line.to_json(output/'candidate_machine.json.gz')
    save_json(output/'progress.json',report)
    print('WAIST RESULT',json.dumps(report),flush=True)
    return output


class DispersionEvaluation(Evaluation):
    """Existing on-energy objective plus off-energy vertical orbit/dispersion."""
    def __init__(self,model,initial,feedback):
        super().__init__(model,'coupling_dispersion',feedback)
        self.guesses={}
        self.off_baseline={}
        self.last_off={}
        self.y_scale=.5*np.sqrt(model.ref.bety[model.ii]*2.842828e-12)
        self.py_scale=.5*np.sqrt(2.842828e-12/model.ref.bety[model.ii])
        for offset in GUARD_OFFSETS:
            tw=model.line.twiss(method='5d',delta0=float(initial.delta[0])+offset,
                co_guess=initial.particle_on_co,radiation_method='full',chrom=False,
                coupling_edw_teng=True,steps_R_matrix=model.kw['steps_R_matrix'])
            self.guesses[offset]=tw.particle_on_co
            self.off_baseline[offset]=tw
        on_target=model.target(initial,self.stage)
        extra_size=len(GUARD_OFFSETS)*(len(model.obs)+2*len(model.ii))
        self.target=np.r_[on_target,np.zeros(extra_size)]

    def evaluate(self):
        on=super().evaluate()
        sync=self.last_twiss
        pieces=[on]
        for offset in GUARD_OFFSETS:
            tw=self.model.line.twiss(method='5d',delta0=float(sync.delta[0])+offset,
                co_guess=self.guesses[offset],radiation_method='full',chrom=False,
                coupling_edw_teng=True,steps_R_matrix=self.model.kw['steps_R_matrix'])
            self.last_off[offset]=tw
            pieces.extend([tw.dy[self.model.obs]/(.003*self.model.norm),
                (tw.y[self.model.ii]-sync.y[self.model.ii])/self.y_scale,
                (tw.py[self.model.ii]-sync.py[self.model.ii])/self.py_scale])
        return np.concatenate(pieces)

    def metrics(self):
        result=self.model.metrics(self.last_twiss)
        result['off_momentum']={f'{d:+.4f}':dict(c_minus=float(tw.c_minus),
            dy_rms_m=float(np.sqrt(np.mean(tw.dy[self.model.obs]**2))),
            max_ip_y_shift_m=float(max(abs(tw.y[self.model.ii]-self.last_twiss.y[self.model.ii]))),
            max_ip_f1001=float(max(abs(tw.f1001[self.model.ii]))),
            beta_change_rms={k:float(np.sqrt(np.mean((tw[k][self.model.obs]/self.off_baseline[d][k][self.model.obs]-1)**2))) for k in ('betx','bety')})
            for d,tw in self.last_off.items()}
        return result

    def acceptable(self,metrics):
        reasons=[]
        limits=dict(max_ip_alpha=.01,max_ip_beta_relative_error=.005,
                    max_ip_f1001=3e-4,max_ip_f1010=3e-4,max_ip_dy_m=1e-6,c_minus=3.5e-4)
        for key,limit in limits.items():
            if metrics[key]>limit:reasons.append(f'{key}={metrics[key]:.5g}>{limit}')
        for offset,base in self.off_baseline.items():
            item=metrics['off_momentum'][f'{offset:+.4f}']
            if item['c_minus']>1.2*float(base.c_minus):reasons.append(f'Coupling grew >20% at {offset}')
            if max(item['beta_change_rms'].values())>.01:reasons.append(f'Beta changed >1% RMS at {offset}')
        return reasons


def guard_model():
    model,initial,feedback,path=prepare(132601)
    evaluation=DispersionEvaluation(model,initial,feedback)
    values=np.asarray(model.line.get(evaluation.knobs),float)
    scales=np.asarray(evaluation.spec['scales'])
    return model,evaluation,values,scales,path


def measure_guard_columns(worker):
    output=OUT/'132601_guard'
    model,evaluation,values,scales,path=guard_model()
    columns=[];indices=[]
    for j in range(worker,len(values),GUARD_WORKERS):
        shift=np.zeros(len(values));shift[j]=.25*scales[j]
        evaluation.set(values+shift);plus=evaluation.evaluate()
        evaluation.set(values-shift);minus=evaluation.evaluate()
        columns.append((plus-minus)/.5);indices.append(j)
        np.savez_compressed(output/f'worker_{worker}_columns.npz',indices=indices,matrix=np.array(columns).T)
        save_json(output/f'worker_{worker}_progress.json',dict(status='measuring',completed=len(indices),column=j))
        print('RESPONSE COLUMN',j,flush=True)
    save_json(output/f'worker_{worker}_progress.json',dict(status='completed',completed=len(indices)))


def fit_dispersion_guard():
    output=OUT/'132601_guard'
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    model,evaluation,values,scales,path=guard_model()
    evaluation.set(values);residual=evaluation.evaluate()-evaluation.target
    before=evaluation.metrics()
    report=dict(status='measuring',seed=132601,input=str(path),
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),before=before,
        offsets=list(GUARD_OFFSETS),on_momentum=evaluation.spec,
        extra_scales=dict(bpm_dy_rms_m=.003,ip_y_strong_sigmas=.5,ip_py_strong_sigmas=.5),
        history=[])
    save_json(output/'progress.json',report)
    children=[]
    for worker in range(GUARD_WORKERS):
        with (output/f'worker_{worker}.log').open('w') as stream:
            child=subprocess.Popen([sys.executable,'-u','-c',
                f'from experiment_ip_dispersion_guard import measure_guard_columns; measure_guard_columns({worker})'],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        children.append(child)
    while any(child.poll() is None for child in children):
        if any(child.poll() not in (None,0) for child in children):
            for child in children:
                if child.poll() is None:child.terminate()
            raise RuntimeError('Response worker failed; inspect worker logs')
        time.sleep(3)
    if any(child.returncode for child in children):raise RuntimeError('Response worker failed')
    matrix=np.empty((len(residual),len(values)))
    filled=[]
    for worker in range(GUARD_WORKERS):
        with np.load(output/f'worker_{worker}_columns.npz') as data:
            matrix[:,data['indices']]=data['matrix'];filled.extend(data['indices'].tolist())
    assert sorted(filled)==list(range(len(values)))
    response=response_tools.save(output/'response.npz',dict(input_sha256=report['input_sha256'],
        spec=evaluation.spec,offsets=list(GUARD_OFFSETS),extra_scales=report['extra_scales']),matrix)
    # Regularize absolute IP skew changes relative to the saved after-waist machine.
    original=json.loads((ROOT/'experiments/commissioning_132601/ip_correction/coupling_dispersion_trims.json').read_text())
    total0=np.array([(values[i]-original[k]['before'])/scales[i] for i,k in enumerate(evaluation.knobs)])
    u=np.zeros(len(values));ridge=.03
    report['status']='correcting'
    for iteration in range(12):
        evaluation.set(values+u*scales);residual=evaluation.evaluate()-evaluation.target
        current=float(residual@residual+ridge**2*np.sum((total0+u)**2))
        step=response_tools.solve(response,residual,total0+u,ridge=ridge)
        step*=min(1.,20/max(1e-20,max(abs(step))))
        accepted=False; trials=[]
        for gain in (1.,.5,.25,.125,.0625):
            evaluation.set(values+(u+gain*step)*scales)
            try:
                trial=evaluation.evaluate()-evaluation.target;metrics=evaluation.metrics()
                reasons=evaluation.acceptable(metrics)
                cost=float(trial@trial+ridge**2*np.sum((total0+u+gain*step)**2))
                trials.append(dict(gain=gain,cost=cost,rejected_by=reasons))
                if not reasons and cost<current:
                    u+=gain*step;accepted=True;break
            except (ValueError,RuntimeError) as error:
                trials.append(dict(gain=gain,error=str(error)))
        evaluation.set(values+u*scales);residual=evaluation.evaluate()-evaluation.target
        metrics=evaluation.metrics()
        item=dict(iteration=iteration,accepted=accepted,objective=float(residual@residual),metrics=metrics,trials=trials)
        report['history'].append(item);report['after']=metrics
        save_json(output/'progress.json',report)
        print('GUARD STEP',json.dumps(item),flush=True)
        if not accepted:break
        if current-cost<1e-4*max(current,1.):break
    model.line.to_json(output/'candidate_machine.json.gz')
    report.update(status='completed',accepted_steps=sum(r['accepted'] for r in report['history']))
    save_json(output/'progress.json',report)
    return output


def run_candidate(seed,mode,variant):
    from transmission import TransmissionSettings, run_transmission
    baseline=ROOT/f'experiments/transmission_{seed}_{mode}_n050'
    settings=json.loads((baseline/'configuration.json').read_text())['settings']
    machine=OUT/f'{seed}_{variant}'/'candidate_machine.json.gz'
    report=json.loads((machine.parent/'progress.json').read_text())
    if variant=='waist':
        if not (report['waist_targets_met'] and report['ip_coupling_dispersion_preserved']):
            raise RuntimeError('Waist candidate did not meet its validation conditions')
    elif not report['accepted_steps']:
        raise RuntimeError('Dispersion candidate has no accepted steps')
    settings.update(machine=machine,output_dir=OUT/f'transmission_{seed}_{variant}_{mode}',
        nominal_reference=Path(settings['nominal_reference']),resume=False,
        turns=3900 if seed==132602 else 6000,
        label=f'Seed {seed}, experimental {variant}, 50% intensity, {mode}')
    # Keep the original injected covariance/draws, radiation RNG, BB and full
    # clearance convention. Solve the centroid against the candidate's orbit;
    # do not claim these are identical absolute six-dimensional coordinates.
    return run_transmission(TransmissionSettings(**settings))


def replay_ready_candidates():
    """Run only the three authorized comparisons as their candidates finish."""
    jobs=[dict(seed=132602,mode='betatron',variant='waist',status='waiting'),
          dict(seed=132601,mode='hybrid',variant='guard',status='waiting'),
          dict(seed=132601,mode='off_momentum',variant='guard',status='waiting')]
    children={}
    while True:
        for i,job in enumerate(jobs):
            if job['status']=='waiting' and not (OUT/'STOP').exists():
                p=OUT/f"{job['seed']}_{job['variant']}"/'progress.json'
                if not p.exists():continue
                report=json.loads(p.read_text())
                if report['status']!='completed':continue
                if job['variant']=='waist':
                    valid=report['waist_targets_met'] and report['ip_coupling_dispersion_preserved']
                else:valid=report['accepted_steps']>0
                if not valid:
                    job.update(status='not_launched',reason='Candidate did not satisfy validation conditions');continue
                log=OUT/f"tracking_{job['seed']}_{job['mode']}.log"
                with log.open('w') as stream:
                    command=[sys.executable,'-u','-c',
                        f"from experiment_ip_dispersion_guard import run_candidate; run_candidate({job['seed']}, {job['mode']!r}, {job['variant']!r})"]
                    children[i]=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                job.update(status='running',pid=children[i].pid,log=str(log),
                    output=str(OUT/f"transmission_{job['seed']}_{job['variant']}_{job['mode']}"))
                print('TRACKING STARTED',job,flush=True)
            elif job['status']=='running':
                code=children[i].poll()
                if code is not None:job.update(status='completed' if code==0 else 'failed',exit_code=code)
        done=all(job['status'] not in ('waiting','running') for job in jobs)
        save_json(OUT/'replays.json',dict(pid=os.getpid(),status='completed' if done else 'running',jobs=jobs))
        if done:return
        if (OUT/'STOP').exists() and all(job['status']!='running' for job in jobs):return
        time.sleep(10)


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s: %(message)s',datefmt='%H:%M:%S')
    finish_waist()
