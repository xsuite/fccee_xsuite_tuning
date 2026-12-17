"""Seed 132601: fit off-energy coupling and vertical dispersion together.

Reuse the first experiment's dispersion/on-energy response rows. Measure the
new coupling rows on the same input machine; this is still seed-specific.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import numpy as np

import ip_response_cache as response_tools
from radiation_tools import save_json
from experiment_ip_dispersion_guard import (ROOT,OUT,GUARD_OFFSETS,GUARD_WORKERS,
    prepare,DispersionEvaluation,run_candidate)

OUTPUT=OUT/'132601_joint'


class JointEvaluation(DispersionEvaluation):
    def __init__(self,model,initial,feedback):
        super().__init__(model,initial,feedback)
        self.base_target=self.target.copy()
        size=len(GUARD_OFFSETS)*(4*len(model.obs)+4*len(model.ii)+1)
        self.target=np.r_[self.target,np.zeros(size)]

    def coupling_vector(self):
        blocks=[]
        for offset in GUARD_OFFSETS:
            tw=self.last_off[offset]
            for key in ('f1001','f1010'):
                for part in ('real','imag'):
                    values=getattr(tw[key],part)
                    blocks.extend([values[self.model.ii]/.003,
                                   values[self.model.obs]/(.003*self.model.norm)])
            blocks.append(np.array([float(tw.c_minus)/.001]))
        return np.concatenate(blocks)

    def evaluate(self):
        base=super().evaluate()
        return np.r_[base,self.coupling_vector()]


def make_model():
    model,initial,feedback,path=prepare(132601)
    evaluation=JointEvaluation(model,initial,feedback)
    values=np.asarray(model.line.get(evaluation.knobs),float)
    scales=np.asarray(evaluation.spec['scales'])
    return model,evaluation,values,scales,path


def measure_extra(worker):
    model,evaluation,values,scales,path=make_model()
    cached=np.load(OUT/'132601_guard/response.npz')['matrix']
    columns=[];indices=[];base_errors=[]
    for j in range(worker,len(values),GUARD_WORKERS):
        shift=np.zeros(len(values));shift[j]=.25*scales[j]
        evaluation.set(values+shift);plus=evaluation.evaluate()
        evaluation.set(values-shift);minus=evaluation.evaluate()
        derivative=(plus-minus)/.5
        base=derivative[:len(evaluation.base_target)]
        discrepancy=float(np.linalg.norm(base-cached[:,j])/max(np.linalg.norm(cached[:,j]),1e-12))
        base_errors.append(discrepancy)
        # Same input, observables and feedback: verify cached rows rather than
        # silently combining responses from incompatible evaluations.
        if discrepancy>.05:raise RuntimeError(f'Cached row mismatch, column {j}: {discrepancy}')
        columns.append(derivative[len(evaluation.base_target):]);indices.append(j)
        np.savez_compressed(OUTPUT/f'worker_{worker}_columns.npz',indices=indices,
                            matrix=np.array(columns).T,base_relative_errors=base_errors)
        save_json(OUTPUT/f'worker_{worker}_progress.json',dict(status='measuring',completed=len(indices),column=j))
        print('COUPLING COLUMN',j,'cached row error',discrepancy,flush=True)
    save_json(OUTPUT/f'worker_{worker}_progress.json',dict(status='completed',completed=len(indices)))


def fit_joint():
    if OUTPUT.exists():raise FileExistsError(OUTPUT)
    OUTPUT.mkdir(parents=True)
    model,evaluation,values,scales,path=make_model()
    with np.load(OUT/'132601_guard/response.npz') as data:
        meta=json.loads(str(data['metadata']));base_matrix=data['matrix'].copy()
    input_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    assert meta['input_sha256']==input_hash
    assert meta['spec']==evaluation.spec
    assert meta['offsets']==list(GUARD_OFFSETS)
    evaluation.set(values);residual=evaluation.evaluate()-evaluation.target
    report=dict(status='measuring',seed=132601,input=str(path),input_sha256=input_hash,
        before=evaluation.metrics(),history=[],offsets=list(GUARD_OFFSETS),
        cached_response=str(OUT/'132601_guard/response.npz'),
        coupling_scales=dict(ip_rdt=.003,bpm_rdt_rms=.003,c_minus=.001),
        scope='On-momentum targets plus off-momentum dispersion AND coupling; no BB in fit')
    save_json(OUTPUT/'progress.json',report)
    children=[]
    for worker in range(GUARD_WORKERS):
        with (OUTPUT/f'worker_{worker}.log').open('w') as log:
            children.append(subprocess.Popen([sys.executable,'-u','-c',
                f'from experiment_ip_joint_correction import measure_extra; measure_extra({worker})'],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT))
    while any(child.poll() is None for child in children):
        if any(child.poll() not in (None,0) for child in children):
            for child in children:
                if child.poll() is None:child.terminate()
            raise RuntimeError('Coupling response worker failed')
        time.sleep(3)
    if any(child.returncode for child in children):raise RuntimeError('Coupling response worker failed')
    extra=np.empty((len(residual)-base_matrix.shape[0],len(values)))
    filled=[];errors=[]
    for worker in range(GUARD_WORKERS):
        with np.load(OUTPUT/f'worker_{worker}_columns.npz') as data:
            extra[:,data['indices']]=data['matrix'];filled.extend(data['indices'].tolist())
            errors.extend(data['base_relative_errors'].tolist())
    assert sorted(filled)==list(range(len(values)))
    report['maximum_cached_row_discrepancy']=max(errors)
    matrix=np.vstack([base_matrix,extra])
    response=response_tools.save(OUTPUT/'response.npz',dict(input_sha256=input_hash,
        spec=evaluation.spec,offsets=list(GUARD_OFFSETS),coupling_scales=report['coupling_scales'],
        cached_base_response=str(OUT/'132601_guard/response.npz')),matrix)
    original=json.loads((ROOT/'experiments/commissioning_132601/ip_correction/coupling_dispersion_trims.json').read_text())
    total0=np.array([(values[i]-original[k]['before'])/scales[i] for i,k in enumerate(evaluation.knobs)])
    u=np.zeros(len(values));ridge=.03
    report['status']='correcting';save_json(OUTPUT/'progress.json',report)
    for iteration in range(12):
        evaluation.set(values+u*scales);residual=evaluation.evaluate()-evaluation.target
        current=float(residual@residual+ridge**2*np.sum((total0+u)**2))
        step=response_tools.solve(response,residual,total0+u,ridge=ridge)
        step*=min(1.,20/max(1e-20,max(abs(step))))
        accepted=False;trials=[]
        for gain in (1.,.5,.25,.125,.0625):
            evaluation.set(values+(u+gain*step)*scales)
            try:
                trial=evaluation.evaluate()-evaluation.target;metrics=evaluation.metrics()
                reasons=evaluation.acceptable(metrics)
                cost=float(trial@trial+ridge**2*np.sum((total0+u+gain*step)**2))
                trials.append(dict(gain=gain,cost=cost,rejected_by=reasons))
                if not reasons and cost<current:
                    u+=gain*step;accepted=True;break
            except (ValueError,RuntimeError) as error:trials.append(dict(gain=gain,error=str(error)))
        evaluation.set(values+u*scales);residual=evaluation.evaluate()-evaluation.target
        report['after']=evaluation.metrics()
        item=dict(iteration=iteration,accepted=accepted,objective=float(residual@residual),
                  metrics=report['after'],trials=trials)
        report['history'].append(item);save_json(OUTPUT/'progress.json',report)
        print('JOINT STEP',json.dumps(item),flush=True)
        if not accepted or current-cost<1e-4*max(current,1.):break
    model.line.to_json(OUTPUT/'candidate_machine.json.gz')
    report.update(status='completed',accepted_steps=sum(row['accepted'] for row in report['history']))
    save_json(OUTPUT/'progress.json',report)
    return report


def run_experiment():
    try:
        report=fit_joint()
        if not report['accepted_steps']:return
        # Let the previously authorized comparison finish; no new campaign.
        previous=OUT/'replays.json'
        while previous.exists() and json.loads(previous.read_text())['status']!='completed':time.sleep(10)
        jobs=[];children=[]
        for mode in ('hybrid','off_momentum'):
            log=OUTPUT/f'tracking_{mode}.log'
            with log.open('w') as stream:
                child=subprocess.Popen([sys.executable,'-u','-c',
                    f'from experiment_ip_dispersion_guard import run_candidate; run_candidate(132601,{mode!r},"joint")'],
                    cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            children.append(child);jobs.append(dict(mode=mode,pid=child.pid,status='running',log=str(log),
                output=str(OUT/f'transmission_132601_joint_{mode}')))
        while True:
            for child,job in zip(children,jobs):
                code=child.poll()
                if code is not None:job.update(status='completed' if code==0 else 'failed',exit_code=code)
            done=all(child.poll() is not None for child in children)
            save_json(OUTPUT/'replays.json',dict(status='completed' if done else 'running',jobs=jobs))
            if done:return
            time.sleep(10)
    except BaseException as error:
        if OUTPUT.exists():save_json(OUTPUT/'failure.json',dict(error=f'{type(error).__name__}: {error}'))
        raise


if __name__=='__main__':run_experiment()
