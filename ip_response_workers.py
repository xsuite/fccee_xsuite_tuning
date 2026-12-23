"""Spawn isolated response workers; never fork a live Xobjects tracker."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json
import logging
import os
import subprocess
import sys
import time

import numpy as np

from radiation_tools import save_json
from reference_optics import load_twiss, save_twiss


class OrbitTarget(SimpleNamespace):
    def __getitem__(self, key):
        return getattr(self, key)


def measure_parallel(evaluation, values, scales, directory, settings, report):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    evaluation.set(values)
    evaluation.model.line.to_json(directory/'machine.json.gz')
    save_twiss(directory/'reference.npz', evaluation.model.ref, metadata=evaluation.model.kw)
    feedback = evaluation.feedback
    save_json(directory/'job.json',dict(reference_dir=str(evaluation.model.reference_dir.resolve()),
        stage=evaluation.stage,settings=asdict(settings),values=values.tolist(),scales=scales.tolist(),
        twiss_kwargs=evaluation.model.kw,
        feedback=dict(x=np.asarray(feedback.base.x).tolist(),y=np.asarray(feedback.base.y).tolist(),
                      qx=float(feedback.base.qx),qy=float(feedback.base.qy)),
        feedback_original=feedback.original.tolist(),spec=evaluation.spec))
    count = min(settings.response_workers,len(values))
    children=[]
    try:
        for worker in range(count):
            for suffix in ('progress.json','columns.npz'):
                (directory/f'worker_{worker}_{suffix}').unlink(missing_ok=True)
            with (directory/f'worker_{worker}.log').open('w') as stream:
                children.append(subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),
                    str(directory),str(worker),str(count)],stdout=stream,stderr=subprocess.STDOUT))
        reported=0
        while True:
            complete=0
            for worker in range(count):
                path=directory/f'worker_{worker}_progress.json'
                if path.exists(): complete+=json.loads(path.read_text())['completed']
            for index in range(reported,complete):report(f'Response {index+1}/{len(values)}')
            reported=complete
            codes=[child.poll() for child in children]
            if any(code not in (None,0) for code in codes):
                raise RuntimeError(f'Response worker failed; see {directory}/worker_*.log')
            if all(code is not None for code in codes):break
            time.sleep(1)
        columns={}
        for worker in range(count):
            with np.load(directory/f'worker_{worker}_columns.npz') as data:
                for index,column in zip(data['indices'],data['matrix'].T):columns[int(index)]=column
        if sorted(columns)!=list(range(len(values))):raise RuntimeError('Incomplete response columns')
        matrix=np.column_stack([columns[i] for i in range(len(values))])
        if not np.all(np.isfinite(matrix)):raise ValueError('Nonfinite response')
        return matrix
    finally:
        for child in children:
            if child.poll() is None:child.terminate()
        for child in children:
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        evaluation.set(values)


def worker(directory,index,count):
    import xtrack as xt
    from corr_ip import (IPSettings,Model,Feedback,orbit_response_data,make_evaluation)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s: %(message)s')
    logging.getLogger('xdeps').setLevel(logging.WARNING)
    directory=Path(directory)
    job=json.loads((directory/'job.json').read_text())
    settings=IPSettings(**job['settings'])
    kw=job['twiss_kwargs']
    reference=load_twiss(directory/'reference.npz',metadata=kw)
    line=xt.load(directory/'machine.json.gz',with_progress=False)
    line.build_tracker();line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK=False
    line.configure_radiation(model='mean')
    model=Model(line,reference,kw,job['reference_dir'])
    feedback=Feedback(model,model.twiss(),orbit_response_data(job['reference_dir']))
    evaluation=make_evaluation(model,job['stage'],feedback,settings)
    if evaluation.spec!=job['spec']:raise ValueError('Worker response definitions differ')
    # Reproduce the parent's restoration target and corrector reset values,
    # even when calibrating a replacement at a later accepted iterate.
    target=job['feedback'];target['x']=np.asarray(target['x']);target['y']=np.asarray(target['y'])
    feedback.base=OrbitTarget(**target);feedback.original=np.asarray(job['feedback_original'])
    values=np.asarray(job['values']);scales=np.asarray(job['scales'])
    columns=[];indices=[]
    for j in range(index,len(values),count):
        shift=np.zeros(len(values));shift[j]=.25*scales[j]
        evaluation.set(values+shift);plus=evaluation.evaluate()
        evaluation.set(values-shift);minus=evaluation.evaluate()
        columns.append((plus-minus)/.5);indices.append(j)
        np.savez_compressed(directory/f'worker_{index}_columns.npz',indices=indices,matrix=np.array(columns).T)
        save_json(directory/f'worker_{index}_progress.json',dict(completed=len(indices),column=j))
        print(f'Response column {j+1}/{len(values)}',flush=True)


if __name__=='__main__':
    # Internal subprocess protocol; user-facing scripts remain constants-only.
    worker(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
