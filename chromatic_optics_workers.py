"""Independent nominal-response workers; never used to calibrate error seeds."""
from dataclasses import asdict
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import numpy as np
import xtrack as xt
from orbit_tune_feedback import IPFeedbackSettings
from commissioning_settings import IPSettings
from ip_references import IPReference, nominal_feedback
from radiation_tools import save_json
from commissioning_radiation import reference_twiss


def worker(directory,index,count):
    from corr_chromatic_optics import (ChromaticOpticsCorrection, ChromaticOpticsSettings,
                                       probe_chromatic_optics_column)
    directory=Path(directory);job=json.loads((directory/'job.json').read_text())
    spec=json.loads((directory/'spec.json').read_text())
    line=xt.load(directory/'nominal.json.gz',with_progress=False);line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK=False;line.configure_radiation(model='mean')
    reference = IPReference(reference_twiss(line), Path(job['reference_dir']))
    # Keep the parent's exact local momentum after serializing the line.
    reference.twiss_kwargs = job['twiss_kwargs']
    job['ip_settings']['waist_feedback'] = IPFeedbackSettings(**job['ip_settings']['waist_feedback'])
    evaluation = ChromaticOpticsCorrection(line, reference, nominal_feedback(line, reference),
        ChromaticOpticsSettings(**job['settings']), IPSettings(**job['ip_settings']), spec, nominal=True)
    values=np.array(line.get(evaluation.knobs),float);columns=[];indices=[]
    for j in range(index,len(values),count):
        columns.append(probe_chromatic_optics_column(evaluation, values, j))
        indices.append(j)
        np.savez_compressed(directory/f'worker_{index}.npz',indices=indices,matrix=np.array(columns).T)
        save_json(directory/f'worker_{index}.json',dict(completed=len(indices),last_column=j))
        print(f'Column {j+1}/{len(values)}',flush=True)


def measure_parallel(evaluation,directory,settings,ip_settings,report):
    import fcntl
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        evaluation.line.to_json(directory/'nominal.json.gz')
        save_json(directory/'spec.json',evaluation.spec)
        save_json(directory/'job.json',dict(reference_dir=str(evaluation.reference.reference_dir.resolve()),
            twiss_kwargs=evaluation.reference.twiss_kwargs,settings=asdict(settings),ip_settings=asdict(ip_settings)))
        count=min(settings.response_workers,len(evaluation.knobs))
        children=[]
        try:
            for i in range(count):
                (directory/f'worker_{i}.json').unlink(missing_ok=True)
                (directory/f'worker_{i}.npz').unlink(missing_ok=True)
                with (directory/f'worker_{i}.log').open('w') as stream:
                    code=f'from chromatic_optics_workers import worker; worker({str(directory.resolve())!r},{i},{count})'
                    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1')
                    children.append(subprocess.Popen([sys.executable,'-u','-c',code],
                        cwd=Path(__file__).resolve().parent,env=env,stdout=stream,stderr=subprocess.STDOUT))
            previous=-1
            while True:
                done=sum(json.loads((directory/f'worker_{i}.json').read_text())['completed']
                    for i in range(count) if (directory/f'worker_{i}.json').exists())
                if done!=previous:report(done,len(evaluation.knobs));previous=done
                codes=[child.poll() for child in children]
                if any(c not in (None,0) for c in codes):raise RuntimeError(f'Nominal response worker failed; inspect {directory}')
                if all(c is not None for c in codes):break
                time.sleep(3)
            columns={}
            for i in range(count):
                with np.load(directory/f'worker_{i}.npz') as data:
                    columns.update({int(j):v for j,v in zip(data['indices'],data['matrix'].T)})
            if sorted(columns)!=list(range(len(evaluation.knobs))):raise RuntimeError('Incomplete nominal response')
            matrix=np.column_stack([columns[i] for i in range(len(columns))])
            if not np.all(np.isfinite(matrix)):raise ValueError('Nonfinite nominal response')
            return matrix
        finally:
            for child in children:
                if child.poll() is None:child.terminate()
            for child in children:
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.kill();child.wait()
