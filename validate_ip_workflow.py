"""Validate the revised IP procedure on three saved global-correction results.

Edit constants here. Originals and the stopped transmission campaign are never
modified. At most one correction and three transmission jobs run concurrently.
"""
from dataclasses import asdict
from pathlib import Path
import fcntl
import json
import logging
import os
import subprocess
import sys
import time

from radiation_tools import save_json

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'experiments/ip_joint_validation_20261217'
REFERENCE=ROOT/'experiments/minimal_reference'
SEEDS=(132601,132602,132504)
MODES=('off_momentum','hybrid','betatron')
TURNS=6000
TRACKING_SLOTS=3
EXTERNAL_OUTPUTS=[ROOT/f'experiments/ip_dispersion_guard_20261217/transmission_132601_joint_{mode}_batch2'
                  for mode in ('off_momentum','hybrid')]


def correct_seed(seed):
    from corr_ip import IPSettings,plan_ip_correction,run_ip_correction
    from commissioning_settings import make_commissioning_settings
    from progress_log import start_progress_log
    output=OUTPUT/f'seed_{seed}'
    input_file=ROOT/f'experiments/commissioning_{seed}/global_machine.json.gz'
    if (output/'correction/progress.json').exists():raise FileExistsError(output)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s: %(message)s')
    logging.getLogger('xdeps').setLevel(logging.WARNING)
    handler=start_progress_log(output/'progress.jsonl',workflow='IP workflow validation',
        settings=make_commissioning_settings(),input_file=input_file)
    try:
        plan_ip_correction()
        run_ip_correction(input_file,output/'correction',REFERENCE,settings=IPSettings())
    finally:
        logging.getLogger().removeHandler(handler);handler.close()


def track_seed(seed,mode):
    from transmission import TransmissionSettings,run_transmission
    output=OUTPUT/f'seed_{seed}'
    report=json.loads((output/'correction/progress.json').read_text())
    if not report.get('accepted'):raise RuntimeError('Correction did not pass acceptance')
    baseline=ROOT/f'experiments/transmission_{seed}_{mode}_n050/configuration.json'
    settings=json.loads(baseline.read_text())['settings']
    settings.update(machine=Path(report['output']),nominal_reference=Path(settings['nominal_reference']),
        output_dir=output/f'transmission_{mode}',resume=False,turns=TURNS,
        label=f'{seed} · revised joint IP workflow · 50% intensity · {mode}')
    logging.getLogger('xdeps').setLevel(logging.WARNING)
    run_transmission(TransmissionSettings(**settings))


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=(OUTPUT/'scheduler.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUTPUT/'validation.json').exists():raise FileExistsError('Validation already launched; inspect its state before resuming')
    jobs=[dict(kind='correction',seed=seed,status='queued') for seed in SEEDS]
    jobs += [dict(kind='tracking',seed=seed,mode=mode,status='queued') for seed in SEEDS for mode in MODES]
    children={}
    def launch(index,job):
        output=OUTPUT/f"seed_{job['seed']}";output.mkdir(exist_ok=True)
        suffix='correction' if job['kind']=='correction' else job['mode']
        log=output/f'{suffix}.log'
        call=f"correct_seed({job['seed']})" if job['kind']=='correction' else f"track_seed({job['seed']},{job['mode']!r})"
        with log.open('w') as stream:
            child=subprocess.Popen([sys.executable,'-u','-c',f'from validate_ip_workflow import correct_seed,track_seed; {call}'],
                cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        children[index]=child
        job.update(status='running',pid=child.pid,log=str(log),started=time.time())
    try:
        while True:
            for index,child in children.items():
                job=jobs[index];code=child.poll()
                if code is not None and job['status']=='running':
                    job.update(status='completed' if code==0 else 'failed',exit_code=code)
                    if job['kind']=='correction' and code==0:
                        report=json.loads((OUTPUT/f"seed_{job['seed']}/correction/progress.json").read_text())
                        job['accepted']=report.get('accepted',False)
                        if not job['accepted']:job['status']='incomplete'
            for job in jobs:
                if job['kind']=='tracking' and job['status']=='queued':
                    correction=next(row for row in jobs if row['seed']==job['seed'] and row['kind']=='correction')
                    if correction['status'] in ('failed','incomplete'):
                        job.update(status='not_launched',reason='IP correction did not pass acceptance')
            external=0
            for directory in EXTERNAL_OUTPUTS:
                path=directory/'summary.json'
                summary=json.loads(path.read_text()) if path.exists() else {}
                if summary.get('status') not in ('complete','failed','interrupted'):external+=1
            running_correction=sum(j['status']=='running' and j['kind']=='correction' for j in jobs)
            running_tracking=external+sum(j['status']=='running' and j['kind']=='tracking' for j in jobs)
            if not (OUTPUT/'STOP').exists():
                for index,job in enumerate(jobs):
                    if job['status']!='queued':continue
                    if job['kind']=='correction' and running_correction==0:
                        launch(index,job);running_correction+=1
                    elif job['kind']=='tracking' and running_tracking<TRACKING_SLOTS:
                        correction=next(row for row in jobs if row['seed']==job['seed'] and row['kind']=='correction')
                        if correction.get('accepted'):
                            launch(index,job);running_tracking+=1
            done=all(j['status'] not in ('queued','running') for j in jobs)
            save_json(OUTPUT/'validation.json',dict(status='completed' if done else 'running',pid=os.getpid(),
                turns=TURNS,seeds=list(SEEDS),external_tracking_reserved=external,jobs=jobs))
            if done:return
            if (OUTPUT/'STOP').exists() and not any(j['status']=='running' for j in jobs):return
            time.sleep(5)
    finally:
        for child in children.values():
            if child.poll() is None:child.terminate()
        lock.close()


def wait_for_responses():
    from corr_ip import IPSettings,nominal_model,orbit_response_data,Feedback,make_evaluation,STAGES
    import ip_response_cache as cache
    settings=IPSettings()
    model=nominal_model(REFERENCE,settings)
    orbit=orbit_response_data(REFERENCE)
    for stage in STAGES:
        evaluation=make_evaluation(model,stage,Feedback(model,model.twiss(),orbit),settings)
        path=REFERENCE/'ip_responses'/cache.fingerprint(evaluation.spec)/f'{stage}.npz'
        started=time.monotonic()
        while not path.exists():
            save_json(OUTPUT/'preparation_wait.json',dict(status='waiting',stage=stage,path=str(path)))
            if (OUTPUT/'STOP').exists():return False
            if time.monotonic()-started>3600:raise TimeoutError(f'Response preparation did not finish: {path}')
            time.sleep(5)
        cache.load(path,evaluation.spec)
    save_json(OUTPUT/'preparation_wait.json',dict(status='ready'))
    return True


if __name__=='__main__':
    if wait_for_responses():run()
