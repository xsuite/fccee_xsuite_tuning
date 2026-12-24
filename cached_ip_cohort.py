"""Fixed six-seed test of cached-only IP correction, without transmission."""
from dataclasses import asdict
from pathlib import Path
import fcntl
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from urllib.parse import quote

from corr_ip import IPSettings
from radiation_tools import save_json

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'experiments/cached_ip_validation_20261217'
REFERENCE=ROOT/'experiments/minimal_reference'
SAVED_SEEDS=(132601,132602,132504,132603)
NEW_SEEDS=(132604,132605)
SETTINGS=IPSettings(check_directions=0,allow_measured_fallback=False,response_workers=3)


def global_input(seed):
    return ((ROOT/f'experiments/commissioning_{seed}') if seed in SAVED_SEEDS
            else OUTPUT/f'seed_{seed}/global')/'global_machine.json.gz'


def worker(kind,seed=None):
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s: %(message)s')
    logging.getLogger('xdeps').setLevel(logging.WARNING)
    from commissioning_settings import make_commissioning_settings
    from progress_log import start_progress_log
    from corr_ip import prepare_ip_responses,run_ip_correction,plan_ip_correction
    started=time.perf_counter()
    if kind=='prepare':
        handler=start_progress_log(OUTPUT/'preparation/progress.jsonl',workflow='Shared IP response preparation',
            settings=make_commissioning_settings(),input_file=REFERENCE/'optics/fccee_z_lcc_nominal.json')
        plan_ip_correction()
        from ip_references import save_ip_references
        clean, responses, specs = prepare_ip_responses(REFERENCE, settings=SETTINGS)
        save_ip_references(clean, responses, specs, settings=SETTINGS)
        save_json(OUTPUT/'preparation/result.json',dict(status='completed',elapsed_s=time.perf_counter()-started,
            fingerprints={k:hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest() for k,v in specs.items()}))
        handler.close()
    elif kind=='global':
        from commissioning_run import CommissioningRunConfig,run_commissioning
        folder=OUTPUT/f'seed_{seed}/global'
        result=run_commissioning(CommissioningRunConfig(seed=seed,reference_dir=REFERENCE,output_dir=folder,
            run_ip_correction=False,run_checks=False))
        save_json(folder/'cohort_result.json',dict(status=result.report['status'],elapsed_s=time.perf_counter()-started))
        if result.report['status']!='completed':raise RuntimeError('Global correction did not finish')
    else:
        folder=OUTPUT/f'seed_{seed}/ip'
        handler=start_progress_log(folder/'progress.jsonl',workflow='Cached IP cohort',
            settings=make_commissioning_settings(),input_file=global_input(seed))
        plan_ip_correction()
        _,result=run_ip_correction(global_input(seed),folder/'correction',REFERENCE,settings=SETTINGS)
        if any(row.get('measured') for row in result['history']):
            raise RuntimeError('Unexpected seed-specific response measurement')
        handler.close()


def summary(jobs):
    rows=[]
    for seed in SAVED_SEEDS+NEW_SEEDS:
        job=next(j for j in jobs if j['kind']=='ip' and j['seed']==seed)
        path=OUTPUT/f'seed_{seed}/ip/correction/progress.json'
        report=json.loads(path.read_text()) if path.exists() else {}
        rows.append(dict(seed=seed,status=report.get('status',job['status']),
            elapsed_s=report.get('elapsed_s'),metrics=report.get('after'),
            acceptance_failures=report.get('acceptance_failures',[]),
            stages=[{k:r.get(k) for k in ('stage','stop_reason','target_met','accepted_steps','elapsed_s','measured')}
                    for r in report.get('history',[])],
            viewer='http://localhost:8767/?folder='+quote(str(OUTPUT/f'seed_{seed}/ip'))))
    save_json(OUTPUT/'summary.json',rows)
    text=['# Cached-only IP correction cohort','',
          'Identical settings; no seed-specific response builds, no directional probes, no beam–beam.',
          '', '| Seed | Status | IP time [min] | Stage outcome |', '|---|---|---:|---|']
    for row in rows:
        elapsed=f"{row['elapsed_s']/60:.1f}" if row['elapsed_s'] is not None else '—'
        stages='; '.join(f"{r['stage']}: {r['stop_reason']}" for r in row['stages']) or '—'
        text.append(f"| {row['seed']} | [{row['status']}]({row['viewer']}) | {elapsed} | {stages} |")
    (OUTPUT/'summary.md').write_text('\n'.join(text)+'\n')


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=(OUTPUT/'scheduler.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUTPUT/'status.json').exists():raise FileExistsError('Cohort already launched; use a fresh output folder to repeat')
    for seed in SAVED_SEEDS:
        if not global_input(seed).exists():raise FileNotFoundError(global_input(seed))
    save_json(OUTPUT/'configuration.json',dict(settings=asdict(SETTINGS),saved_seeds=SAVED_SEEDS,new_seeds=NEW_SEEDS,
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ('corr_ip.py','ip_joint_correction.py','ip_correction_steps.py','ip_references.py','cached_ip_cohort.py')},
        inputs={str(seed):dict(path=str(global_input(seed)),sha256=hashlib.sha256(global_input(seed).read_bytes()).hexdigest()) for seed in SAVED_SEEDS}))
    jobs=[dict(kind='prepare',seed=None,status='queued')]
    jobs += [dict(kind='global',seed=seed,status='queued') for seed in NEW_SEEDS]
    jobs += [dict(kind='ip',seed=seed,status='queued') for seed in SAVED_SEEDS+NEW_SEEDS]
    children={}
    try:
        while True:
            for index,child in children.items():
                code=child.poll();job=jobs[index]
                if code is not None and job['status']=='running':
                    job.update(status='completed' if code==0 else 'failed',exit_code=code,elapsed_s=time.time()-job['started'])
            preparation=jobs[0]
            for index,job in enumerate(jobs):
                if job['status']!='queued':continue
                if job['kind']=='ip':
                    global_job=next((j for j in jobs if j['kind']=='global' and j['seed']==job['seed']),None)
                    if preparation['status']=='failed' or (global_job and global_job['status']=='failed'):
                        job.update(status='not_launched',reason='Prerequisite failed');continue
                    ready=preparation['status']=='completed' and (global_job is None or global_job['status']=='completed')
                else:ready=True
                if not ready or (OUTPUT/'STOP').exists():continue
                if any(j['kind']==job['kind'] and j['status']=='running' for j in jobs):continue
                log=OUTPUT/(f"{job['kind']}_{job['seed']}.log" if job['seed'] else 'preparation.log')
                with log.open('w') as stream:
                    child=subprocess.Popen([sys.executable,'-u','-c',
                        f"from cached_ip_cohort import worker; worker({job['kind']!r},{job['seed']!r})"],
                        cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                children[index]=child
                job.update(status='running',pid=child.pid,started=time.time(),log=str(log))
            done=all(j['status'] not in ('queued','running') for j in jobs)
            save_json(OUTPUT/'status.json',dict(status='completed' if done else 'running',pid=os.getpid(),jobs=jobs))
            summary(jobs)
            if done or ((OUTPUT/'STOP').exists() and not any(j['status']=='running' for j in jobs)):return
            time.sleep(5)
    finally:
        for child in children.values():
            if child.poll() is None:child.terminate()
        lock.close()


if __name__=='__main__':run()
