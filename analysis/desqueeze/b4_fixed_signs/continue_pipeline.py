"""Full commissioning, squeeze and aperture analysis with corrected b4 parity."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
SOURCE=ROOT/'analysis/desqueeze/fccee_z_lcc_desqueezed_errors.json'
ENV=os.environ.copy()
ENV.update(OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', OMP_NUM_THREADS='8',
           MPLBACKEND='Agg', MPLCONFIGDIR='/private/tmp/fccee-mpl')

def stamp():
    return datetime.now(ZoneInfo('Europe/Zurich')).isoformat(timespec='seconds')

def log(message):
    message=f'[{stamp()}] {message}'
    print(message,flush=True)
    with (OUT/'progress.log').open('a') as stream:
        print(message,file=stream)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save():
    report['elapsed_seconds']=perf_counter()-started
    temp=OUT/'run.tmp.json'
    temp.write_text(json.dumps(report,indent=2)+'\n')
    temp.replace(OUT/'run.json')

def stage(name,script,args):
    log('START '+name)
    entry=dict(name=name,status='running',started=stamp())
    report['stages'].append(entry)
    t0=perf_counter()
    command=[sys.executable,'-u',str(script),*map(str,args)]
    entry['command']=command
    with (OUT/(name+'_console.log')).open('w',buffering=1) as stream:
        with subprocess.Popen(command,cwd=ROOT,env=ENV,stdout=stream,stderr=subprocess.STDOUT) as child:
            entry['pid']=child.pid
            save()
            try:
                code=child.wait()
            except BaseException:
                child.terminate()
                child.wait()
                raise
    entry.update(exit_code=code,seconds=perf_counter()-t0,finished=stamp())
    if code:
        entry['status']='failed'
        raise RuntimeError(f'{name} exited with {code}; see {name}_console.log')
    if name in ('commissioned','squeezed'):
        result=json.loads((OUT/name/'report.json').read_text())
        assert result['success'] if name=='commissioned' else result['status']=='complete'
    entry['status']='complete'
    save()
    log(f'COMPLETE {name}: {entry["seconds"]:.1f} s')

started=perf_counter()
report=json.loads((OUT/'run.json').read_text())
previous_elapsed=report['elapsed_seconds']
started-=previous_elapsed
report['initial_failure']=report.pop('error',None)
report['status']='running'
report['recovery']=dict(machine=str(OUT/'commissioned_measured_tunes/machine.json'),
    method='Nominal SVD cutoff retry, then measured phase/Dx/tune directions with tune restoration within each trial',
    thresholds_unchanged=True,errors_unchanged=True)
assert json.loads((OUT/'commissioned_measured_tunes/report.json').read_text())['success']
save()
try:
    for name,script,args in [
        ('squeezed',OUT/'run_squeeze.py',['--input',OUT/'commissioned_measured_tunes/machine.json','--output',OUT/'squeezed']),
        ('validate_squeezed',OUT/'validate.py',[OUT/'squeezed','--position','99']),
        ('momentum_scan',OUT/'scan.py',[OUT/'squeezed/machine.json',OUT/'momentum_scan']),
        ('da_ma',OUT/'run_da_ma.py',[]),
        ('comparison',OUT/'compare.py',[])]:
        stage(name,script,args)
    assert digest(SOURCE)==report['source_sha256']
    report['status']='complete'
    log('COMPLETE: fixed-sign b4 squeeze, reload checks, tune scan and DA/MA')
except BaseException as exc:
    report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    log(report['error'])
    raise
finally:
    save()
