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

if (OUT/'run.json').exists():
    raise RuntimeError('Preserve this experiment; select another output folder')
started=perf_counter()
report=dict(status='running',started=stamp(),pid=os.getpid(),source=str(SOURCE),
    source_sha256=digest(SOURCE),stages=[],seed=12345,
    git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
    settings=dict(b4_enabled=True,systematic_sign_convention='aperture_parity_v1',
        disk_response_cache=False,da_ma_turns=300,twiss_method='4d',radiation=None))
save()
try:
    source=json.loads(SOURCE.read_text())
    assert source['metadata']['tuning_errors']['systematic_sign_convention']=='aperture_parity_v1'
    assert source['_var_management_data']['var_values']['on_error_field_k3']==1.
    assert all(source['_var_management_data']['var_values'][k]==1.
               for k in source['metadata']['tuning_errors']['knobs'])
    shutil.copyfile(SOURCE,OUT/'uncorrected.json')
    del source
    for name,script,args in [
        ('commissioned',ROOT/'103_commission.py',['--input',OUT/'uncorrected.json','--output',OUT/'commissioned']),
        ('squeezed',ROOT/'104_squeeze.py',['--input',OUT/'commissioned/machine.json','--output',OUT/'squeezed']),
        ('validate_squeezed',OUT/'validate.py',[OUT/'squeezed','--position','99']),
        ('momentum_scan',OUT/'scan.py',[OUT/'squeezed/machine.json',OUT/'momentum_scan']),
        ('da_ma',OUT/'run_da_ma.py',[])]:
        stage(name,script,args)
    assert digest(SOURCE)==report['source_sha256']
    report['status']='complete'
    log('COMPLETE: corrected-sign b4 commissioning, squeeze, reload validation, tune scan and DA/MA')
except BaseException as exc:
    report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    log(report['error'])
    raise
finally:
    save()
