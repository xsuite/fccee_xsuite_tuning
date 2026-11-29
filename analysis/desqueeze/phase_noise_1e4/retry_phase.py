"""Resume the phase correction, testing SVD cutoffs using measured objectives."""
from copy import copy
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import xtrack as xt
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import commissioning
import correction_from_threading as fixed
from correction_workflow import FCCeeCorrection, prepare_reference, DEFAULT_STEPS_R_MATRIX

started=perf_counter()
def log(*args):
    print(f'[{perf_counter()-started:.1f}s]',*args,flush=True)
line=xt.load(OUT/'commissioned/partial.json')
line.twiss_default['steps_R_matrix']=DEFAULT_STEPS_R_MATRIX.copy()
circuits=line.metadata['correction_knobs']
knobs=circuits['orbit']['x']['knobs']+circuits['orbit']['y']['knobs']
for name in ('optics','coupling','tunes','chromaticity'): knobs+=circuits[name]['knobs']
saved={k:float(line[k]) for k in knobs+['on_errors','on_nonlinear']}
try:
    reference=prepare_reference(line)
    correction=FCCeeCorrection(line,reference_twiss=reference,optics_observables='phase',
        precompute_orbit_svd=False,initialize=False,log=log)
finally:
    line.set(saved)
correction.last_accepted_twiss=correction.twiss(co_guess=line.metadata['orbit_guesses'][line.element_names[0]],chrom=True)
before=correction.compute_metrics(correction.last_accepted_twiss)
original=fixed.guarded_step
attempts=[]
def adaptive_step(correction, optimizer, tw, **kwargs):
    result, changed=original(correction,optimizer,tw,**kwargs)
    if optimizer is not correction.optimizers.optics or changed:
        return result,changed
    initial=optimizer.rcond
    decomposition=optimizer.response.svd
    for cutoff in (1e-4,1e-3,1e-2,1e-6):
        if cutoff==initial: continue
        optimizer.rcond=cutoff
        log('Trying phase response cutoff',cutoff)
        result,changed=original(correction,optimizer,tw,**kwargs)
        attempts.append(dict(cutoff=cutoff,accepted=changed))
        assert optimizer.response.svd is decomposition
        if changed:
            optimizer.settings=copy(optimizer.settings)
            optimizer.settings.rcond=cutoff
            return result,True
    optimizer.rcond=initial
    return tw,False
fixed.guarded_step=adaptive_step
success=fixed.correct_from_threading(correction,max_iterations=40,orbit_penalty=10.,startup_iterations=0)
output=OUT/'commissioned_retry'
output.mkdir(exist_ok=True)
commissioning.save_phase_result(line,correction,output,before,success)
(output/'cutoff_attempts.json').write_text(json.dumps(attempts,indent=2)+'\n')
log('RESULT',success,'elapsed',perf_counter()-started)
if not success: raise RuntimeError(correction.failure_reason)
