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
line=xt.load(OUT/'commissioned_measured_tunes/partial.json')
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
from measured_phase_larger import measured_step

def adaptive_step(correction, optimizer, tw, **kwargs):
    result,changed=original(correction,optimizer,tw,**kwargs)
    if optimizer is correction.optimizers.optics and not changed:
        result,changed=measured_step(correction,optimizer,tw)
        if changed:
            commissioning.save_orbit_guess(line,result)
            line.to_json(OUT/'larger_probe_checkpoint.json',indent=None)
        return result,changed
    return result,changed
fixed.guarded_step=adaptive_step
success=fixed.correct_from_threading(correction,max_iterations=40,orbit_penalty=10.,startup_iterations=0)
output=OUT/'commissioned_larger_probes'
output.mkdir(exist_ok=True)
commissioning.save_phase_result(line,correction,output,before,success)
(output/'cutoff_attempts.json').write_text(json.dumps(attempts,indent=2)+'\n')
log('RESULT',success,'elapsed',perf_counter()-started)
if not success: raise RuntimeError(correction.failure_reason)
