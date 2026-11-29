"""Standard squeeze with measured phase directions only if nominal steps stall."""
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import correction_from_threading as fixed
from measured_phase import measured_step
original=fixed.guarded_step
fallbacks=[]
def guarded(correction,optimizer,tw,**kwargs):
    trial,changed=original(correction,optimizer,tw,**kwargs)
    if optimizer is correction.optimizers.optics and not changed:
        start=perf_counter()
        trial,changed=measured_step(correction,optimizer,tw)
        fallbacks.append(dict(accepted=changed,seconds=perf_counter()-start))
    return trial,changed
fixed.guarded_step=guarded
spec=importlib.util.spec_from_file_location('squeeze',ROOT/'104_squeeze.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    line,correction,program,orbit=module.main()
finally:
    (OUT/'squeeze_phase_fallbacks.json').write_text(json.dumps(fallbacks,indent=2)+'\n')
