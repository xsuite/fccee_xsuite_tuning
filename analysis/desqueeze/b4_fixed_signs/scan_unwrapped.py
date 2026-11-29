"""Repeat tune scan allowing integer phase wraps with continuous mode subspaces."""
import importlib.util
import inspect
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('scan',ROOT/'110_analyze_after_squeeze.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.INPUT=module.CLEAN_INPUT=OUT/'squeezed/machine.json'
module.OUTPUT_DIR=OUT/'momentum_scan_unwrapped'
module.SHOW_PLOTS=False
module.integer_wraps=[]
source=inspect.getsource(module.scan_momentum)
needle='''                        if np.max(np.abs(tune_step)) > MAX_TUNE_STEP:
'''
addition='''                        shifts = np.rint(tune_step)
                        if np.any(shifts):
                            # Express candidate normal modes in the preceding
                            # normal-coordinate frame. Require their transverse
                            # subspaces to remain almost entirely in the same mode.
                            transform = np.linalg.solve(seed.W_matrix[0,:4,:4], candidate.W_matrix[0,:4,:4])
                            overlap = [float(np.linalg.norm(transform[2*j:2*j+2,2*j:2*j+2])**2 /
                                             np.linalg.norm(transform[:,2*j:2*j+2])**2) for j in range(2)]
                            if np.max(np.abs(tune_step-shifts)) < .01 and min(overlap) > .99:
                                integer_wraps.append(dict(label=label,delta=float(trial),
                                    raw_tunes=[float(candidate.qx),float(candidate.qy)],
                                    integer_shifts=shifts.tolist(),mode_subspace_overlap=overlap))
                                candidate._data['qx'] = candidate.qx-shifts[0]
                                candidate._data['qy'] = candidate.qy-shifts[1]
                                tune_step -= shifts
'''
assert source.count(needle)==1
exec(source.replace(needle,addition+needle),module.__dict__)
module.main()
path=module.OUTPUT_DIR/'summary.json'
summary=json.loads(path.read_text())
summary['integer_phase_wraps']=module.integer_wraps
summary['tune_convention']='Integer-unwrapped along delta; each wrap requires <0.01 fractional tune change and >99% same-mode subspace overlap.'
path.write_text(json.dumps(summary,indent=2)+'\n')
print('Integer phase wraps:',json.dumps(module.integer_wraps),flush=True)
