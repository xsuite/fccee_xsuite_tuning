"""Full threading test: second-turn BPM correction followed by independent CO diagnostics."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import sys
from time import perf_counter
import numpy as np
import xtrack as xt
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from commissioning import thread_machine
SOURCE=ROOT/'analysis/desqueeze/fccee_z_lcc_desqueezed_errors.json'
if (OUT/'result.json').exists():
    raise RuntimeError('Preserve previous test; choose another output folder')
start=perf_counter()
report=dict(status='running',started=datetime.now(ZoneInfo('Europe/Zurich')).isoformat(),
            source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
def save():
    report['elapsed_seconds']=perf_counter()-start
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
save()
try:
    line=xt.load(SOURCE)
    assert line['on_errors']==line['on_nonlinear']==line['on_error_field_k3']==1.
    assert line.metadata['tuning_errors']['systematic_sign_convention']=='aperture_parity_v1'
    error_metadata=json.dumps(line.metadata['tuning_errors'],sort_keys=True)
    tw=thread_machine(line,OUT)
    assert line['on_errors']==line['on_nonlinear']==line['on_error_field_k3']==1.
    assert json.dumps(line.metadata['tuning_errors'],sort_keys=True)==error_metadata
    report['closure']=line.metadata['trajectory_closure']
    report['tunes']=[float(tw.qx),float(tw.qy)]
    particle=tw.particle_on_co.copy()
    coordinates=['x','px','y','py']
    initial={key:float(getattr(particle,key)[0]) for key in coordinates}
    with xt.line._preserve_track_flags(line):
        line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK=True
        line.track(particle,num_turns=1)
    report['closed_orbit_one_turn_residual']={key:float(getattr(particle,key)[0])-initial[key] for key in coordinates}
    report['closed_orbit_tracking_alive']=bool(particle.state[0]>0)
    report['status']='complete'
    print('RESULT',json.dumps(report,indent=2),flush=True)
except BaseException as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}')
    raise
finally:
    save()
