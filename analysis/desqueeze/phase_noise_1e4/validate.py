import argparse
from functools import partial
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import numpy as np
import xtrack as xt

ROOT=Path('/Users/giadarol/xsuite_packages/fccee_xsuite_tuning')
sys.path.insert(0,str(ROOT))
import corr_phase, corr_optics, corr_coupling, corr_orbit, corr_tune, corr_chromaticity
from correction_workflow import prepare_reference, DEFAULT_STEPS_R_MATRIX
from correction_squeeze import OpticsProgram

parser=argparse.ArgumentParser()
parser.add_argument('folder',type=Path)
parser.add_argument('--position',type=float,required=True)
args=parser.parse_args()
line=xt.load(args.folder/'machine.json')
assert line['on_errors']==line['on_nonlinear']==1.
assert line['on_error_field_k3']==1.
assert line.metadata['tuning_errors']['systematic_sign_convention']=='aperture_parity_v1'
for k in ['dko_arc_f','dko_arc_d','on_arc_octupole_corr']:
    if k in line.vars: assert line[k]==0.,k
clean=xt.load(ROOT/'analysis/desqueeze/fccee_z_lcc_desqueezed_errors.json')
assert line.metadata['tuning_errors']==clean.metadata['tuning_errors']
for knob in line.metadata['tuning_errors']['knobs']:
    assert float(line[knob])==float(clean[knob]),knob
for record in line.metadata['tuning_errors']['magnets'].values():
    if 'b4' in record['field_units']:
        assert all(float(line[name].knl_rel[3])!=0. for name in record['names'])
if args.position:
    offsets=[json.loads((ROOT/f'analysis/desqueeze/squeeze/optics_{i:03d}.json').read_text()) for i in range(100)]
    OpticsProgram(clean,offsets).apply(args.position)
reference=prepare_reference(clean)
tw=line.twiss(method='4d',chrom=True,delta_chrom=2e-4,steps_R_matrix=DEFAULT_STEPS_R_MATRIX.copy())
ip=['ipa','ipd','ipg','ipj']
circuits=line.metadata['correction_knobs']
obs=list(dict.fromkeys(circuits['orbit']['x']['monitors']+ip))
indices=np.sort(reference.rows.indices[circuits['orbit']['x']['monitors']])
optics=NS(reference=reference,dispersion_indices=indices,monitor_indices=indices,
          ip_indices=reference.rows.indices[ip],**vars(corr_phase.DEFAULT_PHASE_CORR_SETTINGS))
optics.phase_measurements=corr_phase.PhaseMeasurements(line, reference, list(reference.name[indices]), optics)
optics.dx_err_rms_tol=optics.horizontal_dispersion_rms_tol
optics.dx_err_ip_tol=optics.horizontal_dispersion_ip_tol
coupling=NS(reference=reference,coupling_indices=reference.rows.indices[obs],
            ip_indices=reference.rows.indices[ip],**vars(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS))
coupling.rdt_rms_tol=coupling.coupling_rms_tol
coupling.rdt_ip_tol=coupling.coupling_ip_tol
coupling.dy_rms_tol=coupling.dispersion_rms_tol
coupling.dy_ip_tol=coupling.dispersion_ip_tol
objects=[('optics',corr_phase,optics),('coupling',corr_coupling,coupling),
         ('tunes',corr_tune,NS(reference=reference,**vars(corr_tune.DEFAULT_TUNE_CORR_SETTINGS))),
         ('chromaticity',corr_chromaticity,NS(ideal_chromaticities=np.array([reference.dqx,reference.dqy]),
          **vars(corr_chromaticity.DEFAULT_CHROMATICITY_CORR_SETTINGS)))]
for p in 'xy':
    names=circuits['orbit'][p]['monitors']
    objects.append(('orbit_'+p,corr_orbit,NS(line=line,plane=p,monitor_names=names,
        monitor_indices=reference.rows.indices[names],alignment_variables=line.metadata['tuning_errors']['bpm_alignment_variables'],
        **vars(corr_orbit.DEFAULT_ORBIT_CORR_SETTINGS))))
metrics,goals={},{}
for name,module,obj in objects:
    obj.compute_metrics=partial(module.compute_metrics,obj)
    metrics.update(obj.compute_metrics(tw))
    goals[name]=bool(module.goal(obj,tw))
result=dict(position=args.position,on_errors=float(line['on_errors']),on_nonlinear=float(line['on_nonlinear']),
            error_metadata_unchanged=True,artificial_octupoles_disabled=True,reloaded=True,
            b4_errors_disabled=False,systematic_sign_convention="aperture_parity_v1",on_error_field_k3=float(line['on_error_field_k3']),
            metrics=metrics,goals=goals,second_order_chromaticity_diagnostic=[float(tw.ddqx/2),float(tw.ddqy/2)],
            max_orbit_kicks={p:float(np.max(np.abs(line.get(circuits['orbit'][p]['knobs'])))) for p in 'xy'},
            ip={i:{key:float(tw[key,i]) for key in ['betx','bety','alfx','alfy','dx','dy']} for i in ip})
# Repeated independent readouts at unchanged machine settings: diagnostics only.
readouts=[]
initial_sample=tw._data.get('_phase_advance_measurement')
for _ in range(32):
    tw._data.pop('_phase_advance_measurement',None)
    noise=optics.phase_measurements.errors(tw)
    metrics_sample=corr_phase.compute_metrics(optics,tw)
    readouts.append(dict(goal=bool(corr_phase.goal(optics,tw)),
        noise_rms=np.sqrt(np.mean(noise**2,axis=1)),
        phase_rms=metrics_sample['phase_err_rms'],phase_max=metrics_sample['phase_err_max']))
if initial_sample is not None: tw._data['_phase_advance_measurement']=initial_sample
result['independent_phase_readouts']=readouts
result['independent_phase_goal_passes']=sum(row['goal'] for row in readouts)
result['phase_measurements']=dict(rms=optics.phase_measurements.rms,seed=optics.phase_measurements.seed)
(args.folder/'validation.json').write_text(json.dumps(result,indent=2,default=lambda x:x.tolist())+'\n')
print(json.dumps(result,indent=2,default=lambda x:x.tolist()))
assert all(goals.values()),goals
