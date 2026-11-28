"""Repeat large-beta correction from the orbit-cleaned machine using BPM phases.

Normal optics uses phase advances, tunes and BPM dispersion. True beta/alpha
and IP Dx are diagnostic only. Other correction ingredients are unchanged.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import xtrack as xt
from corr_second_order_chrom import disable_arc_octupole_correction
import corr_optics
from correction_workflow import FCCeeCorrection, prepare_reference, DEFAULT_STEPS_R_MATRIX
from correction_from_threading import correct_from_threading

HERE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'analysis/desqueeze/fccee_z_lcc_orbit_cleaned.json')
    parser.add_argument('--output',type=Path,default=HERE/'analysis/desqueeze/corrected_phase')
    parser.add_argument('--max-iterations',type=int,default=40)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    log_file=(args.output/'progress.log').open('w',buffering=1)
    def log(*parts):
        print(*parts,flush=True)
        print(*parts,file=log_file,flush=True)
    line=xt.load(args.input)
    disable_arc_octupole_correction(line)
    line.configure_radiation(model=None)
    line.twiss_default['steps_R_matrix']=DEFAULT_STEPS_R_MATRIX.copy()
    circuits=line.metadata['correction_knobs']
    knobs=circuits['orbit']['x']['knobs']+circuits['orbit']['y']['knobs']
    for name in ('optics','coupling','tunes','chromaticity'):
        knobs+=circuits[name]['knobs']
    saved={name:float(line[name]) for name in knobs+['on_errors','on_nonlinear']}
    try:
        reference=prepare_reference(line)
        correction=FCCeeCorrection(line,reference_twiss=reference,optics_observables='phase',
            precompute_orbit_svd=False,log=log)
    finally:
        line.set(saved)
    correction.last_accepted_twiss=correction.twiss(
        co_guess=line.metadata['orbit_guesses'][line.element_names[0]],chrom=True)
    before=correction.compute_metrics(correction.last_accepted_twiss)
    success=correct_from_threading(correction,max_iterations=args.max_iterations,orbit_penalty=10.)
    report=save_result(line,correction,args,before,success)
    log('Phase-based correction goals met:',success,'Original optics goal (diagnostic):',report['original_optics_goal_diagnostic'])
    return line,correction


def save_result(line,correction,args,before,success):
    tw=correction.last_accepted_twiss
    report=dict(success=success,failure_reason=correction.failure_reason,
        optics_observables='phase',on_errors=float(line['on_errors']),on_nonlinear=float(line['on_nonlinear']),
        before=before,after=correction.compute_metrics(tw),
        goals={name:bool(opt.goal(tw)) for name,opt in vars(correction.optimizers).items()},
        original_optics_goal_diagnostic=bool(corr_optics.goal(correction.optimizers.optics,tw)),
        phase_settings=vars(correction.optimizers.optics.settings),
        iterations=correction.fixed_strength_iterations)
    line.metadata['phase_correction']=report
    line.metadata['orbit_guesses']={name:{key:float(tw[key,name]) for key in ('x','px','y','py','zeta','delta')}
        for name in dict.fromkeys([line.element_names[0],'ipd','septum'])}
    line.twiss_default['co_guess']=line.metadata['orbit_guesses'][line.element_names[0]].copy()
    line.to_json(args.output/('machine.json' if success else 'partial.json'),indent=None)
    (args.output/'report.json').write_text(json.dumps(report,indent=2,default=lambda x:x.tolist())+'\n')
    return report

if __name__=='__main__':
    line,correction=main()
