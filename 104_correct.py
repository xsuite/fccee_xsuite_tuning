"""Try the 002 correction ingredients from the cleaned, desqueezed machine.

Build responses on the clean desqueezed reference, restore the saved corrected
orbit, and refine at full errors/nonlinear strength without running the ramp.
Keep the correction object available for interactive experiments.
"""

import json
from copy import copy
from pathlib import Path

import numpy as np
import xtrack as xt

from correction_workflow import FCCeeCorrection, prepare_reference, DEFAULT_STEPS_R_MATRIX
from corr_optics import DEFAULT_OPTICS_CORR_SETTINGS
from corr_orbit import DEFAULT_ORBIT_CORR_SETTINGS
from corr_coupling import DEFAULT_COUPLING_CORR_SETTINGS
from corr_tune import DEFAULT_TUNE_CORR_SETTINGS
from corr_chromaticity import DEFAULT_CHROMATICITY_CORR_SETTINGS
from corr_second_order_chrom import DEFAULT_SECOND_ORDER_CHROM_SETTINGS
from correction_from_threading import correct_from_threading


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'analysis' / 'desqueeze' / 'fccee_z_lcc_orbit_cleaned.json'
OUTPUT_DIR = HERE / 'analysis' / 'desqueeze' / 'corrected'
MAX_ITERATIONS = 40
ORBIT_PENALTY = 10.
STEPS_R_MATRIX = DEFAULT_STEPS_R_MATRIX.copy()
optimizer_settings = dict(
    orbit=copy(DEFAULT_ORBIT_CORR_SETTINGS),
    optics=copy(DEFAULT_OPTICS_CORR_SETTINGS),
    coupling=copy(DEFAULT_COUPLING_CORR_SETTINGS),
    tunes=copy(DEFAULT_TUNE_CORR_SETTINGS),
    chromaticity=copy(DEFAULT_CHROMATICITY_CORR_SETTINGS),
    second_order_chrom=copy(DEFAULT_SECOND_ORDER_CHROM_SETTINGS),
)

line = xt.load(INPUT)
line.configure_radiation(model=None)
line.twiss_default['steps_R_matrix'] = STEPS_R_MATRIX.copy()
circuits = line.metadata['correction_knobs']
knobs = circuits['orbit']['x']['knobs'] + circuits['orbit']['y']['knobs']
for circuit in ('optics', 'coupling', 'tunes', 'chromaticity', 'second_order_chrom'):
    knobs += circuits[circuit]['knobs']
saved_controls = {name: float(line[name]) for name in knobs + ['on_errors', 'on_nonlinear']}
saved_guess = line.metadata['orbit_guesses'][line.element_names[0]].copy()
assert saved_controls['on_errors'] == saved_controls['on_nonlinear'] == 1.

# Preparation is computational only; correction starts from the saved machine.
try:
    reference_twiss = prepare_reference(
        line, method='4d', delta_chrom=optimizer_settings['second_order_chrom'].delta_chrom,
        steps_R_matrix=STEPS_R_MATRIX)
    correction = FCCeeCorrection(
        line, reference_twiss=reference_twiss, method='4d',
        final_max_iterations=MAX_ITERATIONS, optimizer_settings=optimizer_settings,
        steps_R_matrix=STEPS_R_MATRIX)
finally:
    line.set(saved_controls)
correction.last_accepted_twiss = correction.twiss(co_guess=saved_guess)
tw_before = correction.last_accepted_twiss
metrics_before = correction.compute_metrics(tw_before)


def save_result(success):
    tw = correction.last_accepted_twiss
    assert line['on_errors'] == line['on_nonlinear'] == 1.
    report = dict(success=bool(success), failure_reason=correction.failure_reason,
                  on_errors=float(line['on_errors']),
                  on_nonlinear=float(line['on_nonlinear']),
                  orbit_penalty=ORBIT_PENALTY,
                  before=metrics_before, after=correction.compute_metrics(tw),
                  goals={name: bool(opt.goal(tw))
                         for name, opt in vars(correction.optimizers).items()})
    report['max_orbit_kicks'] = {
        plane: float(np.max(np.abs(line.get(circuits['orbit'][plane]['knobs']))))
        for plane in 'xy'}
    line.metadata['correction_from_threading'] = report
    line.metadata['orbit_guesses'] = {
        name: {key: float(tw[key, name]) for key in ('x', 'px', 'y', 'py', 'zeta', 'delta')}
        for name in dict.fromkeys([line.element_names[0], 'ipd', 'septum'])}
    line.twiss_default['co_guess'] = line.metadata['orbit_guesses'][line.element_names[0]].copy()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / ('machine.json' if success else 'partial.json')
    line.to_json(output, indent=None)
    (OUTPUT_DIR / 'report.json').write_text(json.dumps(
        report, indent=2, default=lambda value: value.tolist()) + '\n')
    correction.log(f'Saved {output}')
    return report


success = correct_from_threading(
    correction, max_iterations=MAX_ITERATIONS, orbit_penalty=ORBIT_PENALTY)
report = save_result(success)
correction.log('All correction goals met:', success)
