"""Correct initial high-beta coupling and vertical dispersion after orbit cleanup.

Edit the constants below and run with Python or IPython's %run. Machine,
optimizers, initial/final Twiss and result remain in the script namespace.
"""

from copy import copy
import json
from pathlib import Path
from time import perf_counter

import xtrack as xt

import corr_coupling
from corr_orbit import OrbitMeasurement
from commissioning_io import save_initial_coupling
from commissioning_workflow import CouplingOrbitCorrection
from orbit_cleanup import DEFAULT_ORBIT_CLEANUP_SETTINGS, OrbitCleanup


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'orbit_cleanup' / 'orbit_cleaned.json'
OUTPUT_DIR = HERE / 'experiments' / 'commissioning' / 'coupling'
COUPLING_SETTINGS = copy(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS)
COUPLING_SETTINGS.dispersion_weight = 10.  # m^-1
COUPLING_SETTINGS.c_minus_tol = 0.003
COUPLING_SETTINGS.dispersion_rms_tol = 0.003
ORBIT_SETTINGS = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS)
DEFAULT_ORBIT_WEIGHT = 1e-3
MAX_ITERATIONS = 10
GAINS = tuple(2.**-i for i in range(1, 10))
RESCALE_TUNES = True


started = perf_counter()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
line = xt.load(INPUT)
line.build_tracker()
stage = 'model_preparation'
try:
    circuits = line.metadata['correction_knobs']
    switches = {name: float(line[name]) for key, name in circuits['switches'].items()
                if key != 'nonlinear'}
    try:
        line.set(dict.fromkeys(switches, 0.))
        reference = line.twiss4d(chrom=False)
        bpm_names = list(dict.fromkeys(circuits['orbit']['x']['monitors']
                                      + circuits['orbit']['y']['monitors']))
        coupling = corr_coupling.build_coupling_corr_optimizer(
            line=line, reference=reference, observation_names=bpm_names,
            settings=COUPLING_SETTINGS)
    finally:
        line.set(switches)

    metadata = line.metadata.get('commissioning', {})
    weight = metadata.get('orbit_recovery_weight')
    if weight is None:
        weight = metadata.get('orbit_cleanup_weight')
    # Older 101 checkpoints stored the selected weight only in this report.
    summary_file = INPUT.parent / 'summary.json'
    if weight is None and summary_file.exists():
        summary = json.loads(summary_file.read_text())
        weight = summary.get('selected_state', {}).get('corrector_strength_weight')
    if weight is None:
        weight = DEFAULT_ORBIT_WEIGHT

    stage = 'entry_twiss'
    guess_file = INPUT.parent / 'orbit_guess.json'
    guess = (xt.Particles.from_dict(json.loads(guess_file.read_text()))
             if guess_file.exists() else None)
    initial_twiss = line.twiss4d(chrom=False, co_guess=guess)
    measurement = OrbitMeasurement(line)
    orbit_cleanup = OrbitCleanup(
        line=line, reference=reference, measurement=measurement,
        orbit=measurement.from_twiss(initial_twiss), settings=ORBIT_SETTINGS,
        log=lambda *args: None)

    correction = CouplingOrbitCorrection(
        line=line, coupling=coupling, orbit_cleanup=orbit_cleanup,
        corrector_strength_weight=weight)
    stage = 'initial_coupling'
    correction_started = perf_counter()
    result = correction.correct_coupling(
        twiss=initial_twiss, max_iterations=MAX_ITERATIONS, gains=GAINS,
        c_minus_tol=COUPLING_SETTINGS.c_minus_tol, rescale_tunes=RESCALE_TUNES)
    twiss = correction.twiss
    report = correction.report
    result.report.update(source=str(INPUT), coupling_settings=vars(COUPLING_SETTINGS),
        orbit_settings=vars(ORBIT_SETTINGS), max_iterations=MAX_ITERATIONS, gains=list(GAINS),
        rescale_tunes=RESCALE_TUNES, correction_seconds=perf_counter()-correction_started)
    stage = 'save_coupling'
    save_initial_coupling(line, reference, coupling, result, OUTPUT_DIR)
except (Exception, KeyboardInterrupt) as error:
    line.to_json(OUTPUT_DIR / 'partial.json')
    report = dict(status='failed', stage=stage, error=repr(error), source=str(INPUT))
    (OUTPUT_DIR / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    raise
print(f'102 total including loading/saving: {perf_counter()-started:.1f} s', flush=True)
