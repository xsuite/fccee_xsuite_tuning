"""Clean the orbit, then correct coupling and optics with inner orbit/tune correction.

Edit the constants and run with Python or IPython's %run. Prepare the global
orbit/coupling/phase-optics/tune responses and SVDs once, before correction.
"""

from copy import copy
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt

import corr_coupling
import corr_optics
import corr_tune
from corr_orbit import OrbitMeasurement
from commissioning_io import save_orbit_cleanup, save_initial_coupling, save_combined_correction
from orbit_cleanup import DEFAULT_ORBIT_CLEANUP_SETTINGS
from commissioning_workflow import prepare_models, CommissioningCorrection


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'threading' / 'threaded.json'
OUTPUT_DIR = HERE / 'experiments' / 'commissioning'
SHOW_PLOTS = True
COUPLING_SETTINGS = copy(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS)
COUPLING_SETTINGS.dispersion_weight = 10.  # m^-1
COUPLING_SETTINGS.c_minus_tol = 0.003
COUPLING_SETTINGS.dispersion_rms_tol = 0.003
ORBIT_SETTINGS = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS)
DEFAULT_ORBIT_WEIGHT = 1e-3
MAX_ITERATIONS = 10
GAINS = tuple(2.**-i for i in range(1, 10))
RESCALE_TUNES = True
IP_NAMES = ('ipa', 'ipd', 'ipg', 'ipj')
PHASE_NOISE_STD = 1e-4  # turns per BPM pair and plane
PHASE_NOISE_SEED = 12346
OPTICS_SETTINGS = SimpleNamespace(
    phase_scale=1e-4, dispersion_weight=3e3, tune_tol=1e-5,
    ir_phase_weight=5., ir_half_length=500., rcond=1e-5, max_trim_change=0.5,
    phase_rms_tol=3e-4, phase_max_tol=1e-2, horizontal_dispersion_rms_tol=1e-3)
MAX_OUTER_ITERATIONS = 40
OPTICS_GAINS = tuple(2.**-i for i in range(9))
TUNE_GAINS = OPTICS_GAINS
ALTERNATE_TUNES = True
NOISE_MARGIN_SIGMA = 3.
TUNE_SETTINGS = SimpleNamespace(tune_tol=1e-5)


# Load the threaded machine.
started = perf_counter()
cleanup_dir = OUTPUT_DIR / 'orbit_cleanup'
coupling_dir = OUTPUT_DIR / 'coupling'
correction_dir = OUTPUT_DIR / 'correction'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
line = xt.load(INPUT)
line.build_tracker()

# Measure the initial closed orbit.
guess_file = INPUT.parent / 'orbit_guess.json'
guess = (xt.Particles.from_dict(json.loads(guess_file.read_text()))
         if guess_file.exists() else None)
measurement = OrbitMeasurement(line)
initial_orbit = measurement.run(co_guess=guess)

# Prepare the orbit, coupling and phase-optics models.
preparation_started = perf_counter()
models = prepare_models(line, measurement=measurement, orbit=initial_orbit,
    orbit_settings=ORBIT_SETTINGS, coupling_settings=COUPLING_SETTINGS,
    optics_settings=OPTICS_SETTINGS, tune_settings=TUNE_SETTINGS,
    interaction_points=IP_NAMES, noise_std=PHASE_NOISE_STD, rng=np.random.default_rng(PHASE_NOISE_SEED))
reference, orbit_cleanup = models.reference, models.orbit_cleanup
coupling, optics, tunes = models.coupling, models.optics, models.tunes
phase_measurement = models.phase_measurement
orbit_svds, coupling_svd = models.orbit_svds, models.coupling_svd
optics_svd, tune_svd = models.optics_svd, models.tune_svd
preparation_seconds = perf_counter() - preparation_started

# Clean the orbit and select the corrector-strength weight.
cleanup_started = perf_counter()
cleanup = orbit_cleanup.run()
cleanup_seconds = perf_counter() - cleanup_started

if not cleanup.report['ready_for_optics']:
    raise RuntimeError('Orbit cleanup did not reach the BPM bounds')

# Compute full optics and save the orbit-cleaned checkpoint.
initial_twiss = line.twiss4d(chrom=False, co_guess=cleanup.orbit.particle_on_co)
diagnostic = dict(valid=True, qx=float(initial_twiss.qx), qy=float(initial_twiss.qy))
save_orbit_cleanup(line, reference, cleanup, diagnostic, cleanup_dir)

# Correct coupling, reusing the orbit model and selected cleanup weight.
weight = cleanup.report['selected_state']['corrector_strength_weight']
if weight is None:
    weight = DEFAULT_ORBIT_WEIGHT
correction = corr_coupling.CouplingCorrection(
    line=line, coupling_optimizer=coupling, orbit_correction=orbit_cleanup)
correction_started = perf_counter()
result = correction.correct(
    twiss=initial_twiss, max_iterations=MAX_ITERATIONS, gains=GAINS,
    alternate_orbit=True, orbit_corrector_strength_weight=weight, alternate_tunes=False,
    c_minus_tol=COUPLING_SETTINGS.c_minus_tol, rescale_tunes=RESCALE_TUNES)
twiss = correction.twiss
report = correction.report
report.update(source=str(INPUT), coupling_settings=vars(COUPLING_SETTINGS),
    orbit_settings=vars(ORBIT_SETTINGS), max_iterations=MAX_ITERATIONS, gains=list(GAINS),
    rescale_tunes=RESCALE_TUNES, correction_seconds=perf_counter()-correction_started)
save_initial_coupling(line, reference, coupling, result, coupling_dir)

# Alternate coupling and optics, each with inner orbit and tune correction.
coupling_result, coupling_report = result, report
if coupling_report['status'] == 'interrupted':
    raise KeyboardInterrupt
if not coupling_report['ready_for_optics'] or coupling_report['status'] == 'failed':
    raise RuntimeError('Initial coupling correction did not leave a usable state')
commissioning = CommissioningCorrection(line, orbit_cleanup=orbit_cleanup,
    coupling_optimizer=coupling, optics_optimizer=optics, tune_optimizer=tunes)
result = commissioning.correct(twiss=twiss, max_iterations=MAX_OUTER_ITERATIONS,
    orbit_corrector_strength_weight=weight, coupling_gains=GAINS, optics_gains=OPTICS_GAINS,
    tune_gains=TUNE_GAINS, noise_margin_sigma=NOISE_MARGIN_SIGMA,
    alternate_tunes=ALTERNATE_TUNES, rescale_tunes=RESCALE_TUNES)
coupling_correction, optics_correction = commissioning.coupling_correction, commissioning.optics_correction
tune_correction = commissioning.tune_correction
coupling_result, optics_result = commissioning.coupling_result, commissioning.optics_result
measured_optics, twiss, report = result.measurement, result.twiss, result.report
history, stage_seconds = report['history'], report['stage_seconds']
status, on_momentum_ready = report['status'], report['on_momentum_ready']
coupling_metrics, optics_metrics = report['coupling'], report['phase_optics']
report.update(source=str(INPUT), coupling_settings=vars(COUPLING_SETTINGS),
    optics_settings=vars(OPTICS_SETTINGS), tune_settings=vars(TUNE_SETTINGS),
    max_outer_iterations=MAX_OUTER_ITERATIONS, coupling_gains=list(GAINS),
    optics_gains=list(OPTICS_GAINS), tune_gains=list(TUNE_GAINS), alternate_tunes=ALTERNATE_TUNES,
    noise_margin_sigma=NOISE_MARGIN_SIGMA, phase_noise_std=PHASE_NOISE_STD, phase_noise_seed=PHASE_NOISE_SEED)

# Save the final combined state and timing summary.
save_combined_correction(line, optics, result, correction_dir)
summary = dict(status=status, on_momentum_ready=on_momentum_ready, ready_for_squeeze=False,
    source=str(INPUT), preparation_seconds=preparation_seconds,
    orbit_cleanup_seconds=cleanup_seconds, initial_coupling_seconds=coupling_report['correction_seconds'],
    combined_seconds=report['correction_seconds'], stage_seconds=stage_seconds,
    cleanup_summary=str(cleanup_dir / 'summary.json'),
    coupling_summary=str(coupling_dir / 'summary.json'),
    correction_summary=str(correction_dir / 'summary.json'),
    outer_iterations=len(history), coupling=coupling_metrics, phase_optics=report['phase_optics'],
    total_seconds=perf_counter()-started)
(OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(f'102 total including loading/saving: {perf_counter()-started:.1f} s', flush=True)
if SHOW_PLOTS:
    plt.show()
else:
    plt.close('all')
