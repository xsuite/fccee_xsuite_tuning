"""Thread the prepared machine and commission it through the beta squeeze.

Edit constants and run with Python or IPython's %run. Models and correction
objects remain available in the script namespace. Chromaticity is unchecked.
Use START_FROM and INPUT to restart at orbit cleanup or an accepted beta point.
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
from corr_orbit import OrbitMeasurement
from corr_threading import thread_trajectory, close_trajectory
from commissioning_io import save_threading
from orbit_cleanup import DEFAULT_ORBIT_CLEANUP_SETTINGS
from commissioning_workflow import CommissioningWorkflow
from optics_scan import OpticsScan


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'prepared.json'
START_FROM = 'threading'  # 'threading', 'orbit_cleanup', or 'squeeze'
OUTPUT_DIR = HERE / 'experiments' / 'commissioning'
OPTICS_DIR = HERE / 'large_beta_optics' / 'optics'
SHOW_PLOTS = True

# Threading and turn-boundary settings.
SECTION_LENGTH = 2000.
BPM_TOL = 50e-6
THREADING_MAX_ITERATIONS = 5
THREADING_MAX_BACKTRACKS = 4
BOUNDARY_WINDOW = 2000.
BOUNDARY_MAX_ITERATIONS = 30
BOUNDARY_MAX_BACKTRACKS = 10
BOUNDARY_RCOND = 1e-10

# Orbit, coupling, optics and tune correction settings.
COUPLING_SETTINGS = copy(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS)
COUPLING_SETTINGS.dispersion_weight = 10.  # m^-1
COUPLING_SETTINGS.c_minus_tol = 0.003
COUPLING_SETTINGS.dispersion_rms_tol = 0.003
ORBIT_SETTINGS = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS)
DEFAULT_ORBIT_WEIGHT = 1e-3
COUPLING_GAINS = tuple(2.**-i for i in range(1, 10))
RESCALE_TUNES = True
IP_NAMES = ('ipa', 'ipd', 'ipg', 'ipj')
PHASE_NOISE_STD = 1e-4  # turns per BPM pair and plane
PHASE_NOISE_SEED = 12346
OPTICS_SETTINGS = SimpleNamespace(
    phase_scale=1e-4, dispersion_weight=3e3, tune_tol=1e-5,
    ir_phase_weight=5., ir_half_length=500., rcond=1e-5, max_trim_change=0.5,
    phase_rms_tol=3e-4, phase_max_tol=1e-2, horizontal_dispersion_rms_tol=1e-3)
INITIAL_MAX_ITERATIONS = 40
MAX_ITERATIONS = 10
INITIAL_REDUCTION = .30
MAX_REDUCTION = .50
MIN_REDUCTION = .01
OPTICS_GAINS = tuple(2.**-i for i in range(9))
TUNE_GAINS = OPTICS_GAINS
ALTERNATE_TUNES = True
NOISE_MARGIN_SIGMA = 3.
TUNE_SETTINGS = SimpleNamespace(tune_tol=1e-5)
TUNE_SCAN_STEP = .05


# Load the input machine once.
started = perf_counter()
assert START_FROM in ('threading', 'orbit_cleanup', 'squeeze')
line = xt.load(INPUT)
line.build_tracker()
threading_dir = OUTPUT_DIR / 'threading'

if START_FROM == 'threading':
    # Compute clean reference optics, then restore the machine.
    switches = {name: float(line[name]) for name in ('on_errors', 'on_orbit_corr')}
    line.set(dict.fromkeys(switches, 0.))
    reference = line.twiss4d(chrom=False)
    line.set(switches)

    # Thread the ring in local sections.
    threading_started = perf_counter()
    local = thread_trajectory(
        line, reference, section_length=SECTION_LENGTH, bpm_tol=BPM_TOL,
        max_iterations=THREADING_MAX_ITERATIONS, max_backtracks=THREADING_MAX_BACKTRACKS)

    # Correct the turn boundary.
    closure = close_trajectory(
        line, reference, window_length=BOUNDARY_WINDOW, bpm_tol=BPM_TOL,
        max_iterations=BOUNDARY_MAX_ITERATIONS, max_backtracks=BOUNDARY_MAX_BACKTRACKS,
        rcond=BOUNDARY_RCOND, enable_apertures=True)
    threading_seconds = perf_counter() - threading_started

    # Save the threading checkpoint before checking the closed orbit.
    save_threading(line, reference, local, closure, threading_dir)

    # Check the closed orbit and save its starting guess.
    orbit_twiss = line.twiss4d(only_orbit=True, chrom=False)
    orbit_twiss.particle_on_co.to_json(threading_dir / 'orbit_guess.json')
    orbit_guess = orbit_twiss.particle_on_co
    print(f'Threading and turn boundary: {threading_seconds:.1f} s', flush=True)
else:
    # Reuse the closed-orbit guess saved alongside the input checkpoint.
    orbit_guess_file = INPUT.parent / 'orbit_guess.json'
    orbit_guess = (xt.Particles.from_dict(json.loads(orbit_guess_file.read_text()))
                   if orbit_guess_file.exists() else None)

# Select the initial beta and, when resuming, restore the phase-noise stream.
resume = START_FROM == 'squeeze'
metadata = line.metadata['commissioning']
checkpoint = line.metadata.get('squeeze', {}) if resume else {}
phase_rng = np.random.default_rng(PHASE_NOISE_SEED)
if resume and 'phase_rng_state' in metadata:
    phase_rng.bit_generator.state = metadata['phase_rng_state']
optics_scan = OpticsScan(OPTICS_DIR)
optics_file = Path(metadata['optics_file']).name
beta_star_scale = checkpoint.get('beta_factor',
    float(optics_scan.beta_star_scales[optics_scan.files.index(optics_file)]))
orbit_corrector_strength_weight = (
    checkpoint.get('orbit_corrector_strength_weight', metadata.get('orbit_recovery_weight'))
    if resume else None)
if orbit_corrector_strength_weight is None:
    orbit_corrector_strength_weight = DEFAULT_ORBIT_WEIGHT
orbit_measurement = OrbitMeasurement(line)

# Configure correction at each optics point and the adaptive beta steps.
model_settings = dict(orbit_settings=ORBIT_SETTINGS, coupling_settings=COUPLING_SETTINGS,
    optics_settings=OPTICS_SETTINGS, tune_settings=TUNE_SETTINGS,
    interaction_points=IP_NAMES, noise_std=PHASE_NOISE_STD)
correction_settings = dict(orbit_corrector_strength_weight=orbit_corrector_strength_weight,
    coupling_gains=COUPLING_GAINS, optics_gains=OPTICS_GAINS, tune_gains=TUNE_GAINS,
    noise_margin_sigma=NOISE_MARGIN_SIGMA, alternate_tunes=ALTERNATE_TUNES,
    rescale_tunes=RESCALE_TUNES)
workflow = CommissioningWorkflow(line, optics_scan=optics_scan,
    orbit_measurement=orbit_measurement, phase_rng=phase_rng,
    model_settings=model_settings, correction_settings=correction_settings, output_dir=OUTPUT_DIR,
    initial_max_iterations=MAX_ITERATIONS if resume else INITIAL_MAX_ITERATIONS,
    max_iterations=MAX_ITERATIONS,
    tune_scan_step=TUNE_SCAN_STEP, initial_reduction=INITIAL_REDUCTION,
    max_reduction=MAX_REDUCTION, min_reduction=MIN_REDUCTION)

# Clean the orbit, correct the starting optics, then squeeze to nominal.
result = workflow.run(beta_star_scale=beta_star_scale, co_guess=orbit_guess, resume=resume,
                      next_log_beta_step=checkpoint.get('next_log_step'))
twiss, report = result.twiss, result.report
models, correction = workflow.models, workflow.correction
print(f'Commissioning {report["status"]}: beta* scale {result.beta_star_scale:g}', flush=True)
print('Report:', OUTPUT_DIR / 'summary.json', flush=True)
print(f'101 total including loading/saving: {perf_counter()-started:.1f} s', flush=True)
if SHOW_PLOTS:
    plt.show()
else:
    plt.close('all')
