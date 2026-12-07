"""Thread the prepared machine and commission it through the beta squeeze.

Edit constants and run with Python or IPython's %run. Models and correction
objects remain available in the script namespace. Q' is corrected during squeezing and final refinement.
"""

from copy import copy
import logging
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import xtrack as xt

import corr_coupling
from corr_threading import thread_trajectory, close_trajectory
from orbit_cleanup import DEFAULT_ORBIT_CLEANUP_SETTINGS
from commissioning_workflow import CommissioningWorkflow
from optics_scan import OpticsScan
from progress_log import start_progress_log


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'prepared.json'
OPTICS_DIR = HERE / 'large_beta_optics' / 'optics'
OUTPUT_DIR = HERE / 'experiments' / 'commissioning'
LOG_LEVEL = logging.INFO  # DEBUG also shows individual correction trials.
logging.basicConfig(level=LOG_LEVEL, format='%(asctime)s %(name)s: %(message)s', datefmt='%H:%M:%S')
logging.getLogger('xdeps').setLevel(logging.WARNING)  # Avoid logging every knob assignment.
logger = logging.getLogger(__name__)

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
settings = SimpleNamespace(
    orbit=copy(DEFAULT_ORBIT_CLEANUP_SETTINGS),
    coupling=copy(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS),
    optics=SimpleNamespace(
        phase_scale=1e-4, dispersion_weight=3e3, tune_tol=1e-5,
        ir_phase_weight=5., ir_half_length=500., rcond=1e-5, max_trim_change=0.5,
        phase_rms_tol=3e-4, phase_max_tol=1e-2, horizontal_dispersion_rms_tol=1e-3,
        interaction_points=('ipa', 'ipd', 'ipg', 'ipj'),
        phase_noise_std=1e-4, phase_noise_seed=12346,  # turns per BPM pair and plane
        gains=tuple(2.**-i for i in range(9)), noise_margin_sigma=3.),
    tunes=SimpleNamespace(tune_tol=1e-5, scan_step=.05,
        gains=tuple(2.**-i for i in range(9))),
    alternate_tunes=True, initial_max_iterations=40, max_iterations=10,
    polishing=SimpleNamespace(c_minus_tol=3e-4, max_iterations=40),
    chromaticity=SimpleNamespace(chromaticity_tol=.1, response_step=1e-4,
        delta_chrom=2e-4, rcond=1e-8, gains=tuple(2.**-i for i in range(9))),
    max_orbit_failures=6, max_consecutive_orbit_failures=3,  # Squeeze destinations only.
    initial_reduction=.30, max_reduction=.50, min_reduction=.01)
settings.orbit.corrector_strength_weight = 1e-3  # Fallback before initial cleanup selects a weight.
settings.orbit.relative_tolerance = 1e-2  # Stop on orbit-objective changes below 1%.
settings.orbit.noise_std = 1e-6  # metres RMS per BPM and plane, including threading.
settings.orbit.noise_seed = 12347
settings.coupling.rdt_noise_std = 1.25e-3  # RMS magnitude of each complex on-momentum RDT error.
settings.coupling.rdt_noise_seed = 12348
settings.coupling.dispersion_weight = 10.  # m^-1
settings.coupling.c_minus_tol = 0.003
settings.coupling.dispersion_rms_tol = 0.003
settings.coupling.gains = tuple(2.**-i for i in range(1, 10))
settings.coupling.rescale_tunes = True


# Keep independent measurement streams across threading and all optics points.
measurement_rngs = SimpleNamespace(
    orbit=np.random.default_rng(settings.orbit.noise_seed),
    coupling=np.random.default_rng(settings.coupling.rdt_noise_seed),
    phase=np.random.default_rng(settings.optics.phase_noise_seed))

# Publish progress for the local viewer, without retaining extra machine snapshots.
progress_log = start_progress_log(OUTPUT_DIR / 'progress.jsonl',
    workflow='squeeze', settings=settings, input_file=INPUT)

# Load the prepared machine and start at the largest beta in the optics scan.
started = perf_counter()
line = xt.load(INPUT)
optics_scan = OpticsScan(OPTICS_DIR)
beta_star_scale = float(optics_scan.beta_star_scales.max())
line.set(optics_scan.strengths(beta_star_scale))

# Compute clean reference optics, then restore the machine.
line.set(['on_errors', 'on_orbit_corr'], 0.)
reference_twiss = line.twiss4d(chrom=False)
line.set(['on_errors', 'on_orbit_corr'], 1.)

# Thread the ring in local sections.
threading_result = thread_trajectory(
    line, reference_twiss, section_length=SECTION_LENGTH, bpm_tol=BPM_TOL,
    max_iterations=THREADING_MAX_ITERATIONS, max_backtracks=THREADING_MAX_BACKTRACKS,
    noise_std=settings.orbit.noise_std, rng=measurement_rngs.orbit)

# Correct the turn boundary.
closure_result = close_trajectory(
    line, reference_twiss, window_length=BOUNDARY_WINDOW, bpm_tol=BPM_TOL,
    max_iterations=BOUNDARY_MAX_ITERATIONS, max_backtracks=BOUNDARY_MAX_BACKTRACKS,
    rcond=BOUNDARY_RCOND, enable_apertures=True,
    noise_std=settings.orbit.noise_std, rng=measurement_rngs.orbit)

# Configure correction at each optics point and the adaptive beta steps.
workflow = CommissioningWorkflow(line, optics_scan=optics_scan,
    measurement_rngs=measurement_rngs, settings=settings)

# Clean the orbit, squeeze to nominal, then polish coupling while correcting Q'.
result = workflow.run(beta_star_scale=beta_star_scale, co_guess=None)
twiss, report = result.twiss, result.report
combined_correction = workflow.combined_correction
logger.info('101 total: %.1f s', perf_counter()-started)

# Save the retained machine for the common 110/111 analysis scripts.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output = OUTPUT_DIR / ('final_machine.json' if report['status'] == 'completed' else 'partial_machine.json')
line.to_json(output)
logger.info('Saved %s (%s)', output, report['status'])
