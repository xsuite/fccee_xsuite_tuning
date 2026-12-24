"""Prepare and correct the machine by ramping errors at nominal beta star.

Edit constants and run with Python or IPython's %run. The shared correction
engine uses the same observables and targets as 101, with readout noise off.
Q' stays off during the ramp and is corrected during final coupling polishing.
"""

from copy import copy
import logging
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from machine_preparation import prepare_machine
import corr_coupling
from orbit_cleanup import DEFAULT_ORBIT_CLEANUP_SETTINGS
from orbit_tune_feedback import FeedbackSettings
from error_ramp_workflow import ErrorRampWorkflow
from optics_scan import OpticsScan
from progress_log import start_progress_log


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'large_beta_optics' / 'optics' / 'fccee_z_lcc_nominal.json'
SEED = 12345
START = 'septum.p'
OPTICS_DIR = HERE / 'large_beta_optics' / 'optics'
OUTPUT_DIR = HERE / 'experiments' / 'error_ramp'
INITIAL_INCREMENT = .0125
MIN_INCREMENT = 1e-5
MAX_INCREMENT = .10
LOG_LEVEL = logging.INFO
logging.basicConfig(level=LOG_LEVEL, format='%(asctime)s %(name)s: %(message)s', datefmt='%H:%M:%S')
logging.getLogger('xdeps').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# Orbit, coupling, optics and tune correction settings.
settings = SimpleNamespace(
    orbit=copy(DEFAULT_ORBIT_CLEANUP_SETTINGS),
    coupling=copy(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS),
    optics=SimpleNamespace(
        phase_scale=1e-4, dispersion_weight=3e3, tune_tol=1e-5,
        ir_phase_weight=5., ir_half_length=500., rcond=1e-5, max_trim_change=0.5,
        phase_rms_tol=3e-4, phase_max_tol=1e-2, horizontal_dispersion_rms_tol=1e-3,
        interaction_points=('ipa', 'ipd', 'ipg', 'ipj'),
        phase_noise_std=0., phase_noise_seed=12346,  # Phase readout noise disabled.
        gains=tuple(2.**-i for i in range(9)), noise_margin_sigma=3.),
    tunes=SimpleNamespace(tune_tol=1e-5, scan_step=.05,
        gains=tuple(2.**-i for i in range(9))),
    alternate_tunes=True, feedback=FeedbackSettings(), max_iterations=10,
    polishing=SimpleNamespace(c_minus_tol=3e-4, max_iterations=40),
    chromaticity=SimpleNamespace(chromaticity_tol=.1, response_step=1e-4,
        delta_chrom=2e-4, rcond=1e-8, gains=tuple(2.**-i for i in range(9))),
    max_orbit_failures=6, max_consecutive_orbit_failures=3)  # Ramp trials only.
settings.orbit.corrector_strength_weight = 1e-3  # Fallback before initial cleanup selects a weight.
settings.orbit.relative_tolerance = 1e-2  # Stop on orbit-objective changes below 1%.
settings.orbit.noise_std = 0.  # Orbit readout noise disabled; BPM offsets/rolls remain.
settings.orbit.noise_seed = 12347
settings.coupling.rdt_noise_std = 0.  # Coupling-RDT readout noise disabled.
settings.coupling.rdt_noise_seed = 12348
settings.coupling.dispersion_weight = 10.  # m^-1
settings.coupling.c_minus_tol = 0.003
settings.coupling.dispersion_rms_tol = 0.003
settings.coupling.gains = tuple(2.**-i for i in range(1, 10))
settings.coupling.rescale_tunes = True


# Keep independent measurement streams throughout the ramp and polishing.
measurement_rngs = SimpleNamespace(
    orbit=np.random.default_rng(settings.orbit.noise_seed),
    coupling=np.random.default_rng(settings.coupling.rdt_noise_seed),
    phase=np.random.default_rng(settings.optics.phase_noise_seed))

# Publish progress for the local viewer, without retaining extra machine snapshots.
progress_log = start_progress_log(OUTPUT_DIR / 'progress.jsonl',
    workflow='error_ramp', settings=settings, input_file=INPUT)

# Prepare the machine and select nominal optics directly.
started = perf_counter()
line = prepare_machine(INPUT, seed=SEED, start=START)
optics_scan = OpticsScan(OPTICS_DIR)
beta_star_scale = 1.
line.set(optics_scan.strengths(beta_star_scale))

# Ramp errors and nonlinear strengths, then polish coupling with Q' enabled.
workflow = ErrorRampWorkflow(line, measurement_rngs=measurement_rngs, settings=settings)
result = workflow.run(initial_increment=INITIAL_INCREMENT,
    min_increment=MIN_INCREMENT, max_increment=MAX_INCREMENT)
twiss, report = result.twiss, result.report
combined_correction = workflow.combined_correction
logger.info('101b total: %.1f s', perf_counter()-started)

# Save the retained machine for independent diagnostics and transmission.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output = OUTPUT_DIR / ('final_machine.json' if report['status'] == 'completed' else 'partial_machine.json')
line.to_json(output)
logger.info('Saved %s (%s)', output, report['status'])
