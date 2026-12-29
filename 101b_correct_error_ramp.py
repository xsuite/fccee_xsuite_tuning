"""Prepare and correct the machine by ramping errors at nominal beta star.

Edit constants and run with Python or IPython's %run. The shared correction
engine uses the same observables and targets as 101, with readout noise off.
Q' stays off during the ramp and is corrected during final coupling polishing.
"""

import logging
from pathlib import Path
from time import perf_counter

from fccee_tuning.commissioning.commissioning_settings import (
    make_commissioning_settings, make_measurement_rngs)
from fccee_tuning.machine.machine_preparation import prepare_machine
from fccee_tuning.commissioning.error_ramp_workflow import ErrorRampWorkflow
from fccee_tuning.machine.optics import COMMISSIONING_START, OpticsScan
from fccee_tuning.progress_log import start_progress_log


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'large_beta_optics' / 'optics' / 'fccee_z_lcc_nominal.json'
SEED = 12345
START = COMMISSIONING_START
OPTICS_DIR = HERE / 'large_beta_optics' / 'optics'
OUTPUT_DIR = HERE / 'experiments' / 'error_ramp'
INITIAL_INCREMENT = .0125
MIN_INCREMENT = 1e-5
MAX_INCREMENT = .10
LOG_LEVEL = logging.INFO
logging.basicConfig(level=LOG_LEVEL, format='%(asctime)s %(name)s: %(message)s', datefmt='%H:%M:%S')
logging.getLogger('xdeps').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# Share the squeeze targets and feedback settings. Keep BPM alignment errors.
settings = make_commissioning_settings()
settings.orbit.noise_std = 0.
settings.coupling.rdt_noise_std = 0.
settings.optics.phase_noise_std = 0.
measurement_rngs = make_measurement_rngs(settings)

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
