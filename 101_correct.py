"""Commission one machine from threading through radiating IP and chromatic optics.

Edit constants and run with Python or IPython's %run. Models and correction
objects remain available in the script namespace. Prepare the global, IP and
chromatic optics with 100b, 100c and 100d respectively. After a run, line and
twiss describe the retained machine. global_twiss is the pre-IP result.
"""

import logging
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from commissioning_run import CommissioningRunConfig, run_commissioning
from commissioning_radiation import GLOBAL_RESPONSES
from machine_preparation import prepare_machine
from corr_threading import thread_trajectory, close_trajectory
from commissioning_settings import make_commissioning_settings
from response_cache import OpticsResponseCache
from commissioning_workflow import CommissioningWorkflow
from optics_scan import OpticsScan
from progress_log import start_progress_log
from corr_joint_ip import commissioning_ip_settings
from corr_chromatic_optics import ChromaticOpticsSettings
from post_correction_checks import CheckSettings, plan_checks, run_checks


HERE = Path(__file__).resolve().parent
REFERENCE_DIR = HERE / 'experiments' / 'minimal_reference'
INPUT = REFERENCE_DIR / 'optics' / 'fccee_z_lcc_nominal.json'
SEED = 132504
START = 'septum.p'
OPTICS_DIR = REFERENCE_DIR / 'optics'
RESPONSE_DIR = REFERENCE_DIR / GLOBAL_RESPONSES
OUTPUT_DIR = HERE / 'experiments' / f'commissioning_{SEED}'
RUN_IP_CORRECTION = True
# False selects the original sequential IP procedure for comparison.
USE_JOINT_IP = True
# Keep the verified IP machine if the chromatic optics trial fails validation.
RUN_CHROMATIC_OPTICS = True
chromatic_optics_settings = ChromaticOpticsSettings(response_workers=3)
ip_settings = commissioning_ip_settings(joint=USE_JOINT_IP)
RUN_CHECKS = False  # Optional independent post-checks; transmission has its own script.
check_settings = CheckSettings()  # ±1.5% scan and a 50-particle, 500-turn cooling check.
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

# Shared response weights and correction settings; edit commissioning_settings.py.
settings = make_commissioning_settings()

# The campaign runner uses this same callable; numerical correction is shared.
state = run_commissioning(CommissioningRunConfig(
    seed=SEED, reference_dir=REFERENCE_DIR, output_dir=OUTPUT_DIR, start=START,
    input_file=INPUT, optics_dir=OPTICS_DIR, response_dir=RESPONSE_DIR,
    run_ip_correction=RUN_IP_CORRECTION, run_checks=RUN_CHECKS,
    use_joint_ip=USE_JOINT_IP,
    run_chromatic_optics=RUN_IP_CORRECTION and RUN_CHROMATIC_OPTICS,
    section_length=SECTION_LENGTH, bpm_tol=BPM_TOL,
    threading_max_iterations=THREADING_MAX_ITERATIONS,
    threading_max_backtracks=THREADING_MAX_BACKTRACKS,
    boundary_window=BOUNDARY_WINDOW, boundary_max_iterations=BOUNDARY_MAX_ITERATIONS,
    boundary_max_backtracks=BOUNDARY_MAX_BACKTRACKS, boundary_rcond=BOUNDARY_RCOND),
    settings=settings, ip_settings=ip_settings, check_settings=check_settings,
    chromatic_optics_settings=chromatic_optics_settings)
# quality tracks missed targets and tracking readiness separately from the global report.
globals().update(vars(state))
