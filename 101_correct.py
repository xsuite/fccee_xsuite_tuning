"""Prepare the machine, thread it, and commission it through the beta squeeze.

Edit constants and run with Python or IPython's %run. Models and correction
objects remain available in the script namespace. Run 100b_prepare_responses.py
once before using this script. Q' is corrected during squeezing and final refinement.
"""

import logging
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from commissioning_run import CommissioningRunConfig, run_commissioning
from machine_preparation import prepare_machine
from corr_threading import thread_trajectory, close_trajectory
from commissioning_settings import make_commissioning_settings
from response_cache import OpticsResponseCache
from commissioning_workflow import CommissioningWorkflow
from optics_scan import OpticsScan
from progress_log import start_progress_log
from corr_ip import IPSettings, plan_ip_correction, run_ip_correction
from post_correction_checks import CheckSettings, plan_checks, run_checks


HERE = Path(__file__).resolve().parent
REFERENCE_DIR = HERE / 'experiments' / 'minimal_reference'
INPUT = REFERENCE_DIR / 'optics' / 'fccee_z_lcc_nominal.json'
SEED = 132504
START = 'septum.p'
OPTICS_DIR = REFERENCE_DIR / 'optics'
RESPONSE_DIR = REFERENCE_DIR / 'global_responses'
OUTPUT_DIR = HERE / 'experiments' / f'commissioning_{SEED}'
RUN_IP_CORRECTION = True
# Optional normal-quadrupole stage after IP/chromatic correction. Prepare with 100d.
# Keep opt-in until validation across more error seeds is complete.
RUN_OFF_MOMENTUM_OPTICS = False
from corr_off_momentum_optics import NormalOpticsSettings
normal_optics_settings = NormalOpticsSettings(response_workers=3)
ip_settings = IPSettings(waist_alpha_tolerance=.03, c_minus_tolerance=5e-4,
                         cached_restart=True, restart_max_iterations=3)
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
    run_off_momentum_optics=RUN_OFF_MOMENTUM_OPTICS,
    section_length=SECTION_LENGTH, bpm_tol=BPM_TOL,
    threading_max_iterations=THREADING_MAX_ITERATIONS,
    threading_max_backtracks=THREADING_MAX_BACKTRACKS,
    boundary_window=BOUNDARY_WINDOW, boundary_max_iterations=BOUNDARY_MAX_ITERATIONS,
    boundary_max_backtracks=BOUNDARY_MAX_BACKTRACKS, boundary_rcond=BOUNDARY_RCOND),
    settings=settings, ip_settings=ip_settings, check_settings=check_settings,
    normal_optics_settings=normal_optics_settings)
# Keep line, workflow, report and the other intermediate objects available in IPython.
globals().update(vars(state))
