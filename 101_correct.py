"""Commission one machine from threading through radiating IP and chromatic optics.

Edit constants and run with Python or IPython's %run. Models and correction
objects remain available in the script namespace. Prepare the global, IP and
chromatic optics with 100b, 100c and 100d respectively. After a run, line and
twiss describe the retained machine. global_twiss is the pre-IP result.
"""

import logging
from pathlib import Path

from fccee_tuning import CommissioningRunConfig, run_commissioning
from fccee_tuning.machine.optics import COMMISSIONING_START
from fccee_tuning.responses.response_cache import GLOBAL_RESPONSES
from fccee_tuning.commissioning.commissioning_settings import (
    make_commissioning_settings, commissioning_ip_settings)
from fccee_tuning.corrections.corr_chromatic_optics import ChromaticOpticsSettings


HERE = Path(__file__).resolve().parent
REFERENCE_DIR = HERE / 'experiments' / 'minimal_reference'
INPUT = REFERENCE_DIR / 'optics' / 'fccee_z_lcc_nominal.json'
SEED = 132504
START = COMMISSIONING_START
OPTICS_DIR = REFERENCE_DIR / 'optics'
RESPONSE_DIR = REFERENCE_DIR / GLOBAL_RESPONSES
OUTPUT_DIR = HERE / 'experiments' / f'commissioning_{SEED}'
chromatic_optics_settings = ChromaticOpticsSettings(response_workers=3)
ip_settings = commissioning_ip_settings()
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

state = run_commissioning(CommissioningRunConfig(
    seed=SEED, reference_dir=REFERENCE_DIR, output_dir=OUTPUT_DIR, start=START,
    input_file=INPUT, optics_dir=OPTICS_DIR, response_dir=RESPONSE_DIR,
    section_length=SECTION_LENGTH, bpm_tol=BPM_TOL,
    threading_max_iterations=THREADING_MAX_ITERATIONS,
    threading_max_backtracks=THREADING_MAX_BACKTRACKS,
    boundary_window=BOUNDARY_WINDOW, boundary_max_iterations=BOUNDARY_MAX_ITERATIONS,
    boundary_max_backtracks=BOUNDARY_MAX_BACKTRACKS, boundary_rcond=BOUNDARY_RCOND),
    settings=settings, ip_settings=ip_settings,
    chromatic_optics_settings=chromatic_optics_settings)
# quality tracks missed targets and tracking readiness separately from the global report.
globals().update(vars(state))
