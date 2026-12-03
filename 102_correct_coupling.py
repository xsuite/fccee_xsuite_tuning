"""Commission the threaded machine through the beta squeeze, without chromaticity.

Edit constants and run with Python or IPython's %run. Models and correction
objects remain accessible through workflow.models and workflow.correction.
"""

from copy import copy
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt

import corr_coupling
from corr_orbit import OrbitMeasurement
from orbit_cleanup import DEFAULT_ORBIT_CLEANUP_SETTINGS
from commissioning_workflow import CommissioningWorkflow
from optics_scan import OpticsScan


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'threading' / 'threaded.json'
OUTPUT_DIR = HERE / 'experiments' / 'commissioning'
OPTICS_DIR = HERE / 'large_beta_optics' / 'optics'
SHOW_PLOTS = True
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


# Load the threaded machine and its closed-orbit guess.
line = xt.load(INPUT)
line.build_tracker()
guess_file = INPUT.parent / 'orbit_guess.json'
guess = (xt.Particles.from_dict(json.loads(guess_file.read_text()))
         if guess_file.exists() else None)
measurement = OrbitMeasurement(line)
rng = np.random.default_rng(PHASE_NOISE_SEED)
scan = OpticsScan(OPTICS_DIR)
optics_file = Path(line.metadata['commissioning']['optics_file']).name
beta_factor = float(scan.factors[scan.files.index(optics_file)])

# Configure correction at each optics point and the adaptive beta steps.
model_settings = dict(orbit_settings=ORBIT_SETTINGS, coupling_settings=COUPLING_SETTINGS,
    optics_settings=OPTICS_SETTINGS, tune_settings=TUNE_SETTINGS,
    interaction_points=IP_NAMES, noise_std=PHASE_NOISE_STD)
correction_settings = dict(orbit_corrector_strength_weight=DEFAULT_ORBIT_WEIGHT,
    coupling_gains=COUPLING_GAINS, optics_gains=OPTICS_GAINS, tune_gains=TUNE_GAINS,
    noise_margin_sigma=NOISE_MARGIN_SIGMA, alternate_tunes=ALTERNATE_TUNES,
    rescale_tunes=RESCALE_TUNES)
workflow = CommissioningWorkflow(line, scan=scan, measurement=measurement, rng=rng,
    model_settings=model_settings, correction_settings=correction_settings, output_dir=OUTPUT_DIR,
    initial_max_iterations=INITIAL_MAX_ITERATIONS, max_iterations=MAX_ITERATIONS,
    tune_scan_step=TUNE_SCAN_STEP, initial_reduction=INITIAL_REDUCTION,
    max_reduction=MAX_REDUCTION, min_reduction=MIN_REDUCTION)

# Clean the orbit, correct the starting optics, then squeeze to nominal.
result = workflow.run(beta_factor=beta_factor, co_guess=guess)
twiss, report = result.twiss, result.report
models, correction = workflow.models, workflow.correction
print(f'Commissioning {report["status"]}: beta factor {result.beta_factor:g}', flush=True)
print('Report:', OUTPUT_DIR / 'summary.json', flush=True)
if SHOW_PLOTS:
    plt.show()
else:
    plt.close('all')
