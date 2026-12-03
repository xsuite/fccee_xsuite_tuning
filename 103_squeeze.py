"""Resume commissioning from a corrected machine or accepted beta checkpoint.

Edit constants and run with Python or IPython's %run. The accepted checkpoint
can be used as INPUT to resume. No chromaticity or final polishing is performed.
"""

from copy import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xtrack as xt

import corr_coupling
from corr_orbit import OrbitMeasurement
from orbit_cleanup import DEFAULT_ORBIT_CLEANUP_SETTINGS
from commissioning_workflow import CommissioningWorkflow
from optics_scan import OpticsScan


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'checkpoint.json'
OPTICS_DIR = HERE / 'large_beta_optics' / 'optics'
OUTPUT_DIR = HERE / 'experiments' / 'squeeze_no_chroma'
IP_NAMES = ('ipa', 'ipd', 'ipg', 'ipj')
COUPLING_SETTINGS = copy(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS)
COUPLING_SETTINGS.dispersion_weight = 10.
COUPLING_SETTINGS.c_minus_tol = .003
COUPLING_SETTINGS.dispersion_rms_tol = .003
ORBIT_SETTINGS = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS)
OPTICS_SETTINGS = SimpleNamespace(
    phase_scale=1e-4, dispersion_weight=3e3, tune_tol=1e-5,
    ir_phase_weight=5., ir_half_length=500., rcond=1e-5, max_trim_change=.5,
    phase_rms_tol=3e-4, phase_max_tol=1e-2, horizontal_dispersion_rms_tol=1e-3)
TUNE_SETTINGS = SimpleNamespace(tune_tol=1e-5)
PHASE_NOISE_STD = 1e-4
PHASE_NOISE_SEED = 12346
MAX_CORRECTION_ITERATIONS = 10
INITIAL_REDUCTION = .30
MAX_REDUCTION = .50
MIN_REDUCTION = .01
COUPLING_GAINS = tuple(2.**-i for i in range(1, 10))
OPTICS_GAINS = tuple(2.**-i for i in range(9))
TUNE_GAINS = OPTICS_GAINS
NOISE_MARGIN_SIGMA = 3.
DEFAULT_ORBIT_WEIGHT = 1e-3


# Load the on-momentum corrected machine and resume its phase-noise stream.
line = xt.load(INPUT)
line.build_tracker()
metadata = line.metadata['commissioning']
rng = np.random.default_rng(PHASE_NOISE_SEED)
if 'phase_rng_state' in metadata:
    rng.bit_generator.state = metadata['phase_rng_state']
guess_file = INPUT.parent / 'orbit_guess.json'
guess = xt.Particles.from_dict(json.loads(guess_file.read_text())) if guess_file.exists() else None
scan = OpticsScan(OPTICS_DIR)
checkpoint = line.metadata.get('squeeze', {})
optics_file = Path(metadata['optics_file']).name
beta_factor = checkpoint.get('beta_factor', float(scan.factors[scan.files.index(optics_file)]))
weight = checkpoint.get('orbit_corrector_strength_weight', metadata.get('orbit_recovery_weight'))
if weight is None:
    weight = DEFAULT_ORBIT_WEIGHT

# Prepare the reusable correction and adaptive squeeze configuration.
measurement = OrbitMeasurement(line)
model_settings = dict(orbit_settings=ORBIT_SETTINGS, coupling_settings=COUPLING_SETTINGS,
    optics_settings=OPTICS_SETTINGS, tune_settings=TUNE_SETTINGS,
    interaction_points=IP_NAMES, noise_std=PHASE_NOISE_STD)
correction_settings = dict(orbit_corrector_strength_weight=weight, coupling_gains=COUPLING_GAINS,
    optics_gains=OPTICS_GAINS, tune_gains=TUNE_GAINS, noise_margin_sigma=NOISE_MARGIN_SIGMA,
    alternate_tunes=True, rescale_tunes=True)
workflow = CommissioningWorkflow(line, scan=scan, measurement=measurement, rng=rng,
    model_settings=model_settings, correction_settings=correction_settings, output_dir=OUTPUT_DIR,
    initial_max_iterations=MAX_CORRECTION_ITERATIONS, max_iterations=MAX_CORRECTION_ITERATIONS,
    initial_reduction=INITIAL_REDUCTION, max_reduction=MAX_REDUCTION, min_reduction=MIN_REDUCTION)

# Squeeze to nominal optics using on-momentum acceptance only.
print(f'Starting squeeze at beta factor {beta_factor:g}; chromaticity is unchecked.', flush=True)
result = workflow.run(beta_factor=beta_factor, co_guess=guess, resume=True,
                     next_step=checkpoint.get('next_log_step'))
twiss, report = result.twiss, result.report
models, correction = workflow.models, workflow.correction
print('Checkpoint:', OUTPUT_DIR / 'checkpoint.json', flush=True)
print('Report:', OUTPUT_DIR / 'summary.json', flush=True)
