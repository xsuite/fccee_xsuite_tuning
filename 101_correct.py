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
ip_settings = IPSettings()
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

# Keep independent measurement streams across threading and all optics points.
measurement_rngs = SimpleNamespace(
    orbit=np.random.default_rng(settings.orbit.noise_seed),
    coupling=np.random.default_rng(settings.coupling.rdt_noise_seed),
    phase=np.random.default_rng(settings.optics.phase_noise_seed))

# Publish progress for the local viewer, without retaining extra machine snapshots.
print(f'Output folder (paste into the viewer):\n{OUTPUT_DIR.resolve()}\n', flush=True)
progress_log = start_progress_log(OUTPUT_DIR / 'progress.jsonl',
    workflow='squeeze', settings=settings, input_file=INPUT)
if RUN_IP_CORRECTION:
    plan_ip_correction()
if RUN_CHECKS:
    check_settings.validate()
    plan_checks()

# Prepare the machine and start at the largest beta in the optics scan.
started = perf_counter()
line = prepare_machine(INPUT, seed=SEED, start=START)
optics_scan = OpticsScan(OPTICS_DIR)
response_cache = OpticsResponseCache(RESPONSE_DIR)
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

# Adapt the beta steps, snapping to nearby cached points when available.
workflow = CommissioningWorkflow(line, optics_scan=optics_scan,
    measurement_rngs=measurement_rngs, settings=settings, response_cache=response_cache)

# Clean the orbit, squeeze to nominal, then polish coupling while correcting Q'.
result = workflow.run(beta_star_scale=beta_star_scale, co_guess=None)
twiss, report = result.twiss, result.report
combined_correction = workflow.combined_correction
logger.info('101 total: %.1f s', perf_counter()-started)

# Save the retained machine for independent diagnostics and transmission.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output = OUTPUT_DIR / ('global_machine.json.gz' if report['status'] == 'completed' else 'partial_machine.json.gz')
line.to_json(output)
logger.info('Saved %s (%s)', output, report['status'])

# Local stages use only on-momentum observables and inner orbit/tune restoration.
if RUN_IP_CORRECTION and report['status'] == 'completed':
    ip_output, ip_report = run_ip_correction(output, OUTPUT_DIR / 'ip_correction',
                                            REFERENCE_DIR, settings=ip_settings)
    import shutil
    output = OUTPUT_DIR / 'final_machine.json.gz'
    shutil.copy2(ip_output, output)
elif report['status'] == 'completed':
    import shutil
    final_output = OUTPUT_DIR / 'final_machine.json.gz'
    shutil.copy2(output, final_output)
    output = final_output

# Analyze independent reloads; retain correction status even if a check fails.
if RUN_CHECKS:
    check_report = run_checks(output, OUTPUT_DIR / 'checks', settings=check_settings,
                              correction_status=report['status'], seed=SEED)
    logger.info('101 including checks: %.1f s', perf_counter()-started)
