"""Clean the orbit, correct initial coupling, then correct high-beta phase optics.

Edit the constants and run with Python or IPython's %run. Prepare the global
orbit/coupling/phase-optics/tune responses and SVDs once, before correction.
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
import corr_optics
import corr_tune
from corr_orbit import OrbitMeasurement
from commissioning_io import save_orbit_cleanup, save_initial_coupling, save_optics_correction
from orbit_cleanup import DEFAULT_ORBIT_CLEANUP_SETTINGS, OrbitCleanup


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'threading' / 'threaded.json'
OUTPUT_DIR = HERE / 'experiments' / 'commissioning'
SHOW_PLOTS = True
COUPLING_SETTINGS = copy(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS)
COUPLING_SETTINGS.dispersion_weight = 10.  # m^-1
COUPLING_SETTINGS.c_minus_tol = 0.003
COUPLING_SETTINGS.dispersion_rms_tol = 0.003
ORBIT_SETTINGS = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS)
DEFAULT_ORBIT_WEIGHT = 1e-3
MAX_ITERATIONS = 10
GAINS = tuple(2.**-i for i in range(1, 10))
RESCALE_TUNES = True
IP_NAMES = ('ipa', 'ipd', 'ipg', 'ipj')
PHASE_NOISE_STD = 1e-4  # turns per BPM pair and plane
PHASE_NOISE_SEED = 12346
OPTICS_SETTINGS = SimpleNamespace(
    phase_scale=1e-4, dispersion_weight=3e3, tune_tol=1e-5,
    ir_phase_weight=5., ir_half_length=500., rcond=1e-5, max_trim_change=0.5,
    phase_rms_tol=3e-4, phase_max_tol=1e-2, horizontal_dispersion_rms_tol=1e-3)
OPTICS_MAX_ITERATIONS = 40
OPTICS_GAINS = tuple(2.**-i for i in range(9))
TUNE_GAINS = OPTICS_GAINS
NOISE_MARGIN_SIGMA = 3.
TUNE_SETTINGS = SimpleNamespace(tune_tol=1e-5)


# Load the threaded machine.
started = perf_counter()
cleanup_dir = OUTPUT_DIR / 'orbit_cleanup'
coupling_dir = OUTPUT_DIR / 'coupling'
optics_dir = OUTPUT_DIR / 'optics'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
line = xt.load(INPUT)
line.build_tracker()

# Measure the initial closed orbit.
guess_file = INPUT.parent / 'orbit_guess.json'
guess = (xt.Particles.from_dict(json.loads(guess_file.read_text()))
         if guess_file.exists() else None)
measurement = OrbitMeasurement(line)
initial_orbit = measurement.run(co_guess=guess)

# Prepare the orbit, coupling and phase-optics models.
preparation_started = perf_counter()
circuits = line.metadata['correction_knobs']
switches = {name: float(line[name]) for key, name in circuits['switches'].items()
            if key != 'nonlinear'}
line.set(dict.fromkeys(switches, 0.))
reference = line.twiss4d(chrom=False)
bpm_names = list(dict.fromkeys(circuits['orbit']['x']['monitors']
                              + circuits['orbit']['y']['monitors']))
orbit_cleanup = OrbitCleanup(
    line=line, reference=reference, measurement=measurement,
    orbit=initial_orbit, settings=ORBIT_SETTINGS, log=lambda *args: None)
coupling = corr_coupling.build_coupling_corr_optimizer(
    line=line, reference=reference, observation_names=bpm_names,
    settings=COUPLING_SETTINGS)
phase_measurement = corr_optics.PhaseOpticsMeasurement(
    line=line, reference=reference, observation_names=bpm_names,
    noise_std=PHASE_NOISE_STD, rng=np.random.default_rng(PHASE_NOISE_SEED))
optics = corr_optics.build_phase_optics_corr_optimizer(
    line=line, reference=reference, measurement=phase_measurement,
    interaction_points=IP_NAMES, settings=OPTICS_SETTINGS)
# The numerical family response needs enabled tune trims on the clean model.
tune_knobs = circuits['tunes']['knobs']
saved_tune_values = line.get(tune_knobs)
line.set(tune_knobs, np.zeros(len(tune_knobs)))
line[circuits['switches']['tunes']] = 1.
tunes = corr_tune.build_tune_corr_optimizer(line=line, reference=reference, settings=TUNE_SETTINGS)
line.set(tune_knobs, saved_tune_values)
# Responses factorize lazily: compute all SVDs during preparation.
orbit_svds = [optimizer.response.svd for optimizer in orbit_cleanup.optimizers]
coupling_svd = coupling.response.svd
optics_svd = optics.response.svd
tune_svd = tunes.response.svd
line.set(switches)
preparation_seconds = perf_counter() - preparation_started

# Clean the orbit and select the corrector-strength weight.
cleanup_started = perf_counter()
cleanup = orbit_cleanup.run()
cleanup_seconds = perf_counter() - cleanup_started

if not cleanup.report['ready_for_optics']:
    raise RuntimeError('Orbit cleanup did not reach the BPM bounds')

# Compute full optics and save the orbit-cleaned checkpoint.
initial_twiss = line.twiss4d(chrom=False, co_guess=cleanup.orbit.particle_on_co)
diagnostic = dict(valid=True, qx=float(initial_twiss.qx), qy=float(initial_twiss.qy))
save_orbit_cleanup(line, reference, cleanup, diagnostic, cleanup_dir)

# Correct coupling, reusing the orbit model and selected cleanup weight.
weight = cleanup.report['selected_state']['corrector_strength_weight']
if weight is None:
    weight = DEFAULT_ORBIT_WEIGHT
correction = corr_coupling.CouplingCorrection(
    line=line, coupling_optimizer=coupling, orbit_correction=orbit_cleanup)
correction_started = perf_counter()
result = correction.correct(
    twiss=initial_twiss, max_iterations=MAX_ITERATIONS, gains=GAINS,
    alternate_orbit=True, orbit_corrector_strength_weight=weight,
    c_minus_tol=COUPLING_SETTINGS.c_minus_tol, rescale_tunes=RESCALE_TUNES)
twiss = correction.twiss
report = correction.report
report.update(source=str(INPUT), coupling_settings=vars(COUPLING_SETTINGS),
    orbit_settings=vars(ORBIT_SETTINGS), max_iterations=MAX_ITERATIONS, gains=list(GAINS),
    rescale_tunes=RESCALE_TUNES, correction_seconds=perf_counter()-correction_started)
save_initial_coupling(line, reference, coupling, result, coupling_dir)

# Correct phase optics, accepting quadrupole/orbit/tune changes together.
coupling_result, coupling_report = result, report
if coupling_report['status'] == 'interrupted':
    raise KeyboardInterrupt
if not coupling_report['ready_for_optics'] or coupling_report['status'] == 'failed':
    raise RuntimeError('Initial coupling correction did not leave a usable state')
measured_optics = phase_measurement.from_twiss(twiss)
optics_correction = corr_optics.OpticsCorrection(
    line=line, optics_optimizer=optics, tune_optimizer=tunes, orbit_correction=orbit_cleanup)
optics_started = perf_counter()
result = optics_correction.correct(
    measured=measured_optics, max_iterations=OPTICS_MAX_ITERATIONS,
    alternate_orbit=True, orbit_corrector_strength_weight=weight,
    gains=OPTICS_GAINS, tune_gains=TUNE_GAINS, noise_margin_sigma=NOISE_MARGIN_SIGMA)
twiss = result.twiss
measured_optics = result.measurement
report = result.report
report.update(source=str(INPUT), correction_seconds=perf_counter()-optics_started,
    settings=vars(OPTICS_SETTINGS), tune_settings=vars(TUNE_SETTINGS),
    max_iterations=OPTICS_MAX_ITERATIONS, gains=list(OPTICS_GAINS), tune_gains=list(TUNE_GAINS),
    noise_margin_sigma=NOISE_MARGIN_SIGMA, phase_noise_std=PHASE_NOISE_STD,
    phase_noise_seed=PHASE_NOISE_SEED)
optics_metrics = report['after']

# Save the corrected machine and timing summary.
save_optics_correction(line, optics, result, optics_dir)
summary = dict(status=report['status'], optics_target_met=report['optics_target_met'],
    ready_for_squeeze=False,
    source=str(INPUT), preparation_seconds=preparation_seconds,
    orbit_cleanup_seconds=cleanup_seconds, coupling_seconds=coupling_report['correction_seconds'],
    optics_seconds=report['correction_seconds'],
    cleanup_summary=str(cleanup_dir / 'summary.json'),
    coupling_summary=str(coupling_dir / 'summary.json'), full_twiss=diagnostic,
    optics_summary=str(optics_dir / 'summary.json'),
    phase_optics={key: np.asarray(value).tolist() for key, value in optics_metrics.items()},
    optics_settings=vars(OPTICS_SETTINGS), phase_noise_std=PHASE_NOISE_STD,
    phase_noise_seed=PHASE_NOISE_SEED,
    total_seconds=perf_counter()-started)
(OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(f'102 total including loading/saving: {perf_counter()-started:.1f} s', flush=True)
if SHOW_PLOTS:
    plt.show()
else:
    plt.close('all')
