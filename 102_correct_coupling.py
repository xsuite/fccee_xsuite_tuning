"""Clean the orbit, then correct coupling and optics with inner orbit/tune correction.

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
from commissioning_io import save_orbit_cleanup, save_initial_coupling, save_combined_correction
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
MAX_OUTER_ITERATIONS = 40
OPTICS_GAINS = tuple(2.**-i for i in range(9))
TUNE_GAINS = OPTICS_GAINS
ALTERNATE_TUNES = True
NOISE_MARGIN_SIGMA = 3.
TUNE_SETTINGS = SimpleNamespace(tune_tol=1e-5)


# Load the threaded machine.
started = perf_counter()
cleanup_dir = OUTPUT_DIR / 'orbit_cleanup'
coupling_dir = OUTPUT_DIR / 'coupling'
correction_dir = OUTPUT_DIR / 'correction'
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
    alternate_orbit=True, orbit_corrector_strength_weight=weight, alternate_tunes=False,
    c_minus_tol=COUPLING_SETTINGS.c_minus_tol, rescale_tunes=RESCALE_TUNES)
twiss = correction.twiss
report = correction.report
report.update(source=str(INPUT), coupling_settings=vars(COUPLING_SETTINGS),
    orbit_settings=vars(ORBIT_SETTINGS), max_iterations=MAX_ITERATIONS, gains=list(GAINS),
    rescale_tunes=RESCALE_TUNES, correction_seconds=perf_counter()-correction_started)
save_initial_coupling(line, reference, coupling, result, coupling_dir)

# Alternate coupling and optics, each with inner orbit and tune correction.
coupling_result, coupling_report = result, report
if coupling_report['status'] == 'interrupted':
    raise KeyboardInterrupt
if not coupling_report['ready_for_optics'] or coupling_report['status'] == 'failed':
    raise RuntimeError('Initial coupling correction did not leave a usable state')
tune_correction = corr_tune.TuneCorrection(
    line=line, tune_optimizer=tunes, orbit_correction=orbit_cleanup)
coupling_correction = corr_coupling.CouplingCorrection(
    line=line, coupling_optimizer=coupling, orbit_correction=orbit_cleanup,
    tune_correction=tune_correction)
optics_correction = corr_optics.OpticsCorrection(
    line=line, optics_optimizer=optics, orbit_correction=orbit_cleanup,
    tune_correction=tune_correction)
measured_optics = phase_measurement.from_twiss(twiss)
initial_measurement = measured_optics
orbit_options = dict(max_iterations=1, alternate_orbit=True, orbit_corrector_strength_weight=weight)
all_knobs = list(dict.fromkeys(coupling_correction.knob_names
                              + optics_correction.knob_names))
history = []
stage_seconds = dict(coupling=0., optics=0.)
status = 'iteration_limit'
combined_started = perf_counter()
for iteration in range(1, MAX_OUTER_ITERATIONS + 1):
    previous_values = np.array(line.get(all_knobs))
    iteration_report = dict(iteration=iteration, stages={})
    history.append(iteration_report)
    for stage in ('coupling', 'optics'):
        stage_started = perf_counter()
        if stage == 'coupling':
            # The repeated coupling goal includes vertical dispersion.
            coupling_result = coupling_correction.correct(
                twiss=twiss, gains=GAINS, rescale_tunes=RESCALE_TUNES,
                c_minus_tol=COUPLING_SETTINGS.c_minus_tol,
                dispersion_rms_tol=COUPLING_SETTINGS.dispersion_rms_tol,
                alternate_tunes=ALTERNATE_TUNES, tune_gains=TUNE_GAINS,
                min_iterations=0, **orbit_options)
            stage_result = coupling_result
        else:
            # Judge optics only after the orbit and provisional tune adjustments.
            optics_result = optics_correction.correct(
                measured=measured_optics, gains=OPTICS_GAINS,
                alternate_tunes=ALTERNATE_TUNES, tune_gains=TUNE_GAINS,
                noise_margin_sigma=NOISE_MARGIN_SIGMA, **orbit_options)
            stage_result = optics_result
            measured_optics = optics_result.measurement
        stage_seconds[stage] += perf_counter() - stage_started
        iteration_report['stages'][stage] = stage_result.report
        twiss = stage_result.twiss
        if measured_optics.twiss is not twiss:
            measured_optics = phase_measurement.from_twiss(twiss)
        if stage_result.report['status'] in ('failed', 'not_ready', 'interrupted'):
            status = stage_result.report['status']
            break

    # Recheck every goal on the same final state, including changes made by tunes.
    coupling_metrics = coupling.compute_metrics(twiss)
    coupling_metrics = dict(c_minus=coupling_metrics['c_minus'], dy_rms=coupling_metrics['dy_rms'],
                            coupling_rms=coupling_metrics['coupling_rms'].tolist())
    optics_metrics = optics.compute_metrics(measured_optics)
    orbit = measurement.from_twiss(twiss)
    readings = np.array([orbit.bx, orbit.by])
    orbit_ready = bool(np.all(np.isfinite(readings))
        and np.all(np.sqrt(np.mean(readings**2, axis=1)) <= ORBIT_SETTINGS.max_bpm_rms)
        and np.max(np.abs(readings)) <= ORBIT_SETTINGS.max_bpm_abs)
    coupling_target_met = bool(abs(twiss.c_minus) < COUPLING_SETTINGS.c_minus_tol
        and coupling_metrics['dy_rms'] < COUPLING_SETTINGS.dispersion_rms_tol)
    optics_target_met = optics.goal(measured_optics)
    tune_target_met = tunes.goal(twiss)
    on_momentum_ready = orbit_ready and coupling_target_met and optics_target_met and tune_target_met
    iteration_report.update(coupling=coupling_metrics,
        phase_optics={key: np.asarray(value).tolist() for key, value in optics_metrics.items()},
        orbit_ready=orbit_ready, coupling_target_met=coupling_target_met,
        optics_target_met=optics_target_met, tune_target_met=tune_target_met,
        on_momentum_ready=on_momentum_ready)
    print(f'Outer iteration {iteration}: C-={twiss.c_minus:.3g}, '
          f'Dy RMS={coupling_metrics["dy_rms"]:.3g} m, '
          f'phase RMS={optics_metrics["phase_rms"]}, '
          f'Dx RMS={optics_metrics["dx_rms"]:.3g} m, '
          f'tune errors={optics_metrics["tune_error"]}', flush=True)
    if status in ('failed', 'not_ready', 'interrupted'):
        break
    if on_momentum_ready:
        status = 'converged'
        break
    if np.array_equal(line.get(all_knobs), previous_values):
        status = 'stalled'
        break

# Save the final combined state, stage histories and timing summary.
report = dict(status=status, source=str(INPUT), history=history,
    iterations_attempted=len(history), orbit_ready=orbit_ready,
    coupling_target_met=coupling_target_met, optics_target_met=optics_target_met,
    tune_target_met=tune_target_met, on_momentum_ready=on_momentum_ready,
    orbit_corrector_strength_weight=weight, coupling=coupling_metrics,
    phase_optics=iteration_report['phase_optics'],
    coupling_settings=vars(COUPLING_SETTINGS), optics_settings=vars(OPTICS_SETTINGS),
    tune_settings=vars(TUNE_SETTINGS), max_outer_iterations=MAX_OUTER_ITERATIONS,
    coupling_gains=list(GAINS), optics_gains=list(OPTICS_GAINS), tune_gains=list(TUNE_GAINS),
    alternate_tunes=ALTERNATE_TUNES,
    noise_margin_sigma=NOISE_MARGIN_SIGMA, phase_noise_std=PHASE_NOISE_STD,
    phase_noise_seed=PHASE_NOISE_SEED, correction_seconds=perf_counter()-combined_started,
    stage_seconds=stage_seconds)
result = SimpleNamespace(initial_measurement=initial_measurement,
                         measurement=measured_optics, twiss=twiss, report=report)
save_combined_correction(line, optics, result, correction_dir)
summary = dict(status=status, on_momentum_ready=on_momentum_ready, ready_for_squeeze=False,
    source=str(INPUT), preparation_seconds=preparation_seconds,
    orbit_cleanup_seconds=cleanup_seconds, initial_coupling_seconds=coupling_report['correction_seconds'],
    combined_seconds=report['correction_seconds'], stage_seconds=stage_seconds,
    cleanup_summary=str(cleanup_dir / 'summary.json'),
    coupling_summary=str(coupling_dir / 'summary.json'),
    correction_summary=str(correction_dir / 'summary.json'),
    outer_iterations=len(history), coupling=coupling_metrics, phase_optics=report['phase_optics'],
    total_seconds=perf_counter()-started)
(OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(f'102 total including loading/saving: {perf_counter()-started:.1f} s', flush=True)
if SHOW_PLOTS:
    plt.show()
else:
    plt.close('all')
