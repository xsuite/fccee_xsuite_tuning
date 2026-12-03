"""Clean the closed orbit, then correct initial high-beta coupling and dispersion.

Edit the constants and run with Python or IPython's %run. Prepare the global
orbit/coupling responses and SVDs once, before either correction stage.
"""

from copy import copy
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import xtrack as xt

import corr_coupling
from corr_orbit import OrbitMeasurement
from commissioning_io import save_orbit_cleanup, save_initial_coupling
from commissioning_workflow import CouplingOrbitCorrection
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


# Load the threaded machine.
started = perf_counter()
cleanup_dir = OUTPUT_DIR / 'orbit_cleanup'
coupling_dir = OUTPUT_DIR / 'coupling'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
line = xt.load(INPUT)
line.build_tracker()

# Measure the initial closed orbit.
guess_file = INPUT.parent / 'orbit_guess.json'
guess = (xt.Particles.from_dict(json.loads(guess_file.read_text()))
         if guess_file.exists() else None)
measurement = OrbitMeasurement(line)
initial_orbit = measurement.run(co_guess=guess)

# Prepare both response models and all three SVDs.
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
# Responses factorize lazily: force all three SVDs during preparation.
orbit_svds = [optimizer.response.svd for optimizer in orbit_cleanup.optimizers]
coupling_svd = coupling.response.svd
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
correction = CouplingOrbitCorrection(
    line=line, coupling=coupling, orbit_cleanup=orbit_cleanup,
    corrector_strength_weight=weight)
correction_started = perf_counter()
result = correction.correct_coupling(
    twiss=initial_twiss, max_iterations=MAX_ITERATIONS, gains=GAINS,
    c_minus_tol=COUPLING_SETTINGS.c_minus_tol, rescale_tunes=RESCALE_TUNES)
twiss = correction.twiss
report = correction.report
report.update(source=str(INPUT), coupling_settings=vars(COUPLING_SETTINGS),
    orbit_settings=vars(ORBIT_SETTINGS), max_iterations=MAX_ITERATIONS, gains=list(GAINS),
    rescale_tunes=RESCALE_TUNES, correction_seconds=perf_counter()-correction_started)

# Save the corrected machine and timing summary.
save_initial_coupling(line, reference, coupling, result, coupling_dir)
summary = dict(status=report['status'], ready_for_optics=report['ready_for_optics'],
    source=str(INPUT), preparation_seconds=preparation_seconds,
    orbit_cleanup_seconds=cleanup_seconds, coupling_seconds=report['correction_seconds'],
    cleanup_summary=str(cleanup_dir / 'summary.json'),
    coupling_summary=str(coupling_dir / 'summary.json'), full_twiss=diagnostic,
    total_seconds=perf_counter()-started)
(OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(f'102 total including loading/saving: {perf_counter()-started:.1f} s', flush=True)
if SHOW_PLOTS:
    plt.show()
else:
    plt.close('all')
