"""Thread in 2 km sections, correct the turn boundary and attempt periodic Twiss."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt

from corr_threading import thread_trajectory, close_trajectory


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'prepared.json'
OUTPUT_DIR = HERE / 'experiments' / 'commissioning' / 'threading'
SECTION_LENGTH = 2000.  # metres per section, starting from the septum
BPM_TOL = 50e-6  # metres RMS over correctable BPMs, independently in each plane
MAX_ITERATIONS = 5
MAX_BACKTRACKS = 4  # Full step, then 1/2, 1/4, 1/8, 1/16.
BOUNDARY_WINDOW = 2000.  # Last 2 km of turn one and first 2 km of turn two.
BOUNDARY_MAX_ITERATIONS = 30
BOUNDARY_MAX_BACKTRACKS = 10  # Down to 1/1024.
BOUNDARY_RCOND = 1e-10
SHOW_PLOTS = True

line = xt.load(INPUT)
line.build_tracker()
# Model preparation only: restore the full error setting before any acquisition.
# The input from 100 has zero correction trims and nominal nonlinear strengths.
error_strength = line['on_errors']
try:
    line['on_errors'] = 0.
    reference = line.twiss4d(chrom=False)
finally:
    line['on_errors'] = error_strength
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
stage = 'local_threading'
try:
    result = thread_trajectory(
        line, reference, section_length=SECTION_LENGTH, bpm_tol=BPM_TOL,
        max_iterations=MAX_ITERATIONS, max_backtracks=MAX_BACKTRACKS)
    stage = 'turn_boundary'
    closure = close_trajectory(
        line, reference, window_length=BOUNDARY_WINDOW, bpm_tol=BPM_TOL,
        max_iterations=BOUNDARY_MAX_ITERATIONS, max_backtracks=BOUNDARY_MAX_BACKTRACKS,
        rcond=BOUNDARY_RCOND, enable_apertures=True)
    boundary = closure.trajectory
    np.savez(OUTPUT_DIR / 'turn_boundary.npz', name=boundary.name.astype(str),
             turn=boundary.turn, s=boundary.s, bx=boundary.bx, by=boundary.by,
             initial_bx=closure.initial_trajectory.bx, initial_by=closure.initial_trajectory.by,
             valid=boundary.valid, target_mask=closure.target_mask,
             correctable_x=closure.optimizers[0].mask_correctable,
             correctable_y=closure.optimizers[1].mask_correctable,
             state=boundary.particle.state, at_turn=boundary.particle.at_turn,
             at_element=boundary.particle.at_element)
    stage = 'periodic_twiss'
    print('Attempting periodic Twiss from zero orbit guess at the septum')
    twiss = line.twiss4d(chrom=False, co_guess=dict(x=0., px=0., y=0., py=0., zeta=0., delta=0.))
    print(f'Periodic Twiss succeeded: Qx={twiss.qx:.8f}, Qy={twiss.qy:.8f}')
except Exception as error:
    # Preserve the accepted trims and mark failure rather than leaving an old
    # successful summary beside the previous run's trajectory files.
    circuits = line.metadata['correction_knobs']['orbit']
    knobs = circuits['x']['knobs'] + circuits['y']['knobs']
    np.savez(OUTPUT_DIR / 'partial_correctors.npz',
             corrector_knobs=np.array(knobs), corrector_values=line.get(knobs))
    summary = dict(status='failed', stage=stage, error=str(error), section_length=SECTION_LENGTH,
                   corrector_file='partial_correctors.npz')
    (OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    raise
trajectory = closure.trajectory.rows[closure.trajectory.turn == 0]
particle = closure.trajectory.particle
bx, by = trajectory.bx, trajectory.by
print('Starting at:', line.element_names[0])
print('Recorded BPMs:', int(trajectory.valid.sum()), '/', len(trajectory))
print('Particle state:', int(particle.state[0]))
print('All BPM RMS [um]:', 1e6 * np.sqrt(np.mean(bx**2)),
      1e6 * np.sqrt(np.mean(by**2)))

circuits = line.metadata['correction_knobs']['orbit']
knobs = circuits['x']['knobs'] + circuits['y']['knobs']
np.savez(OUTPUT_DIR / 'trajectory.npz', name=trajectory.name.astype(str), s=trajectory.s,
         x=trajectory.x, y=trajectory.y, bx=bx, by=by, valid=trajectory.valid,
         before_local_bx=result.before_bx, before_local_by=result.before_by,
         correctable_x=result.mask_correctable['x'],
         correctable_y=result.mask_correctable['y'],
         state=particle.state, at_element=particle.at_element, at_turn=particle.at_turn,
         corrector_knobs=np.array(knobs), corrector_values=line.get(knobs))
summary = dict(status='completed', local_goals_met=result.converged,
               closure_goals_met=closure.converged, twiss_valid=True,
               sections=result.sections, bpm_tol=BPM_TOL, section_length=SECTION_LENGTH,
               max_iterations=MAX_ITERATIONS, max_backtracks=MAX_BACKTRACKS,
               rcond=1e-6, closure=dict(status=closure.status, iterations=closure.iterations,
               window_length=BOUNDARY_WINDOW, rcond=BOUNDARY_RCOND,
               max_iterations=BOUNDARY_MAX_ITERATIONS, max_backtracks=BOUNDARY_MAX_BACKTRACKS,
               window_rms=closure.window_rms.tolist(), history=closure.history))
(OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
line.metadata['commissioning']['stage'] = 'threaded'
line.to_json(OUTPUT_DIR / 'threaded.json')
twiss.particle_on_co.to_json(OUTPUT_DIR / 'orbit_guess.json')
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout='constrained')
for ax, plane in zip(axes, 'xy'):
    before_local = result.before_bx if plane == 'x' else result.before_by
    ax.plot(trajectory.s, 1e3 * before_local, '.-', label='Before local section correction')
    ax.plot(trajectory.s, 1e3 * trajectory['b' + plane],
            '.-', label='Retained BPM reading')
    ax.set_ylabel(f'{plane} [mm]')
    ax.grid()
    ax.legend()
axes[-1].set_xlabel('Distance from septum [m]')
fig.suptitle('Threading and turn-boundary correction — periodic Twiss found')
fig.savefig(OUTPUT_DIR / 'trajectory.png')
fig_boundary, axes_boundary = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout='constrained')
mask = closure.target_mask
distance = boundary.s[mask] - reference.s[-1]
for ax, plane in zip(axes_boundary, 'xy'):
    ax.plot(distance, 1e3 * closure.initial_trajectory['b' + plane][mask], '.-', label='Before closure')
    ax.plot(distance, 1e3 * boundary['b' + plane][mask], '.-', label='After closure')
    ax.axvline(0., color='grey', linestyle='--')
    ax.set_ylabel(f'{plane} [mm]')
    ax.grid()
    ax.legend()
axes_boundary[-1].set_xlabel('Distance from turn boundary [m]')
fig_boundary.suptitle(f'Turn-boundary correction — {closure.status}')
fig_boundary.savefig(OUTPUT_DIR / 'turn_boundary.png')
if SHOW_PLOTS:
    plt.show()
