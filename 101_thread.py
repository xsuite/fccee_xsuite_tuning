"""Correct the first threading section using the clean single-pass response."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt

from corr_threading import TrajectoryMeasurement, correct_trajectory_section


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'commissioning' / 'prepared.json'
OUTPUT_DIR = HERE / 'commissioning' / 'threading'
SECTION_LENGTH = 500.  # metres from the septum
BPM_TOL = 50e-6  # metres RMS over correctable BPMs, independently in each plane
MAX_ITERATIONS = 5
MAX_BACKTRACKS = 4  # Full step, then 1/2, 1/4, 1/8, 1/16.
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
table = line.get_table()
stop = int(np.searchsorted(table.s, SECTION_LENGTH))
installed_bpms = set(line.metadata['correction_knobs']['orbit']['x']['monitors'])
bpm_names = [name for name in table.name[:stop] if name in installed_bpms]

measurement = TrajectoryMeasurement(line, bpm_names, end=stop)
result = correct_trajectory_section(
    measurement, reference, bpm_tol=BPM_TOL, max_iterations=MAX_ITERATIONS,
    max_backtracks=MAX_BACKTRACKS)
trajectory = result.trajectory
particle = trajectory.particle
bx, by = trajectory.bx, trajectory.by
print('Starting at:', line.element_names[0])
print('Recorded BPMs:', int(trajectory.valid.sum()), '/', len(trajectory))
print('Particle state:', int(particle.state[0]))
print('All BPM RMS [um]:', 1e6 * np.sqrt(np.mean(bx**2)),
      1e6 * np.sqrt(np.mean(by**2)))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
knobs = [vary.name for optimizer in result.optimizers for vary in optimizer.vary]
np.savez(OUTPUT_DIR / 'trajectory.npz', name=trajectory.name.astype(str), s=trajectory.s,
         x=trajectory.x, y=trajectory.y, bx=bx, by=by, valid=trajectory.valid,
         initial_bx=result.initial_trajectory.bx, initial_by=result.initial_trajectory.by,
         correctable_x=result.optimizers[0].mask_correctable,
         correctable_y=result.optimizers[1].mask_correctable,
         state=particle.state, at_element=particle.at_element, at_turn=particle.at_turn,
         corrector_knobs=np.array(knobs), corrector_values=line.get(knobs))
summary = dict(status=result.status, converged=result.converged,
               iterations=result.iterations, bpm_tol=BPM_TOL,
               max_iterations=MAX_ITERATIONS, max_backtracks=MAX_BACKTRACKS,
               history=result.history)
summary['planes'] = {
    opt.plane: dict(metrics=opt.compute_metrics(trajectory),
                    excluded_bpms=list(trajectory.name[~opt.mask_correctable]))
    for opt in result.optimizers}
(OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout='constrained')
for ax, plane in zip(axes, 'xy'):
    ax.plot(trajectory.s, 1e3 * result.initial_trajectory['b' + plane],
            '.-', label='Initial BPM reading')
    ax.plot(trajectory.s, 1e3 * trajectory['b' + plane],
            '.-', label='Retained BPM reading')
    ax.set_ylabel(f'{plane} [mm]')
    ax.grid()
    ax.legend()
axes[-1].set_xlabel('Distance from septum [m]')
fig.suptitle(f'First threading section — {result.status}')
fig.savefig(OUTPUT_DIR / 'trajectory.png')
if SHOW_PLOTS:
    plt.show()
