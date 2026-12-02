"""Inspect the first threading section. This draft measures without correcting."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt

from corr_threading import build_trajectory_measurement


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'commissioning' / 'prepared.json'
OUTPUT_DIR = HERE / 'commissioning' / 'threading'
SECTION_LENGTH = 500.  # metres from the septum
SHOW_PLOTS = True

line = xt.load(INPUT)
line.build_tracker()
table = line.get_table()
stop = int(np.searchsorted(table.s, SECTION_LENGTH))
installed_bpms = set(line.metadata['correction_knobs']['orbit']['x']['monitors'])
bpm_names = [name for name in table.name[:stop] if name in installed_bpms]

measurement = build_trajectory_measurement(line, bpm_names, end=stop)
trajectory, particle = measurement.run()
bx, by = measurement.bpm_readings(trajectory)
print('Starting at:', line.element_names[0])
print('Recorded BPMs:', int(trajectory.valid.sum()), '/', len(trajectory))
print('Particle state:', int(particle.state[0]))
print('BPM RMS [um]:', 1e6 * np.sqrt(np.mean(bx**2)),
      1e6 * np.sqrt(np.mean(by**2)))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
np.savez(OUTPUT_DIR / 'trajectory.npz', name=trajectory.name.astype(str), s=trajectory.s,
         x=trajectory.x, y=trajectory.y, bx=bx, by=by, valid=trajectory.valid,
         state=particle.state, at_element=particle.at_element, at_turn=particle.at_turn)
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout='constrained')
for ax, plane, position, reading in zip(axes, 'xy', (trajectory.x, trajectory.y), (bx, by)):
    ax.plot(trajectory.s, 1e3 * position, '.-', label='Lab-frame position')
    ax.plot(trajectory.s, 1e3 * reading, '.-', label='BPM reading')
    ax.set_ylabel(f'{plane} [mm]')
    ax.grid()
    ax.legend()
axes[-1].set_xlabel('Distance from septum [m]')
fig.suptitle('First threading section — full errors, no correction')
fig.savefig(OUTPUT_DIR / 'trajectory.png')
if SHOW_PLOTS:
    plt.show()
