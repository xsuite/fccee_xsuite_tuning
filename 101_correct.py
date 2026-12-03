"""Thread the machine, correct the turn boundary and save a closed-orbit checkpoint.

Edit the constants and run with Python or IPython's %run. Continue with
102_correct_coupling.py for orbit cleanup, combined correction and the beta squeeze.
"""

import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import xtrack as xt

from commissioning_io import save_threading
from corr_threading import thread_trajectory, close_trajectory


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'prepared.json'
OUTPUT_DIR = HERE / 'experiments' / 'commissioning'
SHOW_PLOTS = True
SECTION_LENGTH = 2000.
BPM_TOL = 50e-6
MAX_ITERATIONS = 5
MAX_BACKTRACKS = 4
BOUNDARY_WINDOW = 2000.
BOUNDARY_MAX_ITERATIONS = 30
BOUNDARY_MAX_BACKTRACKS = 10
BOUNDARY_RCOND = 1e-10


# Load the prepared machine.
started = perf_counter()
threading_dir = OUTPUT_DIR / 'threading'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
line = xt.load(INPUT)
line.build_tracker()

# Compute clean reference optics, then restore the machine.
switches = {name: float(line[name]) for name in ('on_errors', 'on_orbit_corr')}
line.set(dict.fromkeys(switches, 0.))
reference = line.twiss4d(chrom=False)
line.set(switches)

# Thread the ring in local sections.
threading_started = perf_counter()
local = thread_trajectory(
    line, reference, section_length=SECTION_LENGTH, bpm_tol=BPM_TOL,
    max_iterations=MAX_ITERATIONS, max_backtracks=MAX_BACKTRACKS)

# Correct the turn boundary.
closure = close_trajectory(
    line, reference, window_length=BOUNDARY_WINDOW, bpm_tol=BPM_TOL,
    max_iterations=BOUNDARY_MAX_ITERATIONS, max_backtracks=BOUNDARY_MAX_BACKTRACKS,
    rcond=BOUNDARY_RCOND, enable_apertures=True)
threading_seconds = perf_counter() - threading_started

# Save the threading checkpoint before checking the closed orbit.
save_threading(line, reference, local, closure, threading_dir)

# Check the closed orbit and save its starting guess.
orbit_twiss = line.twiss4d(only_orbit=True, chrom=False)
orbit_twiss.particle_on_co.to_json(threading_dir / 'orbit_guess.json')
report = dict(status='threaded', source=str(INPUT),
    threading_checkpoint=str(threading_dir / 'threaded.json'),
    threading_seconds=threading_seconds, closed_orbit_valid=True)
(OUTPUT_DIR / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')

# Report timing and display the plots.
print(f'101 total including loading/saving: {perf_counter()-started:.1f} s', flush=True)
if SHOW_PLOTS:
    plt.show()
else:
    plt.close('all')
