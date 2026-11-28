"""Clean up threading kicks with a regularized nominal closed-orbit response.

Use two SVDs for the entire penalty scan. Every trial is checked on the actual
machine with full errors and sextupoles, with backtracking on failed Twiss,
increased objective or excessive orbit. Scales below are numerical choices,
not corrector hardware specifications. No BPM weights are changed in the scan.
"""

import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt
from corr_second_order_chrom import disable_arc_octupole_correction

from corr_orbit import RegularizedOrbitCorrection, cleanup_closed_orbit, orbit_error


HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / 'analysis' / 'desqueeze'
INPUT = OUTPUT_DIR / 'fccee_z_lcc_closed_trajectory.json'
OUTPUT = OUTPUT_DIR / 'fccee_z_lcc_orbit_cleaned.json'
PENALTIES = [1e-3, 1e-2, 1e-1, 1., 10., 100.]
BPM_SCALE = 50e-6  # m
KICK_SCALE = 100e-6  # rad
MAX_BPM_RMS = 100e-6  # m, per plane
MAX_ORBIT = 2e-3  # m, anywhere in either plane
MAX_ITERATIONS = 15

line = xt.load(INPUT)
disable_arc_octupole_correction(line)
line.configure_radiation(model=None)
assert line['on_errors'] == line['on_nonlinear'] == line['on_orbit_corr'] == 1.
tw_before = line.twiss4d(chrom=False)

# Compute the clean desqueezed reference once, without threading kicks.
line['on_errors'] = line['on_orbit_corr'] = 0.
try:
    tw_ref = line.twiss4d(chrom=False)
finally:
    line['on_errors'] = line['on_orbit_corr'] = 1.

t0 = perf_counter()
corrections = []
for plane in 'xy':
    print(f'Building nominal {plane} response and its SVD', flush=True)
    corrections.append(RegularizedOrbitCorrection(
        line, tw_ref, plane=plane, bpm_scale=BPM_SCALE, kick_scale=KICK_SCALE))
print(f'Responses ready in {perf_counter() - t0:.1f} s', flush=True)
strengths_before = {c.plane: c.strengths() for c in corrections}
metrics_before = {c.plane: c.metrics(tw_before) for c in corrections}
print('Before cleanup:', metrics_before, flush=True)

tw, history = cleanup_closed_orbit(
    line, corrections, PENALTIES, initial_twiss=tw_before,
    max_iterations=MAX_ITERATIONS, max_bpm_rms=MAX_BPM_RMS, max_orbit=MAX_ORBIT,
    log=lambda message: print(message, flush=True))
metrics_after = {c.plane: c.metrics(tw) for c in corrections}
print('After cleanup:', metrics_after, flush=True)
print('Tunes before / after:', (tw_before.qx, tw_before.qy), (tw.qx, tw.qy), flush=True)

report = dict(bpm_scale=BPM_SCALE, kick_scale=KICK_SCALE,
              max_bpm_rms=MAX_BPM_RMS, max_orbit=MAX_ORBIT,
              before=metrics_before, after=metrics_after, history=history,
              svd_count=sum(c.svd_count for c in corrections),
              tunes_before=[float(tw_before.qx), float(tw_before.qy)],
              tunes_after=[float(tw.qx), float(tw.qy)],
              elapsed_s=perf_counter() - t0)
line.metadata['orbit_cleanup'] = report
line.metadata['orbit_guesses'] = {
    name: {key: float(tw[key, name]) for key in ('x', 'px', 'y', 'py', 'zeta', 'delta')}
    for name in dict.fromkeys([line.element_names[0], 'ipd', 'septum'])}
# Keep the accepted closed-orbit branch when reloading this nonlinear machine.
line.twiss_default['co_guess'] = line.metadata['orbit_guesses'][line.element_names[0]].copy()
line.to_json(OUTPUT, indent=None)
(OUTPUT_DIR / 'orbit_cleanup_report.json').write_text(json.dumps(report, indent=2) + '\n')

fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
for col, correction in enumerate(corrections):
    plane = correction.plane
    names = line.metadata['correction_knobs']['orbit'][plane]['correctors']
    s = tw.rows[names].s / 1e3
    axes[0, col].plot(s, strengths_before[plane] * 1e6, '.', ms=2,
                      color='0.65', label='After threading and closure')
    axes[0, col].plot(s, correction.strengths() * 1e6, '.', ms=2,
                      label='After cleanup')
    axes[0, col].set_title(f'{plane}: corrector kicks')
    axes[0, col].set_ylabel('Kick [µrad]')
    s_bpm = tw.s[correction.monitor_indices] / 1e3
    axes[1, col].plot(s_bpm, orbit_error(correction, tw_before) * 1e6,
                      '.', ms=2, color='0.65')
    axes[1, col].plot(s_bpm, orbit_error(correction, tw) * 1e6, '.', ms=2)
    axes[1, col].set_ylabel('BPM residual [µm]')
    axes[1, col].set_xlabel('s [km]')
    axes[0, col].legend()
    for ax in axes[:, col]:
        ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / 'orbit_cleanup.png', dpi=160)
print(f'Saved {OUTPUT}; {report["svd_count"]} SVDs; elapsed {report["elapsed_s"]:.1f} s')
