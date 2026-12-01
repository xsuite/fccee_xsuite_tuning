"""Plot the completed strength sequence and report adjacent-point changes."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from squeeze_optics import IPS, OPTICS_KNOBS


HERE = Path(__file__).resolve().parent
ROOT = HERE / 'optics'
PLOT_DIR = HERE / 'plots'
files = [ROOT / f'optics_{i:03d}.json' for i in range(50)]
points = [json.loads(path.read_text()) for path in files]
scan_summary = json.loads((ROOT / 'scan_summary.json').read_text())
knobs = OPTICS_KNOBS
nominal = points[0]
factors = np.array([scan_summary[path.name]['beta_factor'] for path in files])
np.testing.assert_allclose(factors, np.geomspace(1., 5., 50), rtol=1e-14)
beta_keys = [f'{field}_{ip}' for field in ('betx', 'bety') for ip in IPS]
assert all(set(point) == set(knobs) | set(beta_keys) for point in points)
for path, point in zip(files, points):
    for key in beta_keys:
        assert np.isfinite(point[key]) and point[key] > 0
        assert point[key] == scan_summary[path.name][key]
values = np.array([[point[key] for key in knobs] for point in points])
assert np.all(np.isfinite(values))
steps = np.diff(values, axis=0)

fig, axes = plt.subplots(5, 4, figsize=(14, 14), sharex=True,
                         constrained_layout=True)
summary = {}
for j, (key, ax) in enumerate(zip(knobs, axes.flat)):
    ax.plot(factors, values[:, j], '.-', markersize=3, linewidth=1)
    ax.set_title(key)
    ax.set_ylabel('m^-3' if key.startswith('ks') else 'm^-2')
    ax.grid(alpha=.25)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3), useOffset=False)
    scale = max(abs(nominal[key]), 1e-8)
    index = int(np.argmax(np.abs(steps[:, j])))
    summary[key] = dict(
        nominal=float(values[0, j]), final=float(values[-1, j]),
        max_abs_step=float(np.max(np.abs(steps[:, j]))),
        max_step_over_nominal=float(np.max(np.abs(steps[:, j])) / scale),
        largest_step_between=[index, index + 1],
        max_abs_second_difference=float(np.max(np.abs(np.diff(steps[:, j])))))
for ax in list(axes.flat)[len(knobs):]:
    ax.set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel('IP beta factor')
fig.suptitle('LCC_108.4.0 — 50 optics from nominal to 5× beta*\n'
             'Z positrons, no solenoids; previous-point matching continuation')
PLOT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(PLOT_DIR / 'strengths.png', dpi=160)
fig.savefig(PLOT_DIR / 'strengths.pdf')
print(f'Validated {len(points)} strength files; wrote plots/strengths.png/.pdf')
for key in knobs:
    item = summary[key]
    print(f'{key}: max step {item["max_abs_step"]:.6g} '
          f'({item["max_step_over_nominal"]:.3%} of nominal), '
          f'between {item["largest_step_between"]}')
