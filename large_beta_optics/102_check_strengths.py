"""Plot the completed strength sequence and report adjacent-point changes."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE / 'optics'
PLOT_DIR = HERE / 'plots'
manifest = json.loads((ROOT / 'manifest.json').read_text())
assert manifest['status'] == 'complete'
points = manifest['points']
assert len(points) == manifest['n_optics'] == 50
knobs = manifest['knobs']
nominal = manifest['nominal_strengths']
factors = np.array([point['beta_factor'] for point in points])
np.testing.assert_allclose(factors, np.geomspace(1., 5., 50), rtol=1e-14)
offsets = [json.loads((ROOT / point['file']).read_text()) for point in points]
assert all(value == 0. for value in offsets[0].values())
values = np.array([[nominal[key] + point[key] for key in knobs]
                   for point in offsets])
assert np.all(np.isfinite(values))
steps = np.diff(values, axis=0)
for i, point in enumerate(points[1:]):
    np.testing.assert_allclose(steps[i],
        [point['knob_steps'][key] for key in knobs], atol=1e-14, rtol=1e-10)

fig, axes = plt.subplots(5, 4, figsize=(14, 14), sharex=True,
                         constrained_layout=True)
summary = {}
for j, (key, ax) in enumerate(zip(knobs, axes.flat)):
    ax.plot(factors, values[:, j], '.-', markersize=3, linewidth=1)
    ax.set_title(key)
    ax.set_ylabel(manifest['units'][key])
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
(ROOT / 'strength_steps.json').write_text(
    json.dumps(summary, indent=2, allow_nan=False) + '\n')
print(f'Validated {len(points)} strength files; wrote plots/strengths.png/.pdf '
      'and optics/strength_steps.json')
for key in knobs:
    item = summary[key]
    print(f'{key}: max step {item["max_abs_step"]:.6g} '
          f'({item["max_step_over_nominal"]:.3%} of nominal), '
          f'between {item["largest_step_between"]}')
