# Large-beta commissioning optics

Build 50 clean Z-pole positron optics using the published **LCC_108.4.0**
lattice **without solenoids**, at 45.6 GeV.

The scan includes both endpoints, geometrically spaced in the common IP beta
factor from **1 to 5**. Both beta functions are scaled at all four IPs
(`ipa`, `ipd`, `ipg`, `ipj`): approximately 0.09 to 0.45 m horizontally and
0.8 to 4 mm vertically. Actual targets use the nominal periodic Twiss values.
Matching uses 4D optics with radiation off and preserves the published magnet
models. No errors or correction circuits are installed at this stage.

## Folder layout

```text
large_beta_optics/
├── 100_prepare_nominal.py
├── 101_optics_scan.py
├── 102_check_strengths.py
├── squeeze_optics.py          # Shared matching functions
├── optics/                   # Prepared lattice, 50 settings, manifest, checks
├── plots/                    # Strength plots (PNG and PDF)
├── logs/                     # Preparation, matching, progress, reload logs
└── README.md
```

## Input lattice

`../lattice/fccee.json` and `../lattice/optics_z.json` are the shared local
LCC_108.4.0 lattice and Z optics. `100_prepare_nominal.py` resolves these paths
relative to the script; the remaining steps consume its prepared lattice.
The input environment contains both beams and energies; this workflow matches
only `z_p`, with Z strengths loaded. It does not load the solenoid model.

## Generate

Run from this folder with Xsuite, NumPy, and SciPy installed:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p logs
python 100_prepare_nominal.py > logs/prepare.log 2>&1
python 101_optics_scan.py
python 102_check_strengths.py
```

The first script separates the right-side matching quadrupole families while
preserving their exact nominal strengths. It writes the common nominal
environment and nominal strengths to `optics/`.

The scan starts at exact nominal optics and increases beta continuously,
initializing every match with all strengths from the preceding accepted point.
It matches the two straight halves, then restores nominal tunes and
chromaticities. There is no independently matched large-beta endpoint or
strength reset between points. IP alpha targets interpolate from their nominal
values to zero. It checks the periodic beta factors at all
IPs (0.5% relative tolerance), tunes (2e-8 absolute), chromaticities (1e-3
absolute), increasing IP betas, and the right-half horizontal beta ceiling.
The ceiling is 2000 m or 1.01 times the nominal peak divided by the beta factor,
whichever is larger. The first point has exactly zero strength offsets.

`optics/manifest.json` records progress, settings, and
validated Twiss summaries, including each knob's change from the previous
point and the largest step normalized to nominal strength (with a 1e-8 floor).
`logs/progress.log` records completion of each point;
`logs/matching.log` contains optimizer output. Resume an interrupted scan with:

```sh
python 101_optics_scan.py --resume
```

After completion, `102_check_strengths.py` validates the saved strength steps
and produces `plots/strengths.png`, `plots/strengths.pdf`, and
`optics/strength_steps.json`. These show each varied strength across the scan and report
the largest adjacent-point changes for checking continuity.

## Load a setting

`optics_000.json` is nominal and `optics_049.json` is the largest-beta setting.
Each file contains **absolute offsets from the common nominal strengths**,
not changes from the preceding point. Use the generated environment, which
includes the extra right-side family controls:

```python
import json
from pathlib import Path
import xtrack as xt

root = Path('optics')
manifest = json.loads((root / 'manifest.json').read_text())
assert manifest['status'] == 'complete'
env = xt.load(root / manifest['reference_environment'])
offsets = json.loads((root / 'optics_049.json').read_text())
env.vars.update({name: value + offsets[name]
                 for name, value in manifest['nominal_strengths'].items()})
line = env.z_p
tw = line.twiss4d(delta_chrom=manifest['delta_chrom'])
```

The beta scan validates clean linear and chromatic optics. Commissioning with
errors, radiation/tapering, and dynamic or momentum acceptance requires
subsequent simulations.
