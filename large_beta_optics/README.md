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
├── optics/                   # Prepared lattice and 50 optics files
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
environment to `optics/fccee_z_lcc_nominal.json`.

The scan starts at exact nominal optics and increases beta continuously,
initializing every match with all strengths from the preceding accepted point.
It matches the two straight halves, then restores nominal tunes and
chromaticities. There is no independently matched large-beta endpoint or
strength reset between points. IP alpha targets interpolate from their nominal
values to zero. It checks the periodic beta factors at all
IPs (0.5% relative tolerance), tunes (2e-8 absolute), chromaticities (1e-3
absolute), increasing IP betas, and the right-half horizontal beta ceiling.
The ceiling is 2000 m or 1.01 times the nominal peak divided by the beta factor,
whichever is larger. The first point keeps the exact nominal strengths.

All 50 optics are generated in one run. The files are written after all points
pass the checks. `logs/progress.log` records completion of each point;
`logs/matching.log` contains optimizer output.

After completion, `102_check_strengths.py` reads the optics files directly,
produces `plots/strengths.png` and `plots/strengths.pdf`, and prints the largest
adjacent-point strength changes for checking continuity.

## Load a setting

`optics_000.json` is nominal and `optics_049.json` is the largest-beta setting.
Each file is a plain dictionary of **absolute knob values** and beta-star
variables (`betx_ipa`, `bety_ipa`, likewise for IPD, IPG, and IPJ), directly
loadable with `env.vars.load(...)`. These beta-star values record the matched
optics in metres; they are informational variables, not matching knobs.
`scan_summary.json`, keyed by optics filename,
stores `beta_factor`, `delta_chrom`, tunes and chromaticities, maximum beta functions, and
`betx_ipa`, `bety_ipa`, `alfx_ipa`, `alfy_ipa` (likewise for IPD, IPG, and IPJ).
Beta functions are in metres. Each setting can be loaded independently into
the prepared environment, which includes the extra right-side family controls:

```python
from pathlib import Path
import xtrack as xt

root = Path('optics')
env = xt.load(root / 'fccee_z_lcc_nominal.json')
env.vars.load(root / 'optics_049.json')
line = env.z_p
tw = line.twiss4d(delta_chrom=1e-6)
```

The beta scan validates clean linear and chromatic optics. Commissioning with
errors, radiation/tapering, and dynamic or momentum acceptance requires
subsequent simulations.
