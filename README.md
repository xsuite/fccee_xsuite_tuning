# FCC-ee Xsuite tuning

Installation of misalignments and multipolar imperfection followed by correction
for the FCC-ee lattice using Xsuite. The workflow starts from a clean lattice,
installs reproducible errors and correction knobs, and gradually increases the
errors while correcting the machine. Separate analysis scripts compare clean
and corrected optics, dynamic aperture (DA), and momentum-dependent survival (MA).

The correction covers horizontal and vertical orbit, beta and alpha functions,
dispersion, transverse coupling, tunes, and first- and second-order chromaticity.
The scripts expose their configuration and intermediate objects for interactive
inspection.

The code is based on the material available in the
[FCC-ee optics tuning WG meetings](https://indico.cern.ch/category/18470/).

## Environment

Install the production Xsuite package in your Python environment:

```sh
pip install xsuite
```

The required optimizer functionality is included in the production versions.
Matplotlib is used for analysis plots, and IPython is useful for interactive
work. `nafflib` is needed only for the optional amplitude-detuning diagnostic.
Tests require `pytest` and `pytest-mock`.

There is no package installation step for this repository. Run the commands
below from its root, with the intended Python environment activated.

## Run the correction

The local **LCC_108.4.0** lattice without solenoids is in [`lattice/`](lattice/):
[`fccee.json`](lattice/fccee.json) contains the sequence and
[`optics_z.json`](lattice/optics_z.json) supplies the Z-pole strengths and energy.
Load both files and select `env.z_p` for the positron commissioning workflow:

```python
import xtrack as xt

env = xt.load('lattice/fccee.json')
env.vars.load('lattice/optics_z.json')
line = env.z_p
```

The model uses beam-suffixed element and family names (for example `septum.p`
and `kqf2.p`). `000` loads this model; the subsequent scripts consume the
error-installed, correction-ready, and corrected outputs in order.
The [large-beta optics workflow](large_beta_optics/README.md) uses the same
local lattice inputs.
Auxiliary `ssxt` sextupoles use the error recipe's existing “other arc element”
tolerances; SF/SD-specific trim-coil errors remain restricted to SF/SD magnets.
Settings such as the random seed, correction tolerances, and ramp increments
are near the top of the scripts or in the corresponding `corr_*` module.
Input and output paths are resolved relative to the scripts.

| Step | Script | Result |
| --- | --- | --- |
| 000 | [`000_install_errors.py`](000_install_errors.py) | Installs alignment, field, and BPM errors; writes `fccee_z_lcc_errors.json`. |
| 001 | [`001_install_correction_knobs.py`](001_install_correction_knobs.py) | Installs correction circuits and records their metadata; writes `fccee_z_lcc_correction_knobs.json`. |
| 002 | [`002_correct.py`](002_correct.py) | Prepares the clean reference, builds optimizers, ramps errors, and performs iterative corrections and final refinement. 


A successful correction at full error
strength writes **`response_api_class/machine.json`**, the standard input to the
analysis scripts.
the analysis scripts do not select it automatically.

`002` explicitly creates `reference_twiss` before constructing `FCCeeCorrection`.
The reference has errors and correction trims off, with nominal nonlinear
strengths and chromatic quantities enabled. Correction uses radiation and
tapering off. Both chromatic corrections are skipped during the error ramp and
applied during refinement, first order before second order. All correction
goals are rechecked after changes.

## High-beta commissioning

The separate `100_`, `101_`, ... series starts with full errors and nonlinear
strengths. Run `python 100_prepare_machine.py` to load the largest saved beta
setting, install errors with seed 12345 and zero-valued correction trims, and
save `experiments/commissioning/prepared.json` as the input to threading. Radiation is off
and cavity settings are unchanged. The script checks the clean optics using
an explicit `twiss4d(...)` call, which suppresses RF kicks during the calculation. It
does not require a closed orbit on the erroneous machine or perform correction.
Second-order chromaticity knobs are not installed in this workflow.
The preparation script cycles the saved line to `septum.p`.

`101_thread.py` threads in successive 2 km sections, corrects the turn boundary
and attempts periodic Twiss from the septum. It computes clean
reference optics with `chrom=False`, restores full errors, and then tracks
one particle from zero. Acquisitions suppress RF kicks; aperture checks are off
for local threading and on for turn-boundary correction. They apply the installed BPM offsets and rolls to the
readings. It saves a BPM plot, the full-turn trajectory and retained corrector
values, and scalar section/trial histories in `experiments/commissioning/threading/`.
The plot's "before" readings are acquired before each local section correction,
with upstream corrections already applied. They are not an uncorrected full-ring
trajectory. A fatal failure writes a failed summary and `partial_correctors.npz`
with the last accepted trims.
Regenerate `prepared.json` with `100_prepare_machine.py` before running it.

For repeated acquisitions, build a measurement once with
`TrajectoryMeasurement(line, bpm_names, end=stop)`, then call
`trajectory = measurement.run()`. The measurement is an `xt.Action`; its result
contains BPM-reading columns `bx`, `by` and the final `trajectory.particle` as
metadata. Geometry and BPM indices are prepared once; every call launches a fresh particle and reads
current BPM alignment values. Rebuild the measurement after changing the
lattice geometry, reference particle or observation range. Corrector changes
do not require rebuilding. The multi-element monitor uses a cached location
mapping in Xtrack, with fresh recording data on each call.

`build_trajectory_corr_optimizer` builds a one- or two-turn optimizer for one plane,
using `measurement.target(...)`, the installed orbit trims and the nominal
single-pass response. The caller supplies the BPM tolerance in metres; the
relative SVD cutoff defaults to `1e-6`. Both planes can share an acquisition:

```python
trajectory = measurement.run()
horizontal = build_trajectory_corr_optimizer(
    measurement, reference, trajectory, plane='x', bpm_tol=bpm_tol)
vertical = build_trajectory_corr_optimizer(
    measurement, reference, trajectory, plane='y', bpm_tol=bpm_tol)
results = {measurement: trajectory}
horizontal.run_lstsq(action_results=results)
vertical.run_lstsq(action_results=results)
trajectory = measurement.run()
```

`reference` is the clean-model Twiss table in the same element order. Construction
and the two solves above perform no additional tracking. The solver reuses its
SVD while the response, weights and active selections stay fixed. Each optimizer
reports RMS over correctable BPMs and over all acquired BPMs. Targets and the
RMS goal exclude rows whose nominal response to all available correctors is
exactly zero, separately in each plane. Weak nonzero responses are retained.
All acquired readings, including excluded BPMs, must remain valid; target
tolerances apply individually to correctable BPMs. The fixed selection masks
are saved with the trajectory arrays and excluded BPM names appear in the log
and summary.

`correct_trajectory_section` supplies the reviewed section loop used by `101`:
50 um RMS over correctable BPMs per plane, at most five correction iterations,
and strict decrease of the sum of the two squared correctable-BPM RMS values
for acceptance. Each iteration tries the combined
direction at gains 1, 1/2, 1/4, 1/8 and 1/16 from the same baseline. Failed trials
are rolled back. Exhausting the iteration or backtracking budget returns the
best accepted settings with an unmet-goal status, so a caller can proceed to
the next section. Missing or invalid selected BPM readings, including in a trial,
are fatal; trial failures restore the baseline before raising an error.
The correction loop leaves errors and nonlinear strengths fixed.

`thread_trajectory` advances the endpoint in 2 km increments, with the last
section ending at ring end. Each acquisition starts at the septum and reads all
BPMs up to its endpoint. After each section, only correctors strictly after its
last BPM remain available. This freezes upstream corrections while retaining
the unused corrector immediately following that BPM, even if it lies before
the previous tracking endpoint. The fixed response is rebuilt for each new
section and its SVD is reused within the section. Boundaries with no new BPMs
are skipped, but the final range to ring end is always tracked. The result
reports `completed` when the pass finishes; `converged` separately indicates
whether every section met the RMS goal. Earlier optimizer objects are not
stored in the result, only scalar summaries and the final trajectory.

`close_trajectory` varies only the final 2 km of correctors, targeting BPMs in
that last first-turn window and the first 2 km of turn two. It tracks continuously
from injection without a reset. The nominal response includes the extra tune
advance for second-turn observations; targets distinguish repeated visits with
`at=(bpm_name, turn_index)`. Zero-response rows remain excluded, and all acquired
readings remain mandatory. Acceptance uses the unnormalized sum of squared
target readings, giving equal weight per reading. The goal is 50 um RMS separately
for each window and plane. Limits are 30 iterations, `rcond=1e-10` and gains
down to 1/1024. An unmet goal retains the best accepted settings; invalid readings
stop the run after restoring a failed trial's baseline.

The script then attempts periodic `twiss4d(chrom=False)` from a zero orbit guess,
even if RMS goals were missed. Success saves `threaded.json` and `orbit_guess.json`;
failure saves accepted trims to `partial_correctors.npz` and raises an error.
`turn_boundary.npz` records both visits, target masks and before/after readings;
`turn_boundary.png` shows the two windows. The present sequence does not yet
include the prototype's full-pass refinement between local threading and closure.

## Experiments

Ad-hoc experiments, their runners, logs and result files belong under
`experiments/`, which is excluded from Git. Keep each experiment in a subfolder
with its input/settings provenance and a result summary.

## Analyze the corrected machine

Analysis scripts load `response_api_class/machine.json` and construct clean
vs corrected comparisons. They save standalone results and show plots by
default. For interactive plotting, start IPython and run:

```python
%matplotlib
%run 003_analyze_after_correction.py
# or
%run 004_da_ma_6d.py
```

- [`003_analyze_after_correction.py`](003_analyze_after_correction.py) compares
  on-momentum beta functions and scans orbit, beta functions, and tunes versus
  momentum offset in 4D. Results go to `analysis/momentum_scan/`. Failed or
  unreached scan points are retained as NaNs.
- [`004_da_ma_6d.py`](004_da_ma_6d.py) performs 6D DA/MA tracking from the septum
  with active RF and independent mean-radiation tapering for each machine.
  `RADIATION_MODEL` selects mean or quantum radiation. Results normally go to
  `analysis/da_ma_6d/`; suppressing arc-dipole b4 selects `analysis/da_ma_6d_b4_off/`.


## Code and documentation

| File | Responsibility |
| --- | --- |
| [`error_recipe.py`](error_recipe.py) | Error specifications, sampling, installation, and BPM alignment. |
| [`correction_workflow.py`](correction_workflow.py) | Clean reference preparation, correction sequencing, error ramp, accepted state, and rollback. |
| [`correction_optimizer.py`](correction_optimizer.py) | Shared optimizer interface with module-specific metrics and goals. |
| `corr_orbit.py`, `corr_optics.py`, `corr_coupling.py` | Orbit, normal optics/dispersion, and coupling/vertical-dispersion correction. |
| `corr_tune.py`, `corr_chromaticity.py`, `corr_second_order_chrom.py` | Tune and chromatic corrections. |
| [`response_builders.py`](response_builders.py) | Analytical orbit, normal-quadrupole, and skew-quadrupole responses. |
| [`tests/`](tests/) | Focused installation, response, workflow, and analysis checks. |

Read the [response-matrix note](doc/response_matrices.pdf) for the equations,
signs, units, knob mapping, and numerical derivatives. Its appendices explain
Gauss–Legendre integration and optics propagation within quadrupoles.

## Tests

With the thread settings above, run:

```sh
python -m pytest -q tests
```

These tests include finite-difference checks of analytical responses and checks
of state restoration and correction-knob installation. They do not run the
full FCC-ee correction or the DA/MA scans.

