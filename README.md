# FCC-ee Xsuite tuning

Installation of misalignments and multipolar imperfection followed by correction
for the FCC-ee lattice using Xsuite. The workflow starts from a clean lattice,
installs reproducible errors and correction knobs, then corrects through a
beta squeeze or an error-strength ramp. Separate analysis scripts compare clean
and corrected optics, dynamic aperture (DA), and momentum-dependent survival (MA).

The correction covers horizontal and vertical orbit, phase advances,
dispersion, transverse coupling, tunes, and first-order chromaticity.
The scripts expose their configuration and intermediate objects for interactive
inspection.

The code is based on the material available in the
[FCC-ee optics tuning WG meetings](https://indico.cern.ch/category/18470/).

## Environment

Install the production Xsuite package in your Python environment:

```sh
pip install xsuite
```

This branch additionally requires the portable-response API from the local
Xdeps branch `dev/portable-response-svd` (editable installation).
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
and `kqf2.p`). The standalone `000_install_errors.py` utility loads this model
and writes a machine with errors for inspection. Commissioning instead loads
the matched nominal lattice from `large_beta_optics/optics/` directly in `101`
or `101b`; neither needs the output of `000`.
The [large-beta optics workflow](large_beta_optics/README.md) uses the same
local lattice inputs.
Auxiliary `ssxt` sextupoles use the error recipe's existing “other arc element”
tolerances; SF/SD-specific trim-coil errors remain restricted to SF/SD magnets.
Systematic field errors follow the aperture parity in the
[August magnet tables, slides 9–10](https://indico.cern.ch/event/1721388/contributions/7241892/attachments/3332620/5970546/260826_tuning.pdf#page=9).
Adjacent arcs alternate apertures: even normal and odd skew systematic terms
reverse in dipoles; odd normal and even skew terms reverse in quadrupoles.
Arc 0 keeps the recipe's left-aperture dipole signs, so systematic b4 alternates
between +0.5 and -0.5 units. Random samples and their sequence are unchanged.
Saved error metadata records `systematic_sign_convention='aperture_parity_v1'`.
Machines prepared with the previous sign convention must be regenerated;
updating the installer does not modify existing JSON files.
Settings such as the random seed, correction tolerances, and ramp increments
are near the top of the scripts or in the corresponding `corr_*` module.
Input and output paths are resolved relative to the scripts.

| Script | Result |
| --- | --- |
| [`100b_prepare_responses.py`](100b_prepare_responses.py) | Prepare shared response matrices/SVDs once for the beta squeeze. |
| [`101_correct.py`](101_correct.py) | Install errors and knobs, thread, clean the orbit, squeeze beta*, and polish. |
| [`101b_correct_error_ramp.py`](101b_correct_error_ramp.py) | Install errors and knobs, ramp error/nonlinear strengths at nominal beta*, and polish. |
| [`110_analyze_after_squeeze.py`](110_analyze_after_squeeze.py) | Compare clean/corrected optics and scan tunes and coupling versus momentum. |
| [`111_da_ma.py`](111_da_ma.py) | Track dynamic aperture and momentum-offset survival. |
| [`112_equilibrium_emittance.py`](112_equilibrium_emittance.py) | Estimate equilibrium emittances with quantum-radiation tracking. |
| [`113_injection_efficiency.py`](113_injection_efficiency.py) | Track an off-energy booster bunch and measure injection survival. |

The old `001`--`004` scripts have been retired. `101b` supplies the error-ramp
use case with the same observables and correction engine as `101`. Both save
`final_machine.json` on success; use that file as the input to `110`/`111`.

## Error ramp with the commissioning correction engine

`101b_correct_error_ramp.py` is an alternative to the beta-squeeze script. Both
prepare their machine in memory from the nominal lattice, using the shared
`machine_preparation.prepare_machine()` function. Set `INPUT`, `SEED` and `START`
at the top of either script. There is no separate `100` step or intermediate
`prepared.json` file.
`101b` selects beta-star scale 1 through `OpticsScan`, skips threading and uses
`ErrorRampWorkflow` with the same `CommissioningCorrection` as `101`.

The correction settings in the two scripts use the same observables, targets
and gain trials: phase advances and horizontal dispersion, coupling RDTs and
vertical dispersion, orbit and tunes. `101b` disables random readout noise on
orbit, coupling RDTs and phase advances; installed machine errors and BPM
offsets/rolls remain active. `101` keeps its configured measurement noise.
Q' stays disabled during the error ramp. Final polishing tightens C-minus to
3e-4 and enables Q' with a 0.1 tolerance in each plane. There is no second-order chromaticity correction.

`ErrorRampWorkflow.run()` visibly owns the progression and rollback:

1. Zero correction trims and build clean responses/SVDs once at full nominal
   nonlinear strength, then set errors and nonlinear strengths to zero.
2. Clean the starting orbit and choose the fixed orbit penalty.
3. Propose a higher common error/nonlinear fraction; extrapolate accepted
   correction trims by the fraction ratio, excluding Q' family trims that
   already scale through `on_nonlinear`.
4. Clean the orbit, compute periodic `twiss4d(chrom=False)`, then run the shared
   coupling/optics correction with inner orbit and tune correction.
5. Accept only if all enabled goals pass. Otherwise restore all trims and both
   strength switches and halve the increment. Measurement RNGs are not rewound.
6. At full strength, run the same final coupling polishing with Q' as `101`.

The initial increment is 0.0125, the maximum 0.10 and the minimum 1e-5. An
accepted step requiring at most three correction passes grows the next increment
by 1.25. A retry below the minimum raises with the last accepted machine restored;
polishing does not start. Unexpected errors and interrupts also restore a ramp
trial before propagating. Polishing retains its endpoint and reports
`polishing_incomplete` if it does not converge, as in the beta-squeeze workflow.

Both scripts expose `line`, `workflow`, `combined_correction`, `twiss` and `report`
at module scope. They save `final_machine.json` on completion, or
`partial_machine.json` for incomplete polishing, under separate directories:
`experiments/commissioning/` for `101`, `experiments/error_ramp/` for `101b`.
The report remains in memory; there are no intermediate checkpoints or reloads.
Set `INPUT` in the common `110_analyze_after_squeeze.py` and `111_da_ma.py` to
either output to compare their chromatic properties and tracked acceptance.

```sh
python -u 101b_correct_error_ramp.py
```

## Live progress viewer

Start the local viewer in a separate terminal:

```sh
python progress_viewer.py
```

Open **http://127.0.0.1:8765**, paste the simulation output folder into
**Run folder**, and click **Monitor** (or press Enter). The viewer follows
`progress.jsonl` inside that folder. Absolute paths, `~/...`, and paths relative
to this repository are accepted. The folder can be selected before the log
exists; the page waits for it automatically. The selected folder is kept in the
URL, so you can bookmark it or open different folders in separate tabs.
The **Workflow** dropdown still offers **Error ramp · 101b**, **Beta squeeze · 101**,
and any runs supplied on the command line. Run either correction script normally, including with
IPython `%run`. Both scripts now automatically write `progress.jsonl` in their
`OUTPUT_DIR`; no terminal redirection or viewer imports in the IPython session
are needed. A simulation already running older code needs to be restarted to
publish this feed.

To follow concurrent runs, give each simulation a separate `OUTPUT_DIR` and
open each folder in its own browser tab. Optionally, add named dropdown entries
when starting the server:

```sh
python progress_viewer.py \
  --run seed_12407=experiments/my_batch/seed_12407/progress.jsonl \
  --run seed_12408=experiments/my_batch/seed_12408/progress.jsonl
```

Select the seed in the dropdown, or open
`http://127.0.0.1:8765/?run=seed_12407` directly. The viewer only reads the files;
closing the browser or stopping the viewer does not stop the simulations.

The HTML/JavaScript dashboard shows accepted and proposed machine settings,
accepted/rejected steps, current correction stage, observable histories relative
to their actual configured targets, gain-trial decisions and recent Python log
messages. It distinguishes reaching nominal settings from completing final
polishing. During initial correction, the current-trial box shows the starting
beta scale (or error fraction). The initial-orbit RMS plot updates at every
cleanup iteration, then continues after each outer iteration through the
squeeze or error ramp and final polishing. Its final point is the retained
machine. An adjacent corrector-RMS plot follows the same history in µrad; horizontal/vertical dispersion
share one plot with their respective targets. The coupling/optics plots
include initial correction, updating after each outer iteration. These displays
use existing readings without extra measurements or noise draws. The C-minus
target tightens on screen when polishing starts. Readouts
from rejected trials remain labelled as trial measurements; they do not advance
the accepted machine setting. Charts retain 2,000 outer iterations, the attempt
table 500 steps and the live log 300 messages; the JSONL file retains all records.

For a different output directory or a saved run:

```sh
python progress_viewer.py --file experiments/my_run/progress.jsonl --port 8765
```

The server uses only the Python standard library and binds to localhost. The
viewer has no machine controls and never calls Twiss or takes machine snapshots.
Closing the browser, freezing its display or stopping the server does not stop
correction. A quiet feed is explicitly reported as uncertain: it can mean a long
calculation or a stopped IPython run. Exceptions printed only to the terminal
are not automatically captured as Python log messages.

`progress_log.py` attaches a standard logging handler; workflow progress uses
small structured fields on the existing log messages. It flushes each JSONL
record so the viewer can follow it immediately. Every script run replaces that
output directory's previous feed, and the viewer detects the new run automatically.
Use separate `OUTPUT_DIR` values for concurrent runs. The progress file is a
monitoring record, not a machine checkpoint or a reload mechanism.

### Off-momentum correction in 101

`RUN_OFF_MOMENTUM_CORRECTION = True` enables an additional optics correction
after successful nominal polishing, before saving the final machine and running
the tracking checks. Set it to `False` to keep the previous correction sequence;
`RUN_CHECKS` is independent. Incomplete nominal corrections skip this stage.

`off_momentum_settings = OffMomentumSettings(...)` controls the fit. Defaults
use δ = −1%, −0.5%, 0, +0.5%, +1%, up to 14 iterations, and existing normal
quadrupole trims within 500 m of the four IPs, together with the two tune and
four arc-chromaticity knobs. No new lattice knobs are installed. At nonzero
momentum offsets, BPM-to-BPM phase advances in both planes, horizontal dispersion
and both tunes are fitted to the clean lattice at the same momentum. Explicit
off-momentum beta-beating and IP-beta targets are omitted. The on-momentum
constraints, including beta beating and IP beta functions, remain unchanged.
The off-momentum BPM selection and observable weights are retained. This is a
model-based correction using noiseless Twiss observables; it does not simulate
additional BPM measurements.

The default `response_mode='hybrid'` uses analytical thick-quadrupole responses
for the off-momentum optics blocks. On-momentum constraints and global knob
columns use finite differences. Analytical blocks are checked with numerical
probes along two leading response directions, a fixed random direction and
the proposed correction direction. A block falls back to finite differences
when its relative discrepancy exceeds `analytical_tolerance` (20% by default).
Use `response_mode='numerical'` for a fully numerical calibration. Analytical
responses neglect some coupled-orbit and sextupole feed-down effects; agreement
along these probes is a screening criterion, not a bound on every matrix entry.

Every trial uses actual Twiss calculations and must decrease the weighted
objective while preserving on-momentum tune/chromaticity limits, coupling,
orbit, beta/phase optics and dispersion bounds. Rejected steps are rolled back;
the response is updated from accepted steps. The calculation runs on a separate
line and transfers only accepted trim values. A failed or interrupted stage
retains its input machine. Injection and cooling are subsequent independent
checks; they do not select the correction or trigger a tracking-based rollback.

`OUTPUT_DIR / 'off_momentum_correction'` contains the input machine snapshot,
initial calibrated response in `response.npz`, and `summary.json` with settings,
input hash, response validation, trial decisions, timing, initial/final optics
and knob values. The original nominal-correction `report` and `twiss` describe
the pre-stage result; `off_momentum_report` describes this stage and `line`
contains the retained final machine.

The progress viewer follows reference scans, response calibration and fallback,
and optimization trials. It shows the instantaneous retained objective,
accepted steps, rejection reasons and before/after optics at every fitted
momentum. The tune columns and tune-error plots show signed differences from
the clean lattice at the same momentum, with zero as the target. Older logs
without these reference differences show missing values rather than absolute
tunes. This panel precedes the log; post-correction checks remain at the
bottom. Restart the viewer server and reload the browser after updating it.

Historical validation with the former objective (including off-momentum beta
and IP-beta targets) on the saved seed-321 machine: the hybrid stage took 337 s
and used numerical fallback at the two negative offsets. Vertical beta beating at −1%
fell from 66.4% to 13.7%. With the former machine-dependent launch, the subsequent
50-particle, 500-turn injection screen retained 40/50 particles (80%, versus
4% before this stage); cooling reached
0.355 pm with 28.9% shrinkage. The wider ±1.5% scan resolved 27/31 points,
leaving gaps at −1.3%, −1.4%, −1.5% and +1.5%, so its overall check status is
`needs_attention`. These are single-seed validation results, not acceptance
thresholds or a guarantee for other corrected machines.

### Post-correction checks in 101

After saving the retained machine, `101_correct.py` now runs three checks on
independent analysis lines and saves them under `OUTPUT_DIR / 'checks'`.
Execution order is injection survival, momentum scan, then emittance damping.
Set `RUN_CHECKS=False` to disable them. `check_settings = CheckSettings(...)`
near the top controls the scan, particle count, turn counts and cooling target.
Both tracking checks add a circular aperture of radius 0.025 m at the tracking
start (`septum.p`), centred on the design orbit x = y = 0. It is checked on the
first passage and every turn; existing apertures are retained. Configure it with
`CheckSettings(aperture_radius=...)`. Each tracking result records `start_aperture`.
The correction `report` and `line` retain their original meaning; `check_report`
contains the separate check outcomes. Checks also run on a retained
`partial_machine.json` when final polishing did not converge.

- `injection_efficiency/`: runs the same calculation as 113, with 50 particles
  for 1000 turns at −1.17%. Saves survival and loss details, plots and JSON.
  Uses fixed clean nominal off-momentum launch optics, centered on the actual
  machine's off-energy orbit. `CheckSettings(injection_nominal_input=...)`
  overrides the nominal reference file; by default it uses the clean Z lattice.
  No injection pass/fail threshold is imposed.
- `momentum_scan/`: 27 points over −1.3% to +1.3%, with radiation and RF kicks
  off. Saves Qx, Qy, C−, reached offsets and errors in NPZ/JSON and PNG/PDF plots.
  Each branch follows its closed orbit independently; unresolved points remain
  gaps, and an incomplete scan is explicitly reported.
- `emittance_damping/`: 50 particles, 1000 turns with quantum radiation, RF and
  tapering. Horizontal/longitudinal emittances start at the radiation-Twiss
  equilibrium values. A centered, covariance-matched Gaussian sample sets the
  initial vertical covariance eigenemittance to 0.5 pm. The mean over the final
  50 turns must be at least 15% smaller. Any particle loss invalidates this
  check. Saves per-turn moments in HDF5/NPZ, final particles, result JSON and
  PNG/PDF plots. This is a short cooling screen, not an equilibrium measurement.

`checks/summary.json` records all outcomes, configuration and input hash.
A failed check does not undo correction or prevent the other checks from
running; interrupts are recorded and propagated. The default eight-thread
tracking requires the conda clang (`export CC="$CONDA_PREFIX/bin/clang"`);
`CheckSettings(tracking_threads=0)` selects serial tracking.

The existing progress viewer shows a **Post-correction checks** panel with
pending/running/final states, point/turn progress and live numerical curves.
Tune plots subtract each plane's on-momentum integer part for readability;
saved tunes retain their full values. The cooling card shows the final-window
mean and shrinkage; injection shows the surviving count and fraction. Overall
completion waits for these checks, and correction convergence remains visible
separately from incomplete scans, failed computations or a cooling target not
met. Restart `progress_viewer.py` and reload the browser after updating it.
Existing feeds without check events continue to display normally.

## High-beta commissioning

The commissioning workflow starts with full errors and nonlinear
strengths. `101_correct.py` loads the nominal lattice, installs errors with
`SEED = 12345` and zero-valued correction trims, then continues directly into
threading and correction. Radiation is off and cavity settings are unchanged.
The shared preparation function does not compute Twiss or perform correction;
the script selects the initial optics through `OpticsScan`.
Second-order chromaticity knobs are not installed in this workflow.
The line is cycled to `START = 'septum.p'` before correction.

`100b_prepare_responses.py` remains separate: it prepares its own machine and
computes the response cache once, before `101`. The cache is independent of the
machine-error seed and can be reused for subsequent runs:

```sh
python -u 100b_prepare_responses.py
python -u 101_correct.py
```

`100b` computes the six clean responses (horizontal/vertical orbit, coupling,
phase optics, tunes and Q') and their weighted SVDs. It does no threading or
correction and draws no measurement noise. `OPTICS_INDICES` selects scan points
49, 44, 39, 34, 29, 24, 19, 14, 9, 4 and 0: every fifth scan point,
plus the nominal endpoint. The eleven points have about 15.1% reductions
in beta* (12.3% for the last interval). Raw matrices and SVD factors occupy
about **12.5 GiB**
in `experiments/response_cache/`; only the current point is loaded by `101`.
The factors are read-only memory maps. The cache contains numerical arrays and
JSON, not machine snapshots or pickled optimizers, and is shared across seeds.

Both scripts obtain fresh settings from `commissioning_settings.py`; edit response
weights there before running `100b`. `101` checks the nominal reference optics,
observable/knob ordering, active selections and weights against the cache.
A mismatch raises a configuration error rather than treating it as a failed
squeeze step; rerun `100b` after fixing incompatible model settings. Regenerate
the cache after changing the lattice, response formulas or response-building
settings. Measurement noise and correction stopping
thresholds that do not change response weights do not require regeneration.
`101b` prepares its own models.

Earlier validation with the eight-point cache on seed 12411: all seven cached
squeeze steps were accepted on the first attempt and final polishing completed at `C_minus=1.97e-4`. Total runtime
was 235 s including loading/saving, with 2.89 GiB peak RSS. Model setup took
5.7–7.5 s per cached point, versus about 32 s to calculate a point. The eight-point
cache took 288 s to prepare once. The run explicitly checked that cached builds
performed no response calculations or SVD decompositions. Its log, report and
final machine are in `experiments/cached_responses_20261207/seed_12411/`.

With every fifth scan point and adaptive snapping, seed 12417 completed all four
squeeze attempts without rejection or cache misses: 5 → 3.600 → 2.200 → 1.140 → 1.
Final polishing reached `C_minus=1.88e-4`; total runtime including loading/saving
was 185 s, with 2.43 GiB peak RSS. Cached model setup took 5.8–6.0 s per point.
The eleven-point cache occupies 12.55 GiB and took 433 s to prepare in this run.
Logs, report and the saved machine are in `experiments/cache_snapping_20261208/seed_12417/`.

`101_correct.py` uses `OpticsScan(OPTICS_DIR)` to select the largest available
beta scale and apply its nominal strengths before computing `reference_twiss`.
The same scan supplies all subsequent squeeze settings; no initial optics
filename is hard-coded.
It threads in successive 2 km sections, corrects the turn boundary,
checks the closed orbit, then continues through orbit cleanup, coupling/optics
correction and the beta squeeze. Before threading, it computes clean
reference optics with errors and orbit trims temporarily off and `chrom=False`,
restores both switches, and then tracks
one particle from zero. Acquisitions suppress RF kicks; aperture checks are off
for local threading and on for turn-boundary correction. They apply the installed BPM offsets and rolls to the
readings. The `threading_result` and `closure_result` objects retain the trajectories, readings
and correction histories in memory. Script-level exceptions propagate directly.
Each invocation prepares a fresh machine with the script's configured error seed.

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

After threading and clean model preparation, `OrbitCleanup.run(co_guess=...)`
acquires the initial orbit using `twiss4d(only_orbit=True, chrom=False)`.
An orbit-search failure stops the workflow. `101` computes full Twiss
after orbit cleanup; if it fails, it tries the tune grid described below before
starting combined correction. The present sequence does not yet include the
prototype's full-pass refinement between local threading and closure.

Run the complete commissioning sequence (with the response cache already prepared):

```sh
python 101_correct.py
```

`101_correct.py` is the single entry script; the former `102` and `103` scripts
have been removed, and preparation from the former `100` is now included.
Set `INPUT`, `SEED`, `START`, `OPTICS_DIR` and correction constants at its
top. It prepares the machine once and executes in the script namespace
for `%run` in IPython, with no argument parser or main/run function. The threading
objects (`reference_twiss`, `threading_result`, `closure_result`) and the subsequent
`optics_scan`, `measurement_rngs`, `workflow`,
`combined_correction`, `result` and `report` remain inspectable.

The script defines one `settings` object with `orbit`, `coupling`, `optics` and
`tunes` groups. Each group holds its optimizer parameters and trial controls;
for example, `settings.coupling.gains` lives alongside the coupling tolerances
and SVD cutoff. Optics settings also hold phase-noise configuration and IP names.
Shared controls (`alternate_tunes`, iteration limits and beta-step reductions)
live directly on `settings`. The workflow passes this same object to model
preparation and fixed-optics correction. The actual orbit weight selected during
cleanup is retained as `workflow.orbit_corrector_strength_weight`; the configured
fallback in `settings.orbit.corrector_strength_weight` stays unchanged.

Phase comments separate threading, turn-boundary correction, measurement setup
and commissioning. The script runs the whole sequence without checkpoint,
resume, automatic plotting or file-output machinery. Timing and progress use Python logging, configured once in `101_correct.py`.
`LOG_LEVEL = logging.INFO` shows phase summaries and squeeze decisions; use
`logging.DEBUG` for individual gain trials and fixed-weight orbit details.
Each module logs its own work; the workflow logs squeeze decisions and its outcome.
Reports and retained machine states stay in memory. Preparation timing is logged
by `CommissioningCorrection` during construction; cleanup and Twiss-search timing live in their own result reports.

## Initial closed-orbit cleanup

`101_correct.py` continues from threading in memory. It computes the clean
reference, builds the orbit, coupling, phase-optics, tune and Q' responses, and
computes all six SVDs. Initial cleanup then acquires the closed orbit without
requiring full Twiss on the erroneous machine. Threading responses remain
local to `101`. The same `OrbitCleanup` object is used for initial orbit cleanup
and correction at the initial beta, so its matrices and SVDs are reused.
Each new beta destination gets its own clean reference and prepared responses.

`orbit_cleanup.OrbitCleanup` follows the prototype specification:

- Use shared BPM readings and total orbit trims. Keep errors and
  nonlinear strengths fixed. Initialize each orbit-only search from the last
  accepted closed orbit.
- Minimize the sum over both planes of `sum((b/bpm_scale)**2) +
  corrector_strength_weight * sum((theta/kick_scale)**2)`, with `bpm_scale=50e-6` m and
  `kick_scale=100e-6` rad. These are fixed normalization scales,
  not measurement uncertainties or hard bounds; lambda is the dimensionless
  corrector strength weight.
- Reuse the ordinary orbit optimizers' **two SVDs across all weights** via the
  spectral regularization formula. No augmented matrix or extra SVD cutoff.
- Accept only a finite, strictly decreased objective. Starting outside the BPM
  bounds (100 um RMS per plane, 2 mm peak), allow intermediate states that reduce
  the largest RMS/limit or peak/limit ratio. Once inside, every accepted trial
  must stay inside. Destination cleanup must finish inside before optics
  correction starts. No tune guard. Restore rejected trials, including failed
  orbit searches, and halve the gain down to 1/128.
- At fixed weight, stop on exhausted backtracking, a small absolute objective
  change, or 15 attempted iterations. A change is small when
  `abs(J_after - J_before) <= relative_tolerance * J_before` and both states
  satisfy the outer BPM bounds. Keep improving trials and restore worsening
  ones. The default relative tolerance is 1e-6; `101_correct.py` uses 1e-2
  with noisy readouts. The preferred 50 um RMS target does not itself stop a
  fixed-weight stage early.
- Start lambda at 1e-3; increase by decades up to 100 while stage endpoints
  meet 50 um RMS per plane. After a miss, refine the logarithmic bracket to
  <=0.1 decades. Limits: 12 weights and 90 total attempted iterations.
- Consider the input and every accepted state. Prefer minimum squared total
  trims among target-meeting states. Otherwise prefer the smallest worst-plane
  RMS within the outer bounds, breaking ties by trim norm. Start every weight
  from the best retained state, restoring it on completion or interruption.
- Usable stalls and missed preferred targets are nonfatal. If none is usable,
  the cleanup object retains the input and reports not ready; `101` stops with an error.

`workflow.orbit_cleanup_result` exposes `ready` and `corrector_strength_weight`
directly, and retains the selected orbit state and its report, including
corrector strength weights and trials. `workflow.initial_twiss_result` holds the
subsequent full-Twiss check and optional tune-rescue result.

`OrbitCleanup.correct_orbit_at_fixed_weight(orbit=..., corrector_strength_weight=...)`
provides fixed-penalty orbit correction for subsequent commissioning stages.
Supply a retained orbit measurement, or omit it and pass `co_guess` for a fresh
acquisition. The corrector strength weight is explicit. Reuse the same
`OrbitCleanup` object to reuse its two response SVDs. Correction runs even below 50 um RMS, stopping at the
fixed-weight solver endpoint (at most 15 iterations by default). It leaves that
endpoint installed and returns `orbit` and `report`, including `report['ready']`
for the 100 um RMS / 2 mm peak bounds. By default it does not select a
minimum-trim candidate, and leaves initial cleanup's `best_state` unchanged.
Initial cleanup uses this same method with `select_best=True` to retain candidates
while its outer `run()` method searches weights.
Both `run()` and `correct_orbit_at_fixed_weight()` accept `require_ready=True`
to raise `ValueError` when their retained endpoint is outside the BPM bounds.
This does not require the preferred 50 um target. The default is `False`, so
callers such as the weight search can inspect an unusable endpoint without raising.
Commissioning enables this flag for initial cleanup and subsequent orbit corrections.
Interruption restores the last accepted orbit trims and propagates the exception.
The calling workflow owns full-Twiss validation and acceptance/rollback of the
combined magnet and orbit changes. `101` uses this operation for its baseline
and every coupling trial.

## High-beta combined correction

`101_correct.py` creates a `CommissioningWorkflow` that owns initial
orbit cleanup, correction at the starting beta, and the adaptive squeeze to
nominal. There is no separate initial coupling pass. At every optics point,
`CommissioningCorrection` alternates coupling and phase-optics correction, with
inner orbit and tune correction enabled from the first coupling iteration.
Both C- and vertical-dispersion goals apply from the start. Errors and nonlinear
strengths remain fixed.

The orbit weight comes from the initial cleanup's selected state, falling back
to `settings.orbit.corrector_strength_weight = 1e-3` if that state has no selected weight. All six
response SVDs are prepared before cleanup and reused for the initial correction.
If the first periodic `twiss4d(chrom=False)` fails, `find_stable_twiss` tries the
nine-point tune scan with spacing `settings.tunes.scan_step = .05`.
Commissioning passes `require_stable=True`: if no point has valid full Twiss,
the search restores its input trims and raises `ValueError`, stopping before squeezing.
The scan report remains at `workflow.combined_correction.tune_correction.report`.
With the default `require_stable=False`, the method instead returns `twiss=None`.

The code has three levels:

| Module / class | Responsibility |
| --- | --- |
| `correction_with_orbit.py` and the `corr_*` classes | One correction stage: gain trials, inner orbit/tunes and joint trim rollback. |
| `commissioning_correction.py`: `CommissioningCorrection` | Alternate stages at fixed nominal optics and check all goals on one retained state. Construction builds the responses and SVDs. |
| `commissioning_workflow.py`: `CommissioningWorkflow` | Initial cleanup and correction, then propose beta destinations, accept or retry, and retain the last accepted point. |

`optics_scan.py` interpolates nominal strengths. The `run()` method shows the
initial orbit cleanup, tune rescue, initial correction and adaptive beta loop
directly, separated by phase comments. Each squeeze attempt explicitly applies
the proposed nominal strengths, prepares models, cleans the orbit, corrects,
then accepts or restores the previous point. `CommissioningCorrection` is constructed
directly after applying each nominal optics setting. Final coupling polishing
reuses the nominal endpoint object. The `chromaticity` stage is enabled
at squeeze destinations and throughout final refinement, after on-momentum goals pass.

Set constants in the script and run it with Python or IPython. `line`, `workflow`,
`result`, `twiss` and `report` stay in the script namespace. Inspect
`workflow.combined_correction` for the fixed-optics correction and its prepared
`reference_twiss`, `orbit_cleanup`, `coupling_optimizer`, `optics_optimizer` and
`tune_optimizer` and `chromaticity_optimizer`. Each optimizer retains its cached SVD at `response.svd`. Inspect
`workflow.orbit_cleanup_result`, `workflow.initial_twiss_result` and `workflow.initial_correction_result` for
startup diagnostics. Cleanup results retain readings and reports, but not the
optimizers, so initial response matrices and SVDs can be released when preparing
the next beta point. After a rejected destination, `workflow.accepted_twiss` and the line describe the
last accepted point; `workflow.combined_correction` describes the
last attempted destination.

`corr_coupling.CouplingCorrection` remains independently usable with optional
orbit and tune correction. It inherits trial handling from `CorrectionWithOrbit`.
It computes one tune-rescaled skew direction per iteration and tries gains from
1/2 through 1/512. Acceptance requires full Twiss, finite BPM readings, RMS
<=100 um per plane, peak <=2 mm, and a strictly lower unscaled RDT/Dy objective
after the enabled inner corrections. Rejection restores all participating trims.
C- is a stopping criterion and need not decrease on every accepted step.

## Shared observable measurements

Commissioning uses the common `Measurement` interface in `measurement.py` for
orbit, phase advances, dispersion, coupling RDTs and tunes. A measurement
extracts simulated observables, applies `_apply_systematics(data, twiss)` and
`_apply_noise(data)`, then retains the readings. These hooks are the extension
points for future instrument errors. They change readout data, not the lattice
or the source Twiss table.

`101_correct.py` enables independent Gaussian readout noise: 1 um RMS per BPM
and plane (threading, turn boundary and closed orbit), and 1.25e-3 RMS magnitude
per complex on-momentum RDT (`f1001`, `f1010`). Each RDT component therefore has
standard deviation 1.25e-3 / sqrt(2). BPM offsets/rolls and the existing 1e-4-turn
phase-advance noise remain active. Tune, dispersion and `c_minus` readouts
remain exact. The orbit, coupling and phase RNGs are
independent, persist across optics points and are not rewound on rejection.
Noise is disabled by default in the measurement classes, preserving the
error-ramp workflow. Ideal references bypass readout noise without drawing it.

With this noise configuration, orbit cleanup stops on objective changes below
1%. The following historical comparison used the now-removed chromatic-coupling
stage (half gain, up to 40 passes), machine-error seed 12398 and the script's noise seeds:

| Orbit stopping rule | Full experiment time | Final-stage passes | Result |
| --- | ---: | ---: | --- |
| Relative tolerance 1e-3 (0.1%) | 548.0 s | 31 | Converged |
| Relative tolerance 5e-3 (0.5%) | 488.7 s | 23 | Converged |
| Relative tolerance 1e-2 (1%) | 385.9 s | 14 | Converged |
| Earlier three-sigma rule | 375.5 s | 16 | Converged |

The original noisy setup took 949.1 s without converging in its ten final
passes. These are single-seed comparisons; physical tolerances, noise
amplitudes and response models are unchanged.

`OrbitMeasurement` lives in `corr_orbit.py`; the other readouts live in
`beam_measurements.py`. `PhaseOpticsMeasurement` composes phases, Dx and tunes;
`CouplingMeasurement` composes RDTs, Dy, tunes and C-. They share dispersion and
tune measurement objects, so each acquisition samples these observables once.

```python
measured_optics = combined_correction.phase_measurement.from_twiss(twiss)
acquisition = measured_optics.acquisition
measured_coupling = acquisition.get(combined_correction.coupling_measurement)
measured_tunes = acquisition.get(combined_correction.tune_measurement)
measured_orbit = acquisition.get(combined_correction.orbit_measurement)
```

`run(co_guess=...)` computes an explicit `twiss4d()` and starts a new acquisition;
`from_twiss(twiss)` starts one using existing optics. `acquisition.get(...)`
reuses that acquisition's retained readings. Acquisition is lazy: reading orbit
or tunes does not draw phase noise. Request readings that depend on live BPM
alignment or trim settings before changing the machine. Treat returned arrays
as read-only. Keep the source Twiss available through `.twiss` for physical
calculations and diagnostics.

Correction stages take `.correct(measured=..., ...)`, and use those readings
for directions, acceptance and goals. Rejected trials restore the accepted
readings without rewinding noise. `from_twiss(reference, ideal=True)` bypasses
both perturbation hooks for clean targets. Each reading carries an
`uncertainty` mapping of standard deviations, separate from correction weights;
the existing optics acceptance still uses its phase-only variance model.

## Phase-optics measurement and response

`101` prepares `phase_measurement`, `optics`, `tunes` and their SVDs alongside
the orbit and coupling models. It then repeats coupling and optics correction
directly after orbit cleanup and the full-Twiss check. Both stages use optional inner orbit
and tune correction, handled by `CorrectionWithOrbit`. There is no dedicated
tune step in the outer loop.
Inspect `workflow.combined_correction.optics_correction`, its retained measurement,
`twiss`, direction and trial history in IPython. The fixed-optics coordinator's
`result` describes its last complete pass; its `coupling_result` and
`optics_result` retain the latest individual stage results. Inner tune reports
are under `trial['tunes']`. The outer workflow report nests the initial
correction under `initial.correction` and destination corrections under
`attempts[i].correction`.

```python
tune_correction = corr_tune.TuneCorrection(line=line, tune_optimizer=tunes)
optics_correction = corr_optics.OpticsCorrection(
    line=line, optics_optimizer=optics, orbit_correction=orbit_cleanup,
    tune_correction=tune_correction)
result = optics_correction.correct(
    measured=measured_optics, max_iterations=1,
    gains=settings.optics.gains, noise_margin_sigma=settings.optics.noise_margin_sigma,
    alternate_orbit=True, orbit_corrector_strength_weight=weight,
    alternate_tunes=True, tune_gains=settings.tunes.gains)
```

All three correction classes accept `orbit_correction=None` and default to
`alternate_orbit=False` on `.correct()`. With alternation disabled, trials are
measured and evaluated without orbit cleanup or BPM-bound gates. A supplied
orbit object remains unused; the flag can change between calls. Enabling it
requires that object and an explicit `orbit_corrector_strength_weight`. `101` enables
orbit alternation for coupling and optics. Reports record the flag; `orbit_ready` and the
orbit weight are `None` when alternation is disabled.

Coupling and optics also accept an optional `tune_correction` and expose
`alternate_tunes=False` on `.correct()`. Enabling it requires a prepared
`TuneCorrection` object. `tune_gains` defaults to the main trial gains; `101`
supplies 1 through 1/256 explicitly. `settings.alternate_tunes = True` enables it in the
combined loop, including its first coupling iteration.

`CorrectionWithOrbit` in `correction_with_orbit.py` owns the baseline, fixed
directions, gain backtracking, optional orbit/tune adjustments, joint rollback
and trial history. After a main correction and orbit cleanup, it calls
`TuneCorrection.correct(max_iterations=1, alternate_orbit=False)`. This reuses
the existing tune response, SVD and backtracking implementation. The parent
checks its own objective and final BPM bounds only after that adjustment.
A tune stall retains the post-orbit state for the combined acceptance test.
Rejected trials restore main, orbit and tune trims together and retain the
accepted measurement without rewinding its RNG. Interruption inside the tune
helper propagates to the parent, which restores the accepted complete state.
Preparation, stage sequencing and saving stay in the script. The numerical
`CorrectionOptimizer` remains separate from the correction controller.

`corr_optics.PhaseOpticsMeasurement` measures adjacent-BPM phase advances in
both planes, including the last-to-first pair, together with BPM horizontal
dispersion and tunes. It sorts the supplied BPM names into ring order. Phases
are in turns; the closing pair includes the full tune. Supply a caller-owned
NumPy RNG and `noise_std`; `101` uses `settings.optics.phase_noise_std = 1e-4` and a separate
`settings.optics.phase_noise_seed = 12346`.

Each acquisition adds independent Gaussian noise directly to every phase
advance and plane. Tune, dispersion and clean-reference values remain
noise-free. Advance errors are not constrained to sum to zero. Call
`from_twiss(twiss)` once for an acquisition and reuse the returned snapshot for
the direction, metrics and stopping checks. `run(co_guess=...)` acquires a new
explicit `twiss4d(chrom=False)` and snapshot. Evaluations never redraw noise;
rollback must retain the baseline snapshot and leave the RNG stream advancing.

`build_phase_optics_corr_optimizer` in `corr_optics.py` takes the prepared
measurement, explicit interaction-point names and script-defined settings.
It uses the installed individual normal-quadrupole trims. Its analytical
response integrates phase, dispersion and tune derivatives through thick
quadrupoles; model preparation does not track, probe knobs or draw noise.

The objective uses phase residuals scaled by `1e-4` turns, dispersion residuals
weighted by `3e3` per metre, and tune residuals scaled by `1e-5`. Phase and
dispersion terms are averaged over BPMs. Phase-pair amplitude weights are five
when the pair spans an IP or its starting BPM is within 500 m of an IP,
otherwise one. `101` supplies the four main IPs explicitly. There are no beta,
alpha or dedicated IP targets in this optimizer.

`optics.correction_direction(measured_optics)` returns physical `dk1` increments
without changing the machine, using the cached SVD with cutoff `1e-5`. It scales
the entire direction to keep every increment within `0.5 m^-2`.
`compute_metrics` returns phase RMS/max, dispersion RMS, tune errors, the
objective and its estimated variance from the snapshot's phase noise and actual
weights. At zero configured noise that variance is zero. Combined acceptance
requires objective improvement greater than three times the square root of
the summed baseline/trial variances, after orbit cleanup and any inner tune
adjustment. The goal requires phase RMS below `3e-4` turns, phase
maximum below `1e-2` turns, horizontal-dispersion RMS below 1 mm and both tune
errors below `1e-5`.

Each stage skips an already satisfied goal. Otherwise it cleans its baseline
at the retained orbit weight and attempts one direction with backtracking.
Coupling uses gains 1/2 through 1/512; optics and inner tunes use 1 through 1/256.
A trial computes explicit `twiss4d(chrom=False)`, corrects orbit to the
fixed-weight endpoint, remeasures, and optionally adjusts tunes. The complete
endpoint must pass the BPM bounds. Coupling requires strict decrease of its
unscaled RDT/Dy objective; optics uses the noisy phase/Dx/tune objective and
its three-sigma margin. Tunes remain in the optics objective and goal.

`corr_tune.TuneCorrection` wraps the existing two-family optimizer. The inner
call skips already acceptable tunes; otherwise it tries one direction with
backtracking and requires a strictly smaller squared tune error. It has no
phase or BPM gate and performs no further orbit cleanup: the parent checks the
complete trial afterward. Its model remains a clean two-family forward-
difference response with `h=1e-7 m^-2` and no SVD truncation. The class can still
be used independently; `101` shares it between the initial stability check and
the inner correction steps.

`TuneCorrection.scan(co_guess=..., tune_step=.05)` provides a startup
rescue when full Twiss is unavailable. It tries all nine combinations
of predicted tune offsets `{-0.05, 0, +0.05}` in the two planes, using the prepared
tune response/SVD to convert them to family trims. Each trial starts from the
same original trims and closed-orbit guess and calls `twiss4d(chrom=False)`.
Among successful trials it retains the one minimizing the squared tune distance
from the nominal reference. This scan performs no orbit cleanup or separate BPM
gate. If every point fails, it restores the original trims and returns
`twiss=None`, with status `no_stable_point`. Interruption or an unexpected error
also restores the input. The returned report records every trial and the selected
index. `TuneCorrection.find_stable_twiss(co_guess=..., tune_step=.05)` first
tries the current machine and calls this scan only after a full-Twiss failure.
`CommissioningWorkflow` uses that entry point during fresh startup. Resume and
later beta destinations do not invoke the tune scan.

In the earlier rescue experiment for seed 12346, every point at spacing 0.01
failed full Twiss. Spacing 0.05
gave three successful points and selected the predicted offset `(0, +0.05)`,
with measured tunes `170.172878 / 138.079293`. Continuing from that state,
initial coupling stalled but the combined loop with inner tune correction
converged in six passes. The subsequent squeeze reached nominal optics and
all on-momentum goals. This separate rescue test leaves the unchanged-workflow
seed batch's startup failure recorded as a failure.

The initial point allows `settings.initial_max_iterations = 40` coupling/optics passes;
each squeeze destination allows `settings.max_iterations = 10`.
In this loop, coupling requires both `abs(c_minus) < 0.003` and Dy RMS below
3 mm. These limits live on `coupling_optimizer.c_minus_tol` and
`coupling_optimizer.dy_rms_tol`. `CouplingCorrection.correct()` uses the
optimizer's goal with `min_iterations=0` so satisfied stages can be skipped.
After every pass, the script checks coupling, phase/Dx, tunes and BPM bounds
on the **same final state**, including disturbances caused by inner tuning.
A stalled stage does not prevent the next stage from running. The loop stops
on simultaneous convergence, unchanged knobs over a full pass, its iteration
budget, a stage failure or interruption. Each stage retains its last accepted
endpoint; unexpected exceptions propagate after restoring that endpoint.

Optics snapshots retain their noise draw through evaluation and rollback.
Tune backtracking uses noise-free Twiss tune observables. If its retained
Twiss changes, the parent optics stage acquires a new phase snapshot from that
Twiss, without another tracking calculation. If the tune helper skips or stalls,
it keeps the post-orbit snapshot. Coupling-to-optics handoff likewise acquires a
new snapshot only when the returned Twiss changes. The phase RNG is never rewound.

`workflow.initial_correction_result` retains the initial fixed-optics correction report,
Twiss and actual noisy before/after measurements. The `on_momentum_ready` flag
refers only to orbit, coupling, dispersion, phases and tunes. At squeeze
destinations, `all_targets_met` also requires the Q' goal.

The earlier independent coupling -> optics -> tunes sequence stalled after five
passes for seed 12345: useful optics steps were rejected because temporary tune
errors dominated the objective. Inner tune correction addresses that acceptance
ordering while retaining the same response models, weights and tolerances.
In the earlier run with a separate initial coupling pass and inner tunes enabled,
this seed reached all on-momentum goals in four
outer passes: phase RMS `1.21e-4 / 1.73e-4` turns, Dx RMS 0.289 mm, Dy RMS
1.66 mm, `abs(c_minus)=2.54e-4` and tune errors below `4e-6`. The repeated loop
took 29.9 s, and the former `102` run took 130.7 s including loading/saving.
All five SVDs were prepared upfront and reused. Chromaticity readiness is still
outstanding, so this result is not yet marked ready for the squeeze.

Before integrating the squeeze into the former `102`, the direct-entry workflow converged
for seeds 12345, 12346 and 12352 in six, seven and six outer passes respectively.
Seed 12346 used the automatic 0.05 tune scan. Complete former `102` script times were
134.3, 223.7 and 199.5 s with two concurrent workers; these are not isolated
speed benchmarks. The follow-up squeeze for 12346 and correction for 12357 were
stopped by the user; the planned fresh seed 12360 was not started. Logs and
reports are under `experiments/direct_commissioning/`.

## Beta squeeze with endpoint chromaticity correction

`CommissioningWorkflow.run()` sets `combined_correction.enabled.chromaticity = True`
for squeeze destinations and final coupling polishing. Startup leaves Q'
correction disabled.

The Q' stage reuses `corr_chromaticity` and the four existing sextupole-family
trims. Its fixed clean-model response uses central differences of `1e-4 m^-3`,
`delta_chrom=2e-4` and SVD cutoff `1e-8`. `ChromaticityMeasurement` supplies
noise-free `dqx`/`dqy` through the shared acquisition interface. Settings live in
`settings.chromaticity`; the active tolerance belongs to `chromaticity_optimizer`.

After on-momentum goals pass, one Q' direction is tried with gains from 1 to
1/256. The first finite reduction of the squared Q' residuals is accepted;
these trials do not run inner orbit or tune correction. All goals are then
rechecked, and the outer loop repairs any disturbed on-momentum observables
before another Q' attempt. A destination is accepted only when all goals pass
together; rejection restores sextupole trims along with the other machine knobs.
The per-destination report retains chromaticity errors, trials and stage timing.
Final convergence requires on-momentum and Q' goals to pass together. `chromaticity_checked` records whether final Q' readings were available;
`squeeze_chromaticity_checked` records checks at accepted squeeze endpoints.

The following two historical benchmarks included the now-removed chromatic-coupling
stage; their timings do not describe the current workflow.

Before enabling Q' during final refinement, seed 12398 with the configured
orbit/RDT/phase noise completed in 356.1 s
(357.7 s including experiment reporting, 2.75 GiB peak RSS). All four squeeze
destinations passed; each needed one full-gain Q' trial, about 1.6 s, with
absolute residuals below 0.0014. The last destination needed three outer passes
before its Q' step. Polishing then took one pass and chromatic coupling seven,
ending at `abs(C_minus)=1.903e-4` and `abs(g_minus)=0.02703`.
The saved endpoint's Q' errors were `+0.01063 / -0.34541`: vertical Q' drifted
outside the 0.1 tolerance during the final stages where its correction was disabled.
That drift motivated keeping Q' active through final refinement. Logs, report, machine and independent
endpoint measurements are under `experiments/squeeze_chromaticity_20261204/seed_12398/`.

With Q' enabled throughout final refinement, the same seed completed in 384.6 s
(386.0 s including experiment reporting, 2.80 GiB peak RSS). Final refinement
converged in ten passes, taking 96.4 s. One additional full-gain Q' correction
was needed on pass nine. All goals passed together: Q' errors
`+0.000828 / +0.000229`, `abs(C_minus)=1.283e-4` and `abs(g_minus)=0.03695`.
Logs, report and saved machine are under
`experiments/final_chromaticity_20261205/seed_12398/`.

After threading, `101` runs orbit cleanup, initial correction, the full squeeze
and coupling polishing in one `CommissioningWorkflow.run(...)` call. A failed initial correction
stops before squeezing. The initial correction uses exactly the same coordinator
as later points, with a larger iteration budget and optional startup tune rescue.
Q' is corrected at each squeeze destination, after the on-momentum goals pass.
Q' correction remains enabled during polishing.

`beta_star_scale` is the nominal multiplier of both horizontal and vertical
beta* at all four IPs. Scale 1 corresponds to approximately 9 cm / 0.8 mm;
scale 5 corresponds to 45 cm / 4 mm. It selects/interpolates nominal strengths;
actual beta functions can differ because of errors and correction trims.
The Python API uses `beta_star_scale` and `next_log_beta_step`; the optics scan
and in-memory reports use `beta_factor` and `next_log_step`.

The saved 50-point optics scan spans scheduled beta factors 1 to 5. The squeeze
linearly interpolates the saved absolute nominal strengths, carries all accumulated
correction trims, and keeps errors and nonlinear master strengths at one.
It evaluates each destination; it does not track during the magnet ramp.
The workflow uses the original adaptive step proposal, then optionally snaps it
to the nearest cached beta* within 10% of that target. Only points numerically
below the current accepted beta* are eligible, so snapping cannot undo the squeeze
or leave it at the same point. Points already attempted from this accepted machine
are excluded; accepting a new machine clears those exclusions. If no point qualifies,
the original target is kept and its models are computed without saving them.
The next step is adapted using the actual logarithmic step after snapping.
A destination gets up to ten correction passes with unchanged
phase, orbit, coupling, dispersion and tune thresholds, plus Q' errors below
0.1 in each plane relative to the clean reference at that optics setting.

`CommissioningCorrection.build_optimizers(settings=..., measurement_rngs=...)` builds the
clean reference, measurement actions, optimizers and all six SVDs. Construction
calls it automatically; calling it again rebuilds the models for the installed
nominal optics and reconnects their correction stages. It takes the line, settings and measurement RNGs, and constructs all
measurement actions internally without acquiring the installed-machine orbit.
Its shared `orbit_measurement` is used by both orbit optimizers, cleanup and
combined readiness checks. The workflow retains all measurement RNGs across optics
points, so rebuilding measurement actions does not restart the noise streams. After model preparation restores
the machine, the workflow passes `co_guess` to initial orbit cleanup or the
destination fixed-weight orbit correction. Construction does not perform correction;
`CommissioningCorrection.correct()` runs the same coupling/optics loop
used at every beta point, with inner orbit and tune correction. At each new destination, `CommissioningWorkflow` releases the previous
models before building replacements; all responses are reused within a
destination. Passing `responses=...` loads the saved raw matrices and SVD factors
instead of calculating them. Reference Twiss and measurement objects are still
constructed for the current line. Cache entries use the public Xdeps
`ResponseMatrix.to_dict(include_svd=True)` / `optimizer.set_response(data)` API.
Each correction builder accepts `response=...`, either a raw matrix or a portable
response dictionary including its SVD. Orbit weights are set before installation,
so no separate SVD-restoration pass or private Xdeps-field manipulation is needed.
Later changes to weights/active selections still invalidate the SVD normally.
The earlier local cache metadata was converted to this format without recomputing
its numerical arrays; regenerate other caches with `100b` when updating.

`CommissioningWorkflow` starts with a 30% reduction, increases a successful
logarithmic step by 1.5 after at most four correction passes, and caps proposed
reductions at 50%. Snapping may change the actual reduction slightly. It restores
the last accepted nominal strengths and **all** correction trims after failure
and halves the failed logarithmic step. The minimum retry reduction is 1%.
Three consecutive failed orbit corrections stop a direction's backtracking;
six failures over a destination reject it. Ordinary objective rejections do not
count as orbit failures. These budgets apply only to squeeze trials. Phase-noise
RNG progress is never rolled back. If the next retry would fall below the
minimum step, the squeeze raises `RuntimeError` with the last accepted machine
restored; polishing does not start. Startup failures propagate. During a squeeze attempt, unexpected
errors and Ctrl+C propagate after restoring the last accepted machine.

The squeeze limits are `settings.max_consecutive_orbit_failures = 3` and
`settings.max_orbit_failures = 6` in `commissioning_settings.py`. Each correction call
counts its own failures and returns `orbit_failures` and `stop_reason` in its
report. `CommissioningCorrection.correct()` adds the counts across coupling
and optics and passes the remaining allowance to each stage. Exhausting the
total returns `status='failed'`, `stop_reason='orbit_failure_limit'`; it does
not raise a budget exception. A consecutive limit stalls only the current
direction, allowing the next stage to run. The workflow handles the failed
destination through its ordinary rollback and step reduction.
Initial correction omits both limits, whose default is `None`.
Destination baseline cleanup failures reject the destination immediately;
failure counts for the subsequent combined correction are in
`attempt['correction']['orbit_failures']`.

At nominal beta, final coupling polishing sets
`combined_correction.coupling_optimizer.c_minus_tol = 3e-4` and calls its usual `correct()` method
for at most 40 iterations, configured in `settings.polishing`. Both `correct()`
and `evaluate()` use the coupling optimizer's current goal. All other tolerances, the
selected orbit weight and the endpoint responses/SVDs are reused. The tighter
coupling tolerance remains on the object afterward. As in initial correction,
the squeeze-specific orbit-failure limits are omitted. The combined correction
handles an endpoint already meeting the target through its ordinary stage goals.

Both commissioning workflows pass `orbit_only_if_needed=True` during final
polishing. Coupling and optics trials keep the orbit trims and existing readings
when both planes already meet the preferred 50 um RMS target and the peak bound.
Otherwise they run the usual fixed-weight orbit cleanup. This avoids disturbing
a good orbit in response to BPM noise; all final readiness checks remain active.
The option defaults to `False`, preserving initial correction, squeeze and ramp behavior.

This first implementation keeps the existing combined RDT/dispersion objective
and stage acceptance rules; it does not implement the specification's separate
coupling-driven trial/recovery algorithm. The workflow directly adopts the
returned polishing state, without comparing it with the squeeze endpoint or
adding a separate rollback policy. Internal correction trial rollback remains
in place. Phase-noise RNG progress is never rewound. A non-converged refinement
is reported as `polishing_incomplete`; nominal beta can still have been reached,
and the final state may miss on-momentum readiness criteria.

`report` contains the attempt history, correction reports, achieved beta scale,
readiness metrics and timings. The initial point is under `initial`; later
proposals are under `attempts`; `polishing` holds the combined correction report
directly, including its `status` and `on_momentum_ready` flags.
`workflow.polishing_result`, `result.twiss` and the top-level metrics describe
the final retained endpoint, evaluated with the tighter coupling tolerance.
An exception leaves the accumulated diagnostics available on `workflow`, but
does not finalize the summary report or return a result.
`combined_correction.enabled` holds the coordinator switches: `coupling=True`,
`optics=True`, and `chromaticity=False` by default. Individual correction objects
have no enable flag; a direct `.correct()` call always runs them. After each
pass, `on_momentum_ready` reports the ordinary goals; `all_targets_met` checks
all enabled stage goals, while always requiring orbit and tune readiness.
The workflow enables Q' correction during squeezing and final polishing.

Chromatic-coupling correction and its skew-sextupole knob installation have
been removed. Commissioning finishes with coupling polishing and Q' correction.
Saved diagnostic experiments remain available under `experiments/` and `analysis/`.

No checkpoints are written or reloaded. To follow a run from the terminal:

```sh
mkdir -p experiments/commissioning
python -u 101_correct.py > experiments/commissioning/run.log 2>&1
```

In another terminal, use `tail -f experiments/commissioning/run.log`.

The integrated workflow, then in `102`, was checked end to end on seed 12345. Initial
correction took six passes and reproduced the pre-refactor final metrics exactly.
The squeeze reached nominal in five accepted steps from six proposals; all
on-momentum goals passed. The workflow took 408.8 s (438.3 s for the full process),
with peak physical footprint 3.51 GiB. The run and memory logs are under
`experiments/commissioning_architecture/`. Chromaticity remains unchecked.

The earlier separate-squeeze seed-12345 experiment reached factor 1 in 312 s including loading (296 s
inside the squeeze controller). The first 5 -> 3.5 trial failed the baseline
orbit bounds; the accepted path was 5 -> 4.1833 -> 3.2014 -> 2.1433 -> 1.1740
-> 1. Each accepted destination required one correction pass. Across the six
trials, response preparation took 162 s, correction 45 s, and accepted-step
checkpoint writes 51 s. Entry preparation/checkpointing accounts for another
36 s. All 35 SVDs (entry plus six destinations) were built in preparation, and
weak-reference checks confirmed that previous destination SVDs were released.
Final phase RMS was `1.26e-4 / 1.52e-4` turns, Dx/Dy RMS 0.303/2.38 mm,
`abs(c_minus)=8.91e-4`, and absolute tune errors below `1.6e-8`.
The experiment log and checkpoint are in `experiments/squeeze_no_chroma/`.

## Closed-orbit correction interface

`corr_orbit.OrbitMeasurement` is a shared action for both planes. Its `run()`
uses `line.twiss4d(only_orbit=True, chrom=False)` and returns an `xt.Table`
with `name`, `bx`, `by` columns, scalar correction-trim readbacks and a
closed-orbit particle as metadata. BPM
offsets and rolls are applied inside the simulated readout, without noise.
`from_twiss(tw)` converts an existing current-machine Twiss table without
tracking; the legacy workflow uses this path.

```python
measurement = corr_orbit.OrbitMeasurement(line)
orbit = measurement.run()
optimizers = [corr_orbit.build_orbit_corr_optimizer(
    line, reference, plane=plane, measurement=measurement, orbit=orbit,
    settings=orbit_settings) for plane in 'xy']

# One proposed correction; the caller owns acceptance and rollback.
for optimizer in optimizers:
    optimizer.run_lstsq(action_results={measurement: orbit})
trial = measurement.run()
```

Copy `DEFAULT_ORBIT_CORR_SETTINGS` to define `orbit_settings`. Its optional
`corrector_weight` (metres/radian) adds a penalty on total correction trims:
`mean(bpm_readings**2) + corrector_weight**2 * mean(corrector_trims**2)`.
The default is zero, preserving unregularized correction. Positive weights
add zero-strength targets and an identity response block. Both targets and
diagnostics use the same BPM readings; the response remains the clean-model
Green function, without installed BPM errors. The solver reuses its SVD while
the response, weights and active selections remain fixed. The stopping goal
is still BPM RMS. This fixed-weight interface remains available; initial cleanup
uses the separate spectral weight search described above.

## Coupling correction interface

The commissioning script defines its settings and passes them explicitly:

```python
settings = copy(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS)
settings.dispersion_weight = 10.  # m^-1
settings.c_minus_tol = 0.003
settings.dispersion_rms_tol = 0.003
optimizer = corr_coupling.build_coupling_corr_optimizer(
    line=line, reference=reference, observation_names=bpm_names,
    settings=settings)
```

Supply BPMs in `observation_names`; each BPM has equal weight. The default SVD cutoff is `rcond=1e-6`.
Build using clean reference optics at the current beta setting. The response
comes directly from analytic formulas, with no tracking probe or discrepancy
gate. Model preparation and restoration of errors and trims belong to the caller.

After restoring the erroneous machine and measuring it with
`twiss4d(chrom=False, co_guess=...)`:

```python
measured = optimizer.measurement.from_twiss(twiss)
direction = optimizer.correction_direction(measured, rescale_tunes=True)
objective = optimizer.objective(measured)
metrics = optimizer.compute_metrics(measured)
coupling_goal_met = optimizer.goal(measured)
```

The direction is an array of integrated skew-strength increments in
`optimizer.vary` order. It rescales the complex RDT residuals by the ratio of
current/reference resonance denominators and leaves dispersion unchanged.
It reuses the nominal response SVD without tracking, changing knobs, or modifying
the measured Twiss table. The objective is the unscaled mean of
`abs(delta_f1001)**2 + abs(delta_f1010)**2 + (10 * delta_dy)**2` with the
settings above. The combined workflow requires both `abs(c_minus) < 0.003` and
BPM vertical-dispersion residual RMS below 3 mm from the first iteration. There
are no separate RDT or IP completion gates. `CouplingCorrection.correct()` and
its `CorrectionWithOrbit` parent own trial gains, orbit cleanup, acceptance and
rollback. `CommissioningCorrection` owns the alternating stage sequence and
passes `min_iterations=0` so an already-satisfied stage can be skipped.

Each optimizer owns its active stopping tolerances. Settings initialize them;
changing a tolerance later changes the goal without changing objective weights,
responses or cached SVDs. `CouplingCorrection` delegates its stopping check to
`optimizer.goal()`, and `CommissioningCorrection.evaluate()` combines the
individual optimizer goals. No tolerance is copied onto either wrapper or
passed to its `correct()` call.

The coupling builder initializes C-minus and Dy RMS limits from the supplied
settings. These are its stopping criteria in both workflows; RDTs remain in
the correction objective, with no separate RDT/IP gates.
Phase optics similarly owns `phase_rms_tol`, `phase_max_tol`,
`horizontal_dispersion_rms_tol` and `tune_tol` on its optimizer. The tune
optimizer already owns `tune_tol`. Orbit cleanup's RMS/peak machine-acceptance
bounds remain on the cleanup settings, separately from optimizer stopping goals.

## Experiments

Ad-hoc experiments, their runners, logs and result files belong under
`experiments/`, which is excluded from Git. Keep each experiment in a subfolder
with its input/settings provenance and a result summary.

## Analyze a commissioned machine

`110_analyze_after_squeeze.py` and `111_da_ma.py` mirror the prototype analysis
scripts for the current commissioning output. Both default to the successful
seed 12401 from `experiments/robustness_final_chromaticity_20261205/`; change
`SEED` or `INPUT` near the top to select another saved machine. They run at
script scope, so their measurements and results remain available in IPython.

```python
%matplotlib
%run 110_analyze_after_squeeze.py
# or
%run 111_da_ma.py
```

- **110:** on-momentum phase, beta, dispersion, tune, chromaticity and IP
  diagnostics; clean/corrected tunes and **C-minus versus momentum offset**
  over ±1%. Failed or unreached Twiss points remain NaN, with errors recorded.
  Results are in `analysis/commissioning_seed_12401/momentum_scan/`, including
  `momentum_scan.npz`, `summary.json` and PNG/PDF plots. The NPZ includes
  `c_minus` and `clean_c_minus` on the saved `delta` grid.
- **111:** a preliminary 300-turn dynamic-aperture map and an initial-momentum
  offset versus transverse-amplitude survival map at `septum.p`. The pilot
  reports an approximate runtime before the full scans. Results are in
  `analysis/commissioning_seed_12401/da_ma/`, with particle losses, launch
  coordinates and PNG/PDF comparison plots. `RUN_SCANS=False` runs only the
  preparation and pilot. This is a survival map, not a local Touschek momentum
  acceptance or lifetime calculation.

Particle-tracking scripts 111, 112 and 113 use the same 2.5 cm radius circular
aperture at the tracking start. `APERTURE_RADIUS` controls its radius in metres.

Scripts 110 and 111 use explicit `twiss4d()` calls, radiation and RF kicks off. Each clean
comparison starts from the same saved machine, retaining nominal optics and
nonlinear strengths while disabling errors and every installed correction
switch. The corrected copy retains its saved strengths; no correction or
radiation tapering is applied. Physical orbit and noiseless optics diagnostics
are independent of the simulated correction readout noise. The input machine
is not overwritten.
Eight-thread tracking requires an OpenMP-capable compiler. In the local `py313`
environment, select it before starting Python/IPython with
`export CC="$CONDA_PREFIX/bin/clang"`; Apple's system compiler does not accept
`-fopenmp`. Setting `TRACKING_THREADS=0` uses serial tracking instead.

### Injection efficiency

Run `%run 113_injection_efficiency.py` after correction. Set `SEED`/`INPUT`
at the top; the default is `experiments/commissioning_1977/final_machine.json`.
The script tracks **50 particles for 1000 turns** and reports the surviving
fraction (2 percentage points per particle). These are screening settings,
not ESRF's documented particle/turn counts.

The Z-pole booster bunch has geometric emittances 0.12 nm horizontally and
10 pm vertically, RMS momentum spread 0.038%, and RMS bunch length 2.43 mm.
Its centroid momentum offset is -1.17% relative to the synchronous orbit at
`septum.p`, following the ESRF v108 full off-energy injection study
([December 2026 slides, pp. 15 and 21](https://indico.cern.ch/event/1756784/contributions/7384376/attachments/3392966/6096785/LCC_tuning03122026.pdf#page=15)).
The offset is configurable; the script does not recalculate septum clearance.

The saved errors and correction trims are retained. RF compensation and
magnet tapering are performed in memory, then a mean-radiation 6D synchronous
orbit is computed. Momentum continuation with Xtrack's `method='5d'` finds
the off-energy launch orbit and optics: x, px, y, py and delta close, while
zeta may slip. This requires the local Xtrack version supporting 5D Twiss.
A separate clean lattice supplies the **fixed nominal off-momentum optics**.
`NOMINAL_INPUT` defaults to `large_beta_optics/optics/fccee_z_lcc_nominal.json`.
It is independently compensated/tapered and continued to −1.17% relative to
its synchronous orbit. Its W matrix defines the Gaussian transverse modes
and transverse–longitudinal correlations, with independent physical zeta/delta
spreads. The resulting physical coordinate offsets are translated onto the
tracked machine's off-energy orbit. The tracked machine's W matrix does not
rematch the injected beam. The samples are not truncated or recentered.
With the same nominal file and random seeds, both sides of a correction
comparison therefore receive the same distribution relative to their orbits.
The reference particle energy, mass and charge must agree between lattices.
Tracking uses quantum radiation and RF at the synchronous-machine settings;
no longitudinal closure shift is applied to the tracking map.

Efficiency means survival for the requested turns, not a demonstrated
long-term capture probability. A circle of radius 2.5 cm centred on x = y = 0
is added at `septum.p` for tracking; particles outside it are lost. The input
apertures and global tracking limit are retained. This single aperture does not
model the chamber around the ring or septum interception; no injection bump or
beam-beam interaction is included. Older results without `start_aperture` did
not include this additional limit. Preparation failures produce a failed
summary with no efficiency, rather than a misleading zero-efficiency result.

Outputs under `INPUT.parent / 'injection_efficiency'` include `summary.json`,
`launch_optics.npz`, `injection_tracking.npz`, `final_particles.json`, and
PNG/PDF survival plots. The tracking archive retains initial/final coordinates,
particle IDs, loss states, turns and element names in launch order. The summary
records `launch_version=2`, `launch_optics_source='nominal'`, the nominal file
and hash, and initial RMS beam sizes. In `launch_optics.npz`, `W_matrix` and
`tunes` describe the nominal launch; `closed_orbit` describes the tracked
machine's injection orbit. Separate `machine_W_matrix`, `machine_tunes`,
`nominal_closed_orbit` and continuation arrays preserve both references.
The viewer labels nominal launches and legacy machine-dependent launches.
Older saved results are unchanged and should not be compared as if their
launch recipe were identical. The summary is updated every 25 turns.
Set `SHOW_PLOTS=False` for batch use. As for 111/112,
OpenMP tracking requires the conda clang compiler; set `TRACKING_THREADS=0`
for serial tracking.

### Equilibrium emittance from tracking

Run `%run 112_equilibrium_emittance.py` to analyze
`experiments/commissioning_12348/final_machine.json` (change `SEED` or `INPUT`
at the top). This analysis enables RF and synchrotron radiation, compensates
RF energy loss and tapers the magnets in memory. It retains the saved errors
and correction trims, without rerunning correction or modifying the input.
Unlike the 4D scans, it explicitly computes **6D radiation optics**.

A Gaussian bunch of 50 particles starts at half the three linear equilibrium
emittances, using the radiation Twiss W matrix to include dispersion and coupling.
One of the slowest amplitude damping times is discarded, then another one is
sampled: two damping times total. The controls are at the top of the script.
The monitor stores bunch moments every turn, without individual particle
histories. Every 25 turns, the script prints the mean of the per-turn emittances
in that block, with the Twiss estimates in parentheses. Saved data and the final
estimate use all recorded turns.
After each 25-turn block, `monitor.save_to_file()` appends the newly recorded
statistics to `emittance_progress.h5` using Xtrack's native HDF5 output
(requires `h5py`). Read `turns` and `stats/beam/gemitt_y` to plot vertical
emittance in metres while tracking is still running. Each new run initializes
the file afresh.

Xtrack's `BeamStatsMonitor` records the bunch moments and computes the three
normal-mode emittances from the symplectic eigenvalues of the 6D covariance.
No custom emittance estimator is used. The script also saves projected rms
emittances, which include coupling and dispersion,
energy spread, and bunch length. Particle loss stops the analysis rather than
silently reporting an emittance for the surviving subset. Collective effects
(including beam-beam and IBS) are not included.

Results are saved under `experiments/commissioning_12348/equilibrium_emittance/`:
`summary.json`, `emittance_tracking.npz`, `final_particles.json`, and PNG/PDF
evolution plots. The summary includes the linear radiation prediction and
separate estimates from the two sampling halves. Inspect the plateau and their
agreement; the script does not declare statistical convergence automatically,
and adjacent snapshots are correlated. Increase the sampling duration or bunch
size for better statistics. These defaults give a quick estimate: in the linear
model, starting at half equilibrium leaves a 0.9% deficit after two amplitude
damping times and about a 2.9% deficit averaged over the second damping time
for the slowest mode, before finite-particle fluctuations. The radiation setup follows the
[Xsuite synchrotron-radiation interface](https://xsuite.readthedocs.io/en/latest/synchrotron_radiation.html).

For seed 12401, all 21 momentum-scan points succeeded. Noiseless BPM beta-beating
RMS was 0.12% / 0.25% (x/y), with on-momentum `C_minus=1.55e-4`.
`C_minus` grew to 0.0835 / 0.0758 at −1% / +1% momentum offset. In the 300-turn
DA scan, all clean launches survived through the tested 20σ radius; all corrected
sampled angles survived through 12σ, with first losses at 14σ. DA survivors were
176/176 clean and 155/176 corrected. Momentum-offset/amplitude survivors were
390/572 clean and 252/572 corrected. These are preliminary grid results with
radiation/RF off, no aperture elements and the input's 1 m global tracking limit.
Logs and a compact result summary are under
`experiments/commissioning_analysis_20261205/seed_12401/`.

## Code and documentation

| File | Responsibility |
| --- | --- |
| [`error_recipe.py`](error_recipe.py) | Error specifications, sampling, installation, and BPM alignment. |
| [`correction_knobs.py`](correction_knobs.py) | Family offsets that survive optics loading, and the nonlinear-strength switch. |
| [`correction_with_orbit.py`](correction_with_orbit.py) | Shared correction loop, optional orbit alternation and combined trial rollback. |
| [`commissioning_correction.py`](commissioning_correction.py) | Clean-model preparation and coupling/optics correction at one nominal optics setting. |
| [`commissioning_workflow.py`](commissioning_workflow.py) | Initial orbit cleanup and correction, adaptive squeeze, acceptance and rollback between optics points. |
| [`optics_scan.py`](optics_scan.py) | Interpolation of nominal strengths along the saved beta scan. |
| [`100b_prepare_responses.py`](100b_prepare_responses.py), [`response_cache.py`](response_cache.py) | Precompute, validate and load matrices/SVDs at selected optics points. |
| [`commissioning_settings.py`](commissioning_settings.py) | Shared 100b/101 response weights and correction settings. |
| [`correction_optimizer.py`](correction_optimizer.py) | Shared optimizer interface with module-specific metrics and goals. |
| [`machine_preparation.py`](machine_preparation.py) | Shared lattice loading, seeded errors and correction-knob installation for `100b`, `101` and `101b`. |
| [`measurement.py`](measurement.py), [`beam_measurements.py`](beam_measurements.py) | Shared acquisitions, observable readouts and instrument-error hooks. |
| `corr_orbit.py`, `corr_optics.py`, `corr_coupling.py` | Orbit, normal optics/dispersion, and coupling/vertical-dispersion correction. |
| `corr_tune.py`, `corr_chromaticity.py` | Tune and chromatic corrections. |
| [`response_builders.py`](response_builders.py) | Analytical orbit, normal-quadrupole, and skew-quadrupole responses. |
| [`error_ramp_workflow.py`](error_ramp_workflow.py) | Adaptive error/nonlinear ramp using the shared commissioning correction engine. |
| [`progress_log.py`](progress_log.py), [`progress_viewer.py`](progress_viewer.py), [`viewer/`](viewer/) | Structured progress logging and a local read-only HTML/JavaScript dashboard. |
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

