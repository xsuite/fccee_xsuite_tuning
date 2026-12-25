# FCC-ee Xsuite tuning

Installation of misalignments and multipolar imperfection followed by correction
for the FCC-ee lattice using Xsuite. The workflow starts from a clean lattice,
installs reproducible errors and correction knobs, then corrects through a
beta squeeze or an error-strength ramp. The squeeze continues through IP waist,
chromatic Dy and coupling, and chromatic optics. A separate transmission
script tracks hybrid injection with beam-beam and quantum beamstrahlung.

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

This branch also requires the Xdeps portable-response API and
`Optimize.compute_lstsq_step` with `knob_regularization_weight` and
`knob_regularization_target`. Use the matching Xdeps checkout on
`dev/knob-regularization-weight` (editable installation).
Matplotlib is used for analysis plots, and IPython is useful for interactive
work.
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
and `kqf2.p`). Both `101` and `101b` load the matched nominal lattice from
`large_beta_optics/optics/` or its prepared reference and install errors in memory.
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
| [`100a_prepare_reference.py`](100a_prepare_reference.py) | Set the desired bare tune in the reference machine and squeeze optics. |
| [`100b_prepare_responses.py`](100b_prepare_responses.py) | Set the fixed taper and save clean 6D optics, global responses and SVDs across the squeeze. |
| [`100c_prepare_ip_responses.py`](100c_prepare_ip_responses.py) | Save radiating 6D and 5D optics and the waist response with its SVD and the chromatic Dy and coupling response. |
| [`100d_prepare_off_momentum_responses.py`](100d_prepare_off_momentum_responses.py) | Prepare the chromatic optics response once, with three workers. |
| [`101_correct.py`](101_correct.py) | Global correction, IP waist, chromatic Dy and coupling correction and chromatic optics with reload validation. |
| [`101b_correct_error_ramp.py`](101b_correct_error_ramp.py) | Install errors and knobs, ramp error/nonlinear strengths at nominal beta*, and polish. |
| [`110_transmission.py`](110_transmission.py) | Track hybrid injection with configurable optics, clearances and strong bunch. |

The old `001`--`004` scripts have been retired. `101b` supplies the error-ramp
use case with the same observables and correction engine as `101`. `101` saves `experiments/commissioning_<seed>/final_machine.json.gz`;
`101b` saves `experiments/error_ramp/final_machine.json`. Set `MACHINE` in
`110_transmission.py` to the desired output.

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
at module scope. `101` additionally writes the global-corrected machine and IP
stage results under `experiments/commissioning_<seed>/`. The alternative `101b`
workflow saves its retained machine under `experiments/error_ramp/` and does not
run the new IP stages. Set `MACHINE` in `110_transmission.py` to the chosen result.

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

### Shared correction loop and feedback

Global tune, coupling, optics, chromaticity, fixed-weight orbit and all three
IP corrections use [`Correction._iterate`](correction.py). Each stage prepares
its starting measurement in `correct()`. The loop asks the stage for a
physical direction from the retained reading, then calls
`scan_gains()`. Each gain starts from the same accepted settings. The first
accepted trial becomes the next starting point. A failed or interrupted
scan restores the retained settings, including any inner corrections.

To check a candidate against the retained reading without moving the line
or selecting a new reading, call `is_accepted()`. It returns a boolean by
default. For any correction, request the candidate details with

```python
keep, info = correction.is_accepted(candidate, correction.measured, return_info=True)
info['objective']  # weighted objective at the candidate settings
info['metrics']    # candidate optics or orbit diagnostics
```

Both keys are present even on rejection. A rejected waist point has
`metrics=None` because its decision needs only the objective. The gain scan
reuses an accepted candidate's metrics. Additional fields depend on the stage,
for example `noise_margin` for global optics and `failures` for chromatic fits.

The stage supplies the measurements, acceptance criteria and stopping rules.
For example, waist stops at its physical targets and can restart with a
measured response. Chromatic Dy and coupling can accept progress toward
feasibility and checks C− after the fit. The global controllers keep their
orbit failure budgets. Initial orbit cleanup and trajectory threading have
their own search policies.

After a fit, inspect any of these corrections in IPython with the same fields.

```python
correction.measured             # retained reading
correction.twiss                # Twiss for that reading, on momentum for IP scans
correction.orbit_tune_feedback  # inner controller, or None
correction.retained_knobs       # physical values in direction order
correction.retained_objective   # objective at the retained point
correction.retained_metrics     # stage observables at that point
correction.last_trial           # most recent gain tried, if any
correction.history              # one row per completed direction
correction.result               # summary of the last fit
```

Each history row has `iteration` (starting at zero), `accepted`, `accepted_steps`,
`objective`, `metrics` and `trials`. For example, two rejected gains followed by one
accepted gain produce one row and increment `accepted_steps` once. A declined
direction produces one rejected row. A fit that already meets its goal can
finish with an empty history.

Inspect an individual gain with `correction.history[-1]['trials'][-1]` when
the direction produced trials. Each entry has the same fields as
`correction.last_trial` and the trials returned by `scan_gains()`.

```python
for step in correction.history:
    for trial in step['trials']:
        print(trial['gain'], trial['accepted'], trial['objective'],
              trial['metrics'], trial['error'])
```

A failed measurement leaves the objective and metrics at `None`. A rejected
gain can still have a measured objective and diagnostics. The error is
`None` for ordinary rejections and successes. Stage-specific fields include
the waist residual and the predicted and measured C− values for skew trials.
Saved reports use separate dictionaries. Global reports put metrics under
`after`, orbit reports use `objective_after`, and waist progress saves only
the gain errors under `trial_errors`.

`result` contains `initial_objective`, `objective`, `attempts`, `accepted_steps`
and `stop_reason`. The initial objective is evaluated after baseline cleanup.
The global report keeps the incoming metrics in `report['before']`.
A direct `scan_gains()` updates the retained state and `last_trial` while
`history` and `result` describe the most recent `correct()` call. The scan
checks orbit failure limits and small orbit changes even without a report.
Restoring a parent snapshot also restores the inner histories and results.

[`OrbitTuneFeedback.correct()`](orbit_tune_feedback.py) runs the same
orbit and tune loop for global and IP trials. It returns the final reading
and one history row per pass. `GlobalOrbitTuneFeedback` and
[`IPOrbitTuneFeedback`](orbit_tune_feedback.py) supply the measurements and correction
steps. Both use [`OrbitCorrection`](orbit_cleanup.py) and
[`TuneCorrection`](corr_tune.py). Global feedback lets each controller
backtrack its own correction. IP feedback calls
[`apply_step(measured)`](correction.py) to install one full direction
from the saved trims. The feedback loop chooses when to remeasure and
checks the orbit and tunes together. The outer stage still decides whether
to keep the trial.

| | Global coupling and optics | IP stages |
|---|---|---|
| Orbit target | Zero BPM readings | Orbit at entry to the stage |
| Orbit readout | Aligned BPMs with configured noise | Lattice coordinates without noise |
| Orbit solve | Fixed penalty on total corrector strengths | No penalty, relative SVD cutoff 1e-8 |
| Tune target | Nominal tunes | Tunes at entry to the stage |
| Sequence | Optional orbit cleanup followed by one optional tune direction | Iterate orbit and tunes at the synchronous momentum before reading the trial |

The stopping rule follows the tolerances in `FeedbackSettings`.

* Global coupling and optics use one pass by default. The workflow builds
  a `GlobalOrbitTuneFeedback` for each stage using `settings.feedback` from
  [commissioning_settings.py](commissioning_settings.py). Both objects share
  the correctors and use their own stage's measurement.
* Waist and nominal probes aim for tune errors below 2e-9. They rerun orbit
  correction after each tune change, including the fifth and last allowed
  change. `IPSettings.waist_feedback` controls the live waist fit. Nominal
  probes always use the defaults in `IPFeedbackSettings`. The waist and
  nominal skew checks independently reject a final orbit RMS above 1 nm
  or an absolute tune error above 1e-7 in either plane.
* Both live chromatic stages use `joint_fit.feedback`. They require orbit
  RMS at most 1 nm per plane and tune errors at most 1e-6 on the same Twiss.
  After a tune change the loop reuses this reading if the orbit still passes.
  If either limit fails after five tune changes, the trial fails.

For example, this gives both chromatic stages one more tune step and
leaves nominal response preparation unchanged.

```python
from dataclasses import replace

joint_fit = replace(joint_fit, feedback=replace(joint_fit.feedback, max_tune_steps=6))
```

In IPython, inspect `correction.orbit_tune_feedback` for either kind of stage.
Its `history` describes the most recent trial, which may have been rejected.
For the retained IP point use `correction.measured.acquisition.iterations`.
The orbit and tune controllers retain the same synchronous Twiss, even
when the last tune adjustment needed no further orbit solve. Rejection
restores both inner readings and all trims without recomputing Twiss.

IP feedback binds the global responses at nominal beta star. Only the target
values change at stage entry, so both planes reuse their prepared SVDs.
`build_orbit_corr_optimizer(..., target_orbit=entrance)` takes a BPM reading
and matches the desired values by monitor name. Omitting the argument gives
the usual zero target. The nominal IP probes also run feedback.

### Joint IP correction and chromatic optics in 101

The default `101_correct.py` sequence is global correction → IP waist →
chromatic Dy and coupling → chromatic optics → conditional coupling recovery.
The local stages use mean radiation without beam–beam.
The workflow cycles the live line to `inj_kick1.1.p` before the waist fit,
keeping the magnet taper and cavity phases from injection. The nominal 6D
reference at this origin supplies the local momentum for the on-momentum 5D
Twiss and for the ±0.3% and ±0.6% offsets. Independent
reloads check the saved candidates without changing the live line.

Run `100b`, `100c` and `100d` once per compatible reference. The default
`101` loads the reference tables and checks the IP and chromatic optics responses
before installing the machine errors and correction knobs.

| Stage | Workflow method | Object after `%run 101_correct.py` |
| --- | --- | --- |
| [IP preparation](commissioning_workflow.py) | `CommissioningWorkflow.prepare_ip` | `workflow.line`, `workflow.ip_reference` |
| [IP waist](corr_waist.py) | `CommissioningWorkflow.correct_waist` | `waist_correction` |
| [Chromatic Dy and coupling](corr_chromatic_dy_and_coupling.py) | `CommissioningWorkflow.correct_chromatic_dy_and_coupling` | `chromatic_dy_and_coupling_correction` |
| [Chromatic optics](corr_chromatic_optics.py) | `CommissioningWorkflow.correct_chromatic_optics` | `chromatic_optics_correction` |
| [Conditional recovery](commissioning_workflow.py) | `CommissioningWorkflow.recover_coupling` | `workflow.recovery` |

[`CommissioningWorkflow.run`](commissioning_workflow.py) calls the stages in
this order. The workflow owns the live line, accepted settings and checkpoints.
The waist and chromatic Dy and coupling stages share `ip_report` and the
`ip_correction/` directory. Chromatic optics writes `chromatic_optics_report`
and the files under `normal_optics/`. Recovery starts with a separate line
loaded from the saved waist. It reuses the same stage methods for the refit.

[`IPReference`](ip_references.py) holds the nominal synchronous Twiss table,
off-momentum tables, BPM and IP indices and the 5D Twiss settings. The live
line and the independently reloaded checkpoints share this reference. Use
`workflow.ip_reference.twiss` for nominal optics and `workflow.accepted_twiss`
for the last accepted machine.

All three correction objects have the same entry point. For example, the waist
stage runs as follows.

```python
correction = build_waist_correction(
    self.line, self.ip_reference, feedback, initial,
    settings=settings, response=response, spec=spec)
progress = CorrectionProgress('waist', self.ip_dir, self.ip_report)
result = correction.correct(report=progress.record_iteration)
```

[`CorrectionProgress`](correction_progress.py) saves each iteration in
`progress.json` and sends an update to the viewer. The correction retains
its own `history` and `result` even when you call `correction.correct()`
without a reporting callback.

The builders bind the nominal response and the targets for the incoming machine.
Waist and chromatic optics run feedback before the first proposal. Chromatic Dy and
coupling starts from its retained entrance scan. The workflow writes checkpoints,
checks the reloaded candidates and selects the final machine. A successful
step in the fit can still be rejected during these checks.

`correction.measure()` runs feedback and reads a candidate. The accepted
reading stays in `correction.measured` until `correction.retain(candidate)`
selects a new one. After a rejected trial, `correction.restore(measured.acquisition)`
reinstalls the saved stage, orbit and tune trims without another Twiss or
measurement. Retaining a reading alone leaves the live line unchanged.

After `%run`, inspect the same quantities on any of the three controllers.

```python
correction = chromatic_dy_and_coupling_correction
correction.result                     # last fit, before independent reload checks
correction.history                    # one row per attempt, including rejections
measured = correction.measured
measured.acquisition.knob_values      # order follows correction.knobs
measured.acquisition.feedback_values  # order follows correction.feedback.names
measured.acquisition.iterations       # inner feedback history
correction.twiss                      # retained synchronous Twiss
feedback = correction.orbit_tune_feedback
orbit = feedback.orbit_correction
tunes = feedback.tune_correction
orbit.optimizers                      # horizontal and vertical responses
tunes.optimizer
orbit.twiss is tunes.twiss
correction.objective(measured)        # weighted fit including the knob penalty
correction.correction_direction(measured)
```

`correction.objective(measured)` calls `CorrectionOptimizer.objective` with
the saved knobs and the stage entrance as the regularization target. It sums
the squared weighted residuals of active fit targets and adds the squared
change in active knobs, each divided by its `Vary.weight` and multiplied by
`knob_regularization_weight` (0.03). Constraint-only rows contribute no cost.
The score uses the supplied reading without running feedback or drawing new
noise. Each stage checks its physical limits and goal separately.

`correction.predicted_objective(measured, dk)` scores a physical increment
using the fixed response. It calls
`CorrectionOptimizer.predicted_objective` with the same knobs, target weights
and regularization as the measured objective. Use `return_change=True` to
compute the predicted change directly. A negative value indicates descent.
The gain scan still decides acceptance from a fresh measurement.

All three stages use [`correction.scan_gains(dk)`](correction.py) to try a proposed
step. Waist and chromatic optics try gains of 1, 0.5, 0.25, 0.125 and 0.0625.
Chromatic Dy and coupling uses `fit.gains` (1, 0.5 and 0.25 by default). Each trial starts
from the same retained settings, so a failed step never accumulates into the
next one. The first accepted gain ends the scan.

The scan takes a physical increment `dk` in `correction.knobs` order. At
the current correction stage, a single half-gain trial can be run as follows.

```python
dk = correction.correction_direction(correction.measured)
accepted, trials = correction.scan_gains(dk, gains=(0.5,))
```

Each trial applies `measured.acquisition.knob_values + gain * dk` and runs
feedback before measuring the candidate. On success the scan retains that
reading. The fit result's `u` reports the total change since stage entrance
in units of the knob weights. The trim JSON files record physical settings.

Waist requires a lower cost. Chromatic optics also requires every
physical guard to pass. Chromatic Dy and coupling gives priority to recovering
feasibility. With fixed BPM RDT bounds it checks the measured C− separately
after the gain scan. An accepted step can still be short of the stage goal.

The scan records failed measurements and tries the next gain. If all gains
fail or the scan is interrupted, it restores the retained knobs and feedback
trims. The stage loop decides whether to stop or try another iteration.

Both chromatic controllers inherit from `MultiMomentumCorrection`, which extends `Correction`.
They apply feedback at the synchronous momentum and reuse its closed orbit
as the starting guess for each offset. `correction.last_off[.003]` gives the
retained Twiss at +0.3% with the default momentum grid.

The skew checkpoint is saved in `ip_correction/after_joint_skew.json.gz`.
The chromatic optics fit writes its trial and validation report in
`normal_optics/`.

The waist fit matches α and β at the four IPs while preserving the incoming
BPM-to-BPM phase advances in both planes, orbit, dispersion and tunes.
The last advance is μ(first) + Q − μ(last). Each plane has an RMS phase
weight of 10⁻³ turns. The same action computes the advances during nominal
probes and correction. `100c` saves the 15,900 × 48 physical response and
its weighted SVD.

[`build_waist_corr_optimizer`](corr_waist.py) builds a `CorrectionOptimizer`
with one target per fitted observable and one `Vary` per quadrupole trim.
`build_waist_targets` and `build_waist_vary` define the fit for both `100c`
and `101`. Xdeps uses centered differences at each `Vary.step` during
preparation. During correction, the target values can follow the incoming
machine while the row order, weights, knob scales and probe steps stay fixed.
The waist penalty is
`0.03**2 * sum(((new_values - values) / scales)**2)`, where `values` holds
the trims at the start of the waist stage. Both chromatic fits also penalize
total trim changes from their own starting points. They solve the constrained
problem with SLSQP, so their caches store the matrices without SVDs.

To inspect a waist step, pause in [`Correction._iterate`](correction.py)
before the call to `self.correction_direction`. The following commands reuse
the retained measurement and leave the machine unchanged.

```python
correction = self
optimizer = correction.optimizer
snapshot = correction.measured
snapshot.show()  # physical values and normalized residuals
optimizer.reference_measurement.show()
optimizer.compute_metrics(snapshot)
optimizer.goal(snapshot)
optimizer.response.svd.s
direction = correction.correction_direction(snapshot)
```

`direction` is in physical k1 units. The controller limits the step using
the Vary weights, then tests decreasing gains with orbit and tune feedback. After `%run`, inspect `waist_correction.optimizer` and
`ip_report['history'][0]` for the waist response, metrics and trial history.

`WaistCorrection` resets the inner correctors and runs orbit and tune feedback
for each trial. The optimizer, metrics and stopping decision share the retained
reading. To inspect it after the line has moved on, use

```python
measured = waist_correction.measured
optics = measured.acquisition.get(waist_correction.measurement.optics)
optics['alfy', 'ipa']
waist_correction.optimizer.compute_metrics(measured)
waist_correction.optimizer.goal(measured)
```

The IP orbit readout uses the lattice frame. Local noise and BPM alignment
effects are off by default. Nominal waist probes always bypass instrument errors.

The joint fit continues on the line saved as `ip_correction/after_waist.json.gz`.
`100c` and `101` share three declarations in
[`corr_chromatic_dy_and_coupling.py`](corr_chromatic_dy_and_coupling.py).
`build_chromatic_dy_and_coupling_targets` sets each physical reference and
scale (inverse weight). `build_chromatic_dy_and_coupling_vary` selects the
skew trims and probe steps. `build_chromatic_dy_and_coupling_constraints`
sets the waist, dispersion, RDT and C− limits. The default declarations
omit the direct complex C− response rows.
The coupling constraints use the complex BPM resonance driving terms. The fit
uses their phases to predict C− and checks C− independently on the saved
machine. See [the derivation](doc/rdt_cminus.tex). Each plane must recover the
incoming orbit to 1 nm RMS and the tune to 10⁻⁶. Both |f₁₀₀₁| and |f₁₀₁₀|
have the same BPM RMS target, evaluated separately at each momentum.

| Momentum offset | BPM RMS target | Warn above |
| --- | ---: | ---: |
| 0 | 0.003 | 0.006 |
| ±0.3% | 0.004 | 0.008 |
| ±0.6% | 0.008 | 0.016 |

The waist targets are 0.5% relative β error and 0.03 for |α|. The skew fit
preserves the incoming waist using the maximum over both planes and all four
IPs for each quantity. It fixes these two limits once at the waist checkpoint.

- Maximum relative β error ≤ max(0.5%, incoming error) + 0.01 percentage point.
- Maximum |α| ≤ max(0.03, incoming |α|) + 0.001.

The skew proposal and its Twiss trials use these preservation limits. The
objective, independent target report and subsequent normal quadrupole fit
keep the original targets. The chromatic Dy and coupling history records both limits in
`waist_preservation_limits`.

After the waist fit, the workflow corrects Dy and coupling simultaneously
across the momentum grid before correcting chromatic optics.

Chromatic optics uses 200 existing IR quadrupole trims and targets consecutive
BPM phase advances (including the ring boundary), horizontal dispersion and
tunes at ±0.3% and ±0.6%, relative to the clean reference at the same local
momentum. The radiation sawtooth is included. Every actual trial restores the
BPM orbit and tunes using cached feedback. Coupling, Dy, beta beating and the
on-momentum IP limits are independently checked before accepting a trial.
`ChromaticOpticsSettings` exposes the preservation limits. The default validation
also checks stable optics out to ±0.9%.

`100d` and `101` use the same [chromatic optics declarations](corr_chromatic_optics.py).
`build_chromatic_optics_targets` and `build_chromatic_optics_constraints` run once
per momentum, starting with the synchronous machine. A target without an
explicit value preserves its reading at entry to the stage. The cache stores
each momentum's objectives followed by readings needed only for constraints.
`build_chromatic_optics_vary` selects the quadrupoles, weights and probe steps.
Run `100d_prepare_off_momentum_responses.py` after editing these declarations.

Both chromatic stages use [`MultiMomentumMeasurement`](ip_acquisition.py).
`measured.value` holds the physical readings in cache row order. Response
probes divide these values by the declared scales. At load time,
`MultiMomentumCorrection.build_optimizer` restores physical derivatives in
optimizer order, including rows used only by constraints.

Each target declaration supplies a function that reads the optics tables
keyed by momentum offset. For example, the chromatic optics fit preserves
on-momentum horizontal dispersion at the BPMs with

```python
bpm = measurement.evaluation.reference.bpm_indices
norm = measurement.evaluation.reference.bpm_norm
targets = measurement.targets('on_dx', lambda t: t[0.].dx[bpm], scale=.0002*norm)
```

The same declaration supplies the response rows and their weights during
preparation and correction. A constraint can reuse `measurement.rows('on_dx')`
or declare its own reading with a function and scale. The shared
`on_momentum_targets` method defines the observables common to both fits.

Both chromatic fits use smooth quadratic norm bounds
and up to 1000 **matrix-only optimizer iterations**. These iterations do not
call Twiss. Actual lattice evaluations occur only for proposed steps and their
backtracking. A solver failure is recorded separately from an unsuccessful
lattice trial. Neither triggers response measurement on the error seed.

### Machine quality and tracking eligibility

Production 101 continues from a finite nominal machine when polishing stalls
or reaches its iteration limit. A waist miss still proceeds to chromatic Dy and coupling.
After independent reload, a missed IP, dispersion, coupling or BPM RDT target
is recorded and the verified machine proceeds to chromatic optics.

Chromatic optics must improve its objective without introducing a new target
violation or increasing an existing one at any momentum. The original
waist-relative limits and the orbit, tune and optics change guards still apply.
A rejected trial leaves the best verified machine in place. A missing closed
orbit, unstable optics or invalid numerical result on the retained machine
fails the run. Exhausting the squeeze before nominal β* is recorded separately
as `squeeze_incomplete`. Neither case exports a tracking machine.

Before export, `CommissioningWorkflow` checks the final joint optics for
warnings in IP or BPM RDTs, C⁻ or vertical dispersion. Any such warning
triggers one recovery attempt on a separate line. The workflow reloads
`ip_correction/after_waist.json.gz` and retries chromatic Dy and coupling.
It then repeats the IP waist and both enabled chromatic fits.

Both coupling fits during recovery first try the standard and expanded endpoint searches.
If both fail, the solver tries intermediate limits for each BPM RDT group
using `max(target, fraction * measured RMS)` with fractions 0.5, 0.75 and 1
in order. Only the proposal uses these limits. The workflow checks the result
against the original targets and the original waist reference. It accepts
the retry only if there are fewer final warnings and no new or larger
warning at any offset. A failure or a tie retains the original machine.

`workflow.recovery` is `None` when no retry ran. Otherwise, `.before` and
`.after` hold the two warning lists and `.accepted` records the selection.
If the trial failed, `.after` is `None` and `.error` gives the reason.
The decision is saved in `recovery/progress.json`. Trial checkpoints stay
under `recovery/` and the selected machine is exported to `final_machine.json.gz`.

`correction_quality.json` records execution status, `targets_met` and
`tracking_ready`. The `issues` list records every missed stage target.
`warnings` selects the subset above the warning level. The corresponding
`final_issues` and `final_warnings` describe the retained machine.
Absolute IP, on-momentum |C⁻|, BPM dispersion and BPM RDT targets warn
above twice the target. Orbit, tune and waist-relative off-momentum
preservation checks retain their original limits. Polishing and other
ungraded issues still raise warnings. The viewer shows all misses in the
correction history and labels a usable run **Completed with warnings** only
when the retained machine has a final warning.
Run `110_transmission.py` separately with the exported `final_machine.json.gz`.

## High-beta commissioning

The commissioning workflow starts with full errors and nonlinear
strengths. `101_correct.py` loads the nominal lattice, installs errors with
the configured `SEED` and zero-valued correction trims, then continues directly into
threading and correction. RF and mean radiation are active from the first track.
The shared preparation function does not compute Twiss or perform correction;
the script selects the initial optics through `OpticsScan`.
Second-order chromaticity knobs are not installed in this workflow.
The line is cycled to `START = 'septum.p'` before correction.

`100b`, `100c` and `100d` use `machine_preparation.prepare_nominal_machine()`
to install the same correction trims with ideal BPMs. This path draws no
machine errors and needs no seed. Both paths identify physical sextupoles
and BPMs in lattice order before cycling. Only `prepare_machine(..., seed=...)`
installs the commissioning errors and their switches.

`100b` compensates the energy loss once on the ideal ring at nominal beta*.
It saves magnet tapers and cavity phase offsets by element name in
`global_responses_5d/taper.json`. Every seed and every squeeze point uses
these settings. Each clean 6D Twiss supplies the local `delta0` for that
point. Periodic correction measurements use `method='5d'` with
`radiation_method='kick_as_co'`. They close the transverse orbit and
momentum while allowing a one-turn shift in zeta. There is no delay element
or seeded compensation. The separate `101b` error ramp still uses 4D optics.

The response cache can be reused across seeds. After changing the nominal
IP model, run `100c_prepare_ip_responses.py` to prepare the IP matrices for
the new source fingerprint. To prepare a new reference from scratch, run

```sh
python -u 100a_prepare_reference.py
python -u 100b_prepare_responses.py
python -u 100c_prepare_ip_responses.py
python -u 100d_prepare_off_momentum_responses.py
python -u 101_correct.py
```

`100a` sets the desired tune in the clean reference. `100b` prepares the
fixed taper, optics tables and global matrices. `100c` and `100d` reuse matching
raw responses. Missing or incompatible prepared data stop `101`. An adaptive
squeeze step outside the saved grid can still compute its own global model.

The IP correction uses the nominal waist and chromatic Dy and coupling
responses. The latter covers the synchronous momentum and offsets of ±0.3%
and ±0.6% relative to the local synchronous momentum, including the radiation
sawtooth. No correction stage uses beam–beam.

The waist fit uses the prepared response throughout. An unsuccessful stage
records the unmet targets. Orbit and tune restoration use their cached global
responses on every trial. Accepted trial optics are reused without a duplicate
Twiss evaluation.

Content-addressed caches under `experiments/minimal_reference/ip_responses/`
preserve previous matrices. Metadata covers reference lattice, knobs, weights,
observation layout and numerical response implementation; changes to solver
iteration budgets do not invalidate the physics response. Preparation uses
three isolated response workers by default. Its one-time cost is reported
separately from per-seed correction time.

The 101 acceptance limits are maximum IP |α| ≤ 0.03, relative IP beta
error ≤ 0.005, global |C−| ≤ 5×10⁻⁴, IP RDT magnitudes ≤ 3×10⁻⁴ and IP
|Dy| ≤ 1 µm. At each fitted momentum the joint fit allows up to one
percentage point of additional RMS beta error relative to the waist.
The |C−| limit is the larger of 5×10⁻⁴ and 120% of its waist value.
Earlier six-seed comparisons used |α| ≤ 0.01 and |C−| ≤ 3×10⁻⁴.
These settings do not require new response matrices.

`cached_ip_cohort.py` runs a fixed-settings, optics-only cohort on saved global
results for 132504 and 132601–132603, plus fresh global corrections for 132604
and 132605. It preserves the originals, allows one global correction and one
cached IP correction concurrently, and writes a live `summary.md`/`summary.json`
with stage outcomes and elapsed time. No transmission is launched by this
cohort; that remains a separate validation of the optics results.

`100b` computes the six clean responses (horizontal/vertical orbit, coupling,
phase optics, tunes and Q') and their weighted SVDs. It does no threading or
correction and draws no measurement noise. `OPTICS_INDICES` selects scan points
49, 44, 39, 34, 29, 24, 19, 14, 9, 4 and 0: every fifth scan point,
plus the nominal endpoint. The eleven points have about 15.1% reductions
in beta* (12.3% for the last interval). Raw matrices and SVD factors occupy
about **12.5 GiB**
in `experiments/minimal_reference/global_responses_5d/`. `101` loads all eleven
reference tables upfront and opens the matrices for the current point only.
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
correction and the beta squeeze. Each acquisition launches one particle with
the six nominal coordinates at injection from the initial 6D reference.
The transverse targets remain zero BPM readings. Tracking continues across
the turn boundary without resetting the particle. The one-turn changes
in zeta and delta are diagnostics at injection after threading and at the first
BPM during closure. They are available in `report['one_turn_change']`.
Aperture checks are off
for local threading and on for turn-boundary correction. They apply the installed BPM offsets and rolls to the
readings. The `threading_result` and `closure_result` objects retain the trajectories, readings
and correction histories in memory. Script-level exceptions propagate directly.
Each invocation prepares a fresh machine with the script's configured error seed.

For repeated acquisitions, build a measurement once with
`TrajectoryMeasurement(line, bpm_names, reference=reference_twiss, end=stop)`, then call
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
acquires the initial orbit using 5D Twiss with `only_orbit=True, chrom=False`.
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

[`OrbitCleanup`](orbit_cleanup.py) selects the strength weight and the best
orbit across the search. Its `correction` is an `OrbitCorrection`, a subclass
of [`Correction`](correction.py). It fits both planes at one weight. It uses
two independent SVDs and a single gain scan, so a candidate must pass a
joint check on the measured orbit and the corrector strengths.

The following calls inspect a fixed-weight result.

```python
cleanup = workflow.combined_correction.orbit_cleanup
correction = cleanup.correction
state = correction.measured             # OrbitState, also cleanup.current_state
orbit = state.orbit                     # one reading for both planes
cost = correction.objective(state)
dk = correction.correction_direction(state)
prediction = correction.predicted_objective(state, dk)
```

The increments follow `correction.knobs` in horizontal then vertical order.
`state.metrics['x']` and `state.metrics['y']` give the RMS and peak BPM errors
and corrector kicks. Each plane uses its optimizer's BPM selection. Global
cleanup targets zero. IP feedback measures the displacement from the incoming
orbit. The global readiness check in [corr_orbit.py](corr_orbit.py) tests
both coordinates at every measured BPM, even if a plane uses a subset for
its fit.

After the adaptive search, `cleanup.best_state` gives the installed point.
It can differ from the last fixed-weight endpoint in `cleanup.current_state`.
The search uses the following rules.

- Use shared BPM readings and total orbit trims. Keep errors and
  nonlinear strengths fixed. Initialize each orbit-only search from the last
  accepted closed orbit.
- Minimize the sum over both planes of `sum((b/bpm_scale)**2) +
  corrector_strength_weight * sum((theta/kick_scale)**2)`, with `bpm_scale=50e-6` m and
  `kick_scale=100e-6` rad. These are fixed normalization scales.
- Reuse the orbit optimizers' **two SVDs across all weights**. Xdeps squares
  its regularization weight, so the solve for total kicks passes
  `knob_regularization_target=0.`,
  `knob_regularization_weight=np.sqrt(corrector_strength_weight)` and
  `rcond=0.` to retain all singular modes.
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
delegates to `OrbitCorrection.correct()`. Global feedback calls this same
correction directly for each trial.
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

`101_correct.py` calls `run_commissioning` to load the prepared data and install
the machine errors and knobs. `CommissioningWorkflow.run` threads and closes
the trajectory, corrects the initial orbit and optics, squeezes and polishes,
then runs the configured radiating corrections and exports the retained machine.

After `%run 101_correct.py`, `line` is `workflow.line` and `twiss` is
`workflow.accepted_twiss`. Inspect `global_twiss` for the state before the IP fits.
`workflow.stage_seconds` and `report['stage_seconds']` give wall times by stage,
including checkpoint writes. IP preparation, waist and chromatic Dy and coupling
have separate timings under `prepare_ip`, `correct_waist` and
`correct_chromatic_dy_and_coupling`. The logged `101 total` also includes preflight
and machine preparation.
The default run also exposes `waist_correction`, `chromatic_dy_and_coupling_correction` and
`chromatic_optics_correction`. Each retains its evaluation and, when a fit ran,
its `.optimizer`. The retained IP and chromatic optics optimizers share the live
line. After an accepted recovery the global correction still refers to the
original line. Use the stage reports
and saved checkpoints to inspect earlier machine states.

There is no separate initial coupling pass. At every global optics point,
`CommissioningCorrection` alternates coupling and phase-optics correction, with
inner orbit and tune correction enabled from the first coupling iteration.
Both C- and vertical-dispersion goals apply from the start. Errors and nonlinear
strengths remain fixed.

The orbit weight comes from the initial cleanup's selected state, falling back
to `settings.orbit.corrector_strength_weight = 1e-3` if that state has no selected weight. All six
response SVDs are prepared before cleanup and reused for the initial correction.
If the first periodic 5D Twiss fails, `find_stable_twiss` tries the
nine-point tune scan with spacing `settings.tunes.scan_step = .05`.
Commissioning passes `require_stable=True`: if no point has valid full Twiss,
the search restores its input trims and raises `ValueError`, stopping before squeezing.
The scan report remains at `workflow.combined_correction.tune_correction.report`.
With the default `require_stable=False`, the method instead returns `twiss=None`.

The code has three levels:

| Module / class | Responsibility |
| --- | --- |
| `Correction` and the `corr_*` classes | Run one stage, including gain trials, inner feedback and joint rollback. |
| `commissioning_correction.py`: `CommissioningCorrection` | Alternate stages at fixed nominal optics and check all goals on one retained state. Construction builds the responses and SVDs. |
| `commissioning_workflow.py`: `CommissioningWorkflow` | Thread, close, correct, squeeze, polish, apply radiating corrections and retain the last accepted machine. |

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
orbit and tune correction. It inherits trial handling from [`Correction`](correction.py).
It computes one tune-rescaled skew direction per iteration and tries gains from
1/2 through 1/512. Acceptance requires full Twiss, finite BPM readings, RMS
<=100 um per plane, peak <=2 mm, and a strictly lower unscaled RDT/Dy objective
after the enabled inner corrections. Rejection restores all participating trims.
C- is a stopping criterion and need not decrease on every accepted step.

## Requirements for correction modules

Each correction module should declare its targets and varies once. Adding,
removing or reordering a target for an available observable should require
one edit to the fit definition and regeneration of the responses. The same
rule applies to an installed knob. The declarations must determine the
readings used in the fit, the order of response rows and columns, the weights,
the saved layout and the residuals used to propose and evaluate a step.
Reject incompatible cached layouts before correction.

Numerical responses should probe the declared varies and read the declared
targets. Analytical builders should select derivatives by observable and
knob in that same order. A new observable may need a measurement and an
analytical derivative. Stopping goals, safety limits and diagnostics remain
explicit decisions. A term that preserves the incoming optics, for example,
can contribute to the fit without becoming a stopping condition.

The [IP waist](corr_waist.py), [tune](corr_tune.py), [chromaticity](corr_chromaticity.py),
[phase optics](corr_optics.py), [global coupling](corr_coupling.py),
[chromatic Dy and coupling](corr_chromatic_dy_and_coupling.py) and
[chromatic optics](corr_chromatic_optics.py) fits follow this rule.
In both chromatic fits, use `measurement.targets`
for a weighted objective and `measurement.rows` for a constraint. They share
the same readings by block name. Constraint-only rows follow the objectives
in the optimizer and are excluded from the trial cost.
Run `100c_prepare_ip_responses.py` after changing the chromatic Dy and coupling layout.

When updating a module, test that adding a target in one
place changes both the regenerated response and the step computed from a
saved measurement.

## Shared observable measurements

Commissioning uses the common `Measurement` interface in `measurement.py` for
orbit, phase advances, dispersion, coupling RDTs, tunes and IP waist optics. A measurement
extracts simulated observables, applies `_apply_systematics(data, twiss)` and
`_apply_noise(data)`, then retains the readings. These hooks are the extension
points for future instrument errors. They change readout data, not the lattice
or the source Twiss table.

`MultiMomentumAcquisition` groups existing Twiss tables by local momentum
offset. Each offset has its own `Acquisition`. Instruments shared across
readouts are sampled once per offset. For example, with `sync` and `off`
from the same machine state, and `off` keyed by momentum offset,

```python
from measurement import MultiMomentumAcquisition

acquisition = MultiMomentumAcquisition({0.: sync, **off})
instrument = waist_correction.measurement.optics
readings = instrument.from_acquisition(acquisition)
readings[0.003]['dx', instrument.phase_measurement.bpm_names[0]]
acquisition[0.003].get(instrument.tune_measurement).qx
```

The composite `IPOpticsMeasurement` keeps lattice row names. Its `dmux` and
`dmuy` columns give adjacent phase advances at BPMs and are undefined elsewhere.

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
After `%run 101_correct.py`, use the retained global measurement to inspect
the readings used for the last global acceptance decision.

```python
measured_optics = combined_correction.result.measurement
acquisition = measured_optics.acquisition
measured_coupling = acquisition.get(combined_correction.coupling_measurement)
measured_tunes = acquisition.get(combined_correction.tune_measurement)
measured_orbit = acquisition.get(combined_correction.orbit_measurement)
```

`run(co_guess=...)` computes periodic optics and starts a new acquisition.
`from_twiss(twiss)` starts one using existing optics. `acquisition.get(...)`
reuses that acquisition's retained readings. Acquisition is lazy: reading orbit
or tunes does not draw phase noise. Request readings that depend on live BPM
alignment or trim settings before changing the machine. Treat returned arrays
as read-only. Keep the source Twiss available through `.twiss` for physical
calculations and diagnostics.

The tune, chromaticity, phase-optics and coupling builders all define their
targets with `measurement.target(...)`. Each optimizer holds the ideal reading
in `reference_measurement`. To inspect a proposed tune correction at a fixed
optics point, use the reading from that same acquisition.

```python
optimizer = combined_correction.tune_optimizer
metrics = optimizer.compute_metrics(measured_tunes)
direction = optimizer.correction_direction(measured_tunes)
```

`CorrectionOptimizer.correction_direction` passes the reading to
`compute_lstsq_step`. Xdeps evaluates the targets, applies weights and active
selections, and uses the cached SVD to return physical increments in vary order.
This leaves the machine and the measurement unchanged.

Global correction stages take `.correct(measured=..., ...)` and use those readings
for directions, acceptance and goals. Rejected trials restore the accepted
readings without rewinding noise. `from_twiss(reference, ideal=True)` bypasses
both perturbation hooks for clean targets. Each reading carries an
`uncertainty` mapping of standard deviations, separate from correction weights.
Phase optics uses this mapping when deciding whether to accept a trial.

## Phase-optics measurement and response

`101` prepares `phase_measurement`, `optics`, `tunes` and their SVDs alongside
the orbit and coupling models. It then repeats coupling and optics correction
directly after orbit cleanup and the full-Twiss check. Both stages use optional inner orbit
and tune correction through `GlobalOrbitTuneFeedback`. There is no dedicated
tune step in the outer loop.
Inspect `workflow.combined_correction.optics_correction` in IPython. Its
`measured`, `twiss`, `direction` and `report` describe its last correction call.
The fixed-optics coordinator's `result` describes its last complete pass.
Its `coupling_result`, `optics_result` and `chromaticity_result` hold each
stage's latest result in that pass, or `None` if the stage never ran.
Individual stage reports use `ready` for a validated baseline and `target_met`
for the retained reading. The combined report names each goal separately,
including `coupling_target_met` and `optics_target_met`. Inner tune reports
are under `trial['tunes']`. The outer workflow report nests the initial
correction under `initial.correction` and destination corrections under
`attempts[i].correction`.

```python
from orbit_tune_feedback import GlobalOrbitTuneFeedback

tune_correction = corr_tune.TuneCorrection(line=line, optimizer=tunes)
optics_correction = corr_optics.OpticsCorrection(line=line, optimizer=optics)
orbit_tune_feedback = GlobalOrbitTuneFeedback(
    measurement=optics_correction.measurement,
    orbit_correction=orbit_cleanup.correction,
    orbit_corrector_strength_weight=weight,
    tune_correction=tune_correction,
    tune_gains=settings.tunes.gains,
    settings=settings.feedback,
)
result = optics_correction.correct(
    measured=measured_optics,
    max_iterations=1,
    gains=settings.optics.gains,
    noise_margin_sigma=settings.optics.noise_margin_sigma,
    orbit_tune_feedback=orbit_tune_feedback,
)
```

Omitting `orbit_tune_feedback` runs the stage on its own. To enable only
orbit cleanup, supply the orbit corrector and its fixed weight. To enable
only tune correction, supply the tune corrector. If `tune_gains` is omitted,
the inner tune correction uses the current call's main gains. Each call
resets the feedback history and failure counters. The stage includes the
active feedback knobs in its rollback snapshot.

In `101`, coupling and optics use orbit cleanup. The workflow sets
`orbit_only_if_needed=True` during polishing. `settings.alternate_tunes`
controls inner tune correction for both stages. Reports retain
`alternate_orbit` and `alternate_tunes` so each run records what was enabled.

[`Correction.correct`](correction.py) prepares the global baseline, runs
`_iterate` and records each trial. Only failures during orbit cleanup or
its readback count toward the orbit failure limits. Orbit, waist and both
chromatic IP fits use the same `_iterate` loop. Each stage controls when
it measures and how it judges a candidate.

After a main correction and orbit cleanup, `GlobalOrbitTuneFeedback` calls
`TuneCorrection.correct(max_iterations=1, ...)` without nested feedback. This reuses
the existing tune response, SVD and backtracking implementation. The parent
checks its own objective and final BPM bounds only after that adjustment.
A tune stall retains the post-orbit state for the combined acceptance test.
The shared [`Correction`](correction.py) saves the stage and feedback trims
with the acquisition, indexed by the ordered knob names. The inner tune fit
and the outer optics fit can therefore share one Twiss and retain different
knob groups. `retain(measured)` selects a saved reading. `restore()` installs
its trims and restores the inner tune reading and orbit cleanup state.
A rejected or interrupted trial leaves its diagnostics in the outer report
when available. Restoration needs no new Twiss and never rewinds the noise
generators.

The global tune, coupling, optics and chromaticity corrections share the
following calls with the waist and both chromatic IP corrections.

```python
measured = correction.measured
cost = correction.objective(measured)
dk = correction.correction_direction(measured)
prediction = correction.predicted_objective(measured, dk)
```

Each call uses the stage knobs saved with that reading. Orbit and tune
feedback trims are restored alongside them but are excluded from the
outer fit. The global stages above use `knob_regularization_weight = 0`.
The IP fits use `0.03` and set `knob_regularization_target` to the knobs at
stage entry, even when reusing a response measured on a clean machine.
A fresh reading after feedback determines acceptance. Coupling can rescale
the RDTs for the direction alone, keeping the original reading for scoring.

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
periodic Twiss with `chrom=False` and a snapshot. Evaluations never redraw noise;
rollback must retain the baseline snapshot and leave the RNG stream advancing.

Edit `build_phase_optics_targets` and `build_phase_optics_vary` in
[`corr_optics.py`](corr_optics.py) to change the fit. Run `100b` after a layout
change. The default definitions keep the existing caches compatible.
The analytical response integrates derivatives through each thick quadrupole
without tracking, knob probes or noise draws. It selects rows by `target.tar`
and maps `vary.name` to the corresponding magnet. For example, a `dmux` target
at a BPM always means the advance to the next BPM in the measurement, even
when that next BPM has no target. The last pair closes across the ring origin.

The objective uses phase residuals scaled by `1e-4` turns, dispersion residuals
weighted by `3e3` per metre, and tune residuals scaled by `1e-5`. Phase and
dispersion terms are averaged over BPMs. Phase-pair amplitude weights are five
when the pair spans an IP or its starting BPM is within 500 m of an IP,
otherwise one. `101` supplies the four main IPs explicitly. There are no beta,
alpha or dedicated IP targets in this optimizer.

`optics.correction_direction(measured_optics)` returns physical `dk1` increments
without changing the machine, using the cached SVD with cutoff `1e-5`.
`OpticsCorrection._direction` scales the entire vector to keep every increment
within `0.5 m^-2` before trying gains.
`compute_metrics` sums the squares of `optimizer.weighted_residual(measured)`.
It uses each active target's weight and the standard deviation in
`measured.uncertainty` to estimate the objective variance. Two targets using
the same reading share one noise draw. With the current settings only phase
advances contribute noise. The physical diagnostics and stopping tests still
cover every measured pair, horizontal dispersion and both tunes.
Combined acceptance
requires objective improvement greater than three times the square root of
the summed baseline/trial variances, after orbit cleanup and any inner tune
adjustment. The goal requires phase RMS below `3e-4` turns, phase
maximum below `1e-2` turns, horizontal-dispersion RMS below 1 mm and both tune
errors below `1e-5`.

Each stage skips an already satisfied goal. Otherwise it cleans its baseline
at the retained orbit weight and attempts one direction with backtracking.
Coupling uses gains 1/2 through 1/512; optics and inner tunes use 1 through 1/256.
A trial computes periodic optics with `chrom=False`, corrects orbit to the
fixed-weight endpoint, remeasures, and optionally adjusts tunes. The complete
endpoint must pass the BPM bounds. Coupling requires a strict decrease of its
weighted RDT/Dy objective on the original readings. Optics uses the noisy
phase/Dx/tune objective and its three-sigma margin. Tunes remain in the optics
objective and goal.

`corr_tune.TuneCorrection` skips already acceptable tunes. Otherwise it tries
one direction with backtracking and requires a smaller sum of squared weighted
residuals. The default weights of 10 on both tunes multiply the old objective
by 100 and preserve the ordering of trials. The stopping test still uses the
physical tune errors. The parent checks phase and BPM limits after the trial.

Edit `build_tune_targets` or `build_chromaticity_targets` to change the fit.
During preparation, `100b` uses Xdeps `build_response()` with the same targets
and varies as correction. Each probe uses the nominal orbit guess and bypasses
measurement errors. New tune responses use centered differences at ±1e-7 m⁻²
with no SVD truncation. Existing forward-difference caches remain usable with
the original layout. Run `100b` to use centered responses or after editing the fit.
IP feedback requires the `qx` and `qy` rows and the installed tune families.
The standard layout reuses the global tune SVD. For an extended fit,
IP feedback selects the two physical rows and installed family columns by
name from the same cached matrix and builds its small SVD once.

`TuneCorrection.scan(co_guess=..., tune_step=.05)` provides a startup
rescue when full Twiss is unavailable. It tries all nine combinations
of predicted tune offsets `{-0.05, 0, +0.05}` in the two planes, using the prepared
tune response/SVD to convert them to family trims. Each trial starts from the
same original trims and closed-orbit guess and computes optics with `chrom=False`.
Among successful trials it retains the one minimizing the squared tune distance
from the nominal reference. This scan performs no orbit cleanup or separate BPM
gate. If every point fails, it restores the original trims and returns
`twiss=None`, with status `no_stable_point`. Interruption or an unexpected error
also restores the input. The returned report records every trial and the selected
index. `TuneCorrection.find_stable_twiss(co_guess=..., tune_step=.05)` first
tries the current machine and calls this scan only after a full-Twiss failure.
`CommissioningWorkflow` uses that entry point at startup. Later beta
destinations skip the tune scan.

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
1/256. The first finite reduction of the sum of squared weighted residuals is accepted.
These trials skip inner orbit and tune correction. All goals are then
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

After threading and closure, the workflow runs orbit cleanup, initial correction,
the full squeeze and coupling polishing. A failed initial correction
stops before squeezing. The initial correction uses exactly the same coordinator
as later points, with a larger iteration budget and optional startup tune rescue.
Q' is corrected at each squeeze destination, after the on-momentum goals pass.
Q' correction remains enabled during polishing.

The squeeze and error ramp share [`GlobalWorkflow`](global_workflow.py).
Each workflow proposes and installs its own destination inside
`_destination_trial()`. Then `_correct_destination()` cleans the orbit at
the selected weight, computes periodic optics and runs the combined correction.
The squeeze uses the new point's nominal momentum for 5D Twiss with radiation.
The ramp uses 4D Twiss and enables Q' only for polishing.

On acceptance, `_retain_machine()` saves `accepted_twiss`, `accepted_metrics`
and `accepted_knob_values` together. On rejection or interruption, the trial
restores the last accepted settings. The squeeze includes nominal strengths
in those settings. The ramp includes the error and nonlinear strength switches.
Both keep the measurement RNGs advancing through retries.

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
count as orbit failures. Both squeeze and error-ramp trials use these budgets. Phase-noise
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
polishing omits the destination orbit-failure limits. The combined correction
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
uses `only_orbit=True, chrom=False` and returns an `xt.Table`
with `name`, `bx`, `by` columns, scalar correction-trim readbacks and a
closed-orbit particle as metadata. BPM
offsets and rolls are applied inside the simulated readout, without noise.
`from_twiss(tw)` converts an existing current-machine Twiss table without
tracking. IP feedback uses this path to read the incoming orbit.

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

Supply BPMs in `observation_names`. The default fit weights each BPM equally
and uses an SVD cutoff of `rcond=1e-6`.

Edit `build_coupling_targets` and `build_coupling_vary` in
[`corr_coupling.py`](corr_coupling.py) to change the fit. Run `100b` after
changing its layout. The analytical response selects each row by observable
and BPM and each column by knob name. Each physical sextupole has one integrated
skew trim, even when the lattice splits it into several elements. The knob
scale comes from the beta functions at the magnet midpoint. Loading an existing
response checks these scales without recalculating the BPM derivatives.

The measured table exposes `f1001.real`, `f1001.imag`, `f1010.real` and
`f1010.imag` as views of the two complex readings. They share the same noise
draws as the complex values.

After restoring the erroneous machine and measuring it with
`correction_twiss(line, reference=reference, chrom=False, co_guess=...)`:

```python
measured = optimizer.measurement.from_twiss(twiss)
fit_reading = corr_coupling.rescale_coupling_measurement(
    measured, optimizer.reference_measurement)
direction = optimizer.correction_direction(fit_reading)
objective = optimizer.objective(measured)
metrics = optimizer.compute_metrics(measured)
coupling_goal_met = optimizer.goal(measured)
```

The direction is an array of integrated skew-strength increments in
`optimizer.vary` order. With `rescale_tunes=True`, `CouplingCorrection._direction`
prepares this fit reading by rescaling the complex RDT residuals by the ratio
of current to reference resonance denominators. Dispersion stays unchanged.
The optimizer reuses the nominal response SVD. Acceptance requires a strict
decrease in the sum of squares of `optimizer.weighted_residual(measured)`
on the original reading, without tune rescaling or a noise margin. With the
default targets and the settings above, this is the BPM mean of
`abs(delta_f1001)**2 + abs(delta_f1010)**2 + (10 * delta_dy)**2`.
The combined workflow requires both `abs(c_minus) < 0.003` and
BPM vertical-dispersion residual RMS below 3 mm from the first iteration. There
are no separate RDT or IP completion gates. `CouplingCorrection` supplies the
direction and acceptance checks. `Correction` manages gain trials, feedback and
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

`experiments/` is excluded from Git and contains only generated outputs of the
workflow scripts: prepared references, response caches, corrected machines,
logs, plots and tracking results. Keep reusable source and runners outside that
directory. Record input/settings provenance with each result.

## Transmission of a corrected machine

Edit the constants in [`110_transmission.py`](110_transmission.py), then run:

```sh
python -u 110_transmission.py
```

There is no argument parser. `MACHINE` selects the corrected result;
`NOMINAL_REFERENCE` selects the clean launch reference. Choose an existing
`INJECTION_ELEMENT` and set `HYBRID_BETATRON_SIGMAS`. The hybrid launch
fixes the betatron displacement and solves for the remaining energy offset.

The clearance is the sum of the selected circulating and injected full RMS
beam envelopes plus `SEPTUM_GAP_M`. Circulating size includes the prescribed
total SR+BS momentum spread. Energy offsets are relative to the local synchronous
momentum, including the radiation sawtooth. The launch retains the synchronous
zeta and independent injected longitudinal spreads. The injected bunch has
zero horizontal dispersion and dispersion slope. The solver selects the
momentum sign from the local dispersion at the chosen injection element.

Defaults are 50 particles, 6000 turns, a 500-turn final-profile window, hybrid
3-sigma injection at `septum.p`, and 4 circulating sigmas + 2.5 injected sigmas
+ a 2.8 mm envelope gap. The injected geometric emittances are 0.12 nm / 10 pm,
with 0.038% RMS momentum spread and 2.43 mm RMS bunch length. The sample is
reproducible and centered, without Gaussian truncation. A 25 mm circular aperture
is installed at the selected start; septum interception is not simulated.

Beam-beam lenses at all four IPs are centered on the tracked machine's synchronous
orbit. Tracking includes quantum beamstrahlung. The explicit strong-bunch
constants describe the retained 50%-intensity comparison: population 1.069006e11,
total RMS momentum spread 0.1173%, RMS length 7.584 mm. These longitudinal values
are prescribed interpolations, not a self-consistent equilibrium solution of the
present ring/RF. Changing population does not automatically rescale other inputs.

Use a new `OUTPUT_DIR` for each configuration. The script saves the launch sketch,
configuration and input hashes, periodic particle/checkpoint data, live IP
survival/centroid/size plots, and final transverse profiles. IP transverse plots
use nominal betatron sigma units. Each run starts from a fresh launch.
`TRACKING_THREADS` must be positive; use 1 for one tracking thread. OpenMP tracking
requires an OpenMP-capable compiler, e.g. `export CC="$CONDA_PREFIX/bin/clang"`.

## Code and documentation

| File | Responsibility |
| --- | --- |
| [`error_recipe.py`](error_recipe.py) | Error specifications, sampling, installation, and BPM alignment. |
| [`correction_knobs.py`](correction_knobs.py) | Family offsets that survive optics loading, and the nonlinear-strength switch. |
| [`correction.py`](correction.py) | Common iteration, gain selection and rollback for the global and IP controllers. |
| [`orbit_tune_feedback.py`](orbit_tune_feedback.py) | Global and IP orbit and tune feedback and convergence settings. |
| [`ip_acquisition.py`](ip_acquisition.py) | IP iteration reports, measurements and off-momentum scans. |
| [`commissioning_correction.py`](commissioning_correction.py) | Clean-model preparation and coupling/optics correction at one nominal optics setting. |
| [`global_workflow.py`](global_workflow.py) | Orbit cleanup, correction at a proposed destination, rollback and polishing shared by both workflows. |
| [`commissioning_workflow.py`](commissioning_workflow.py) | Threading, initial correction, adaptive beta squeeze, IP stages, recovery and export. |
| [`optics_scan.py`](optics_scan.py) | Interpolation of nominal strengths along the saved beta scan. |
| [`100b_prepare_responses.py`](100b_prepare_responses.py), [`response_cache.py`](response_cache.py) | Precompute, validate and load matrices/SVDs at selected optics points. |
| [`ip_references.py`](ip_references.py), [`ip_response_cache.py`](ip_response_cache.py) | Nominal IP optics and reusable responses. |
| [`corr_waist.py`](corr_waist.py) | Waist targets, probes and correction. |
| [`corr_chromatic_dy_and_coupling.py`](corr_chromatic_dy_and_coupling.py), [`joint_ip_cminus.py`](joint_ip_cminus.py) | Chromatic Dy and coupling fit, phase-sensitive C− prediction and checkpoint checks. |
| [`corr_chromatic_optics.py`](corr_chromatic_optics.py) | Chromatic optics fit with normal quadrupoles and independent validation. |
| [`transmission.py`](transmission.py), [`transmission_tracking.py`](transmission_tracking.py), [`transmission_plots.py`](transmission_plots.py) | Injection geometry, tracking, checkpoints and plots. |
| [`commissioning_settings.py`](commissioning_settings.py) | Shared global and IP commissioning settings. |
| [`correction_optimizer.py`](correction_optimizer.py) | Shared optimizer interface with module-specific metrics and goals. |
| [`machine_preparation.py`](machine_preparation.py) | Shared lattice loading, seeded errors and correction-knob installation for `100b`, `101` and `101b`. |
| [`measurement.py`](measurement.py), [`beam_measurements.py`](beam_measurements.py) | Shared acquisitions, observable readouts and instrument-error hooks. |
| `corr_orbit.py`, `corr_optics.py`, `corr_coupling.py` | Orbit, normal optics/dispersion, and coupling/vertical-dispersion correction. |
| `corr_tune.py`, `corr_chromaticity.py` | Tune and chromatic corrections. |
| [`response_builders.py`](response_builders.py) | Analytical orbit, normal-quadrupole, and skew-quadrupole responses. |
| [`error_ramp_workflow.py`](error_ramp_workflow.py) | Adaptive error/nonlinear ramp using the shared commissioning correction engine. |
| [`correction_progress.py`](correction_progress.py), [`progress_log.py`](progress_log.py), [`progress_viewer.py`](progress_viewer.py), [`viewer/`](viewer/) | Structured progress logging and a local read-only HTML/JavaScript dashboard. |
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

