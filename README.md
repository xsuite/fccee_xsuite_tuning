# FCC-ee Xsuite tuning

Use [101_correct.py](101_correct.py) to commission one FCC-ee positron ring
from first turn to a corrected machine at nominal β*. The script applies a
seeded set of errors, squeezes β*, then corrects the IP waist, chromatic
vertical dispersion and coupling, and chromatic optics.

- [Set up a 50-seed study from scratch](docs/setup_study.md), including shared response generation and checks without the viewer.
- [Install the package](#installation), [run a seed](#run-a-seed) or [follow it in the viewer](#live-progress-viewer).
- [Inspect the result in IPython](#inspect-the-result-in-ipython).
- [Find a module](#package-layout) or [follow one correction](#follow-one-correction).
- [Define a measurement](#defining-a-measurement) or [change a fit](#change-a-fit).
- [Run the alternative error ramp](#error-ramp) or [track hybrid injection](#transmission).

## Installation

Use Python 3.11–3.14. In a fresh environment, run this command from the
checkout root for an editable installation.

```sh
python -m pip install -e .
```

Use `python -m pip install .` for a regular installation, or
`python -m pip install -e '.[tests]'` to include the test dependencies.
Both the editable and regular installations use Git to fetch the revisions of
[Xdeps](https://github.com/xsuite/xdeps/tree/dev/vector-targets) and
[Xtrack](https://github.com/xsuite/xtrack/tree/dev/vector-targets) pinned in
[pyproject.toml](pyproject.toml) for vector targets. Building Xdeps requires
a C compiler.

If your environment already has the dependencies, including working
`dev/vector-targets` checkouts of Xdeps and Xtrack, keep those installations
with `python -m pip install --no-deps -e .`.

Verify the import from any working directory.

```sh
python -c "import fccee_tuning as fct; print(fct.__version__, fct.run_commissioning)"
```

Campaign drivers can import `fccee_tuning` from outside the checkout.
The numbered scripts, viewer and lattice files stay in the checkout.
Pass the paths to the prepared reference and seed output directory to
`CommissioningRunConfig`.

## Run a seed

Run the numbered scripts from the repository root. Use IPython for interactive
inspection.

Keep the numerical libraries single-threaded when preparing responses in
multiple worker processes.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export XSUITE_ALLOW_KERNEL_COMPILATION=0 XSUITE_CFFI_FORBID_COMPILE=1
```

Prepare the clean machine once. Skip these commands if the corresponding
references in `experiments/minimal_reference/` already match the model.

```sh
python 100a_prepare_reference.py
python 100b_prepare_responses.py
python 100c_prepare_ip_responses.py
python 100d_prepare_off_momentum_responses.py
```

| Script | What it prepares | When to run it again |
| --- | --- | --- |
| [100a](100a_prepare_reference.py) | Matched Z-pole reference and squeeze points from [large_beta_optics](large_beta_optics/README.md) | After changing the input lattice, bare tunes or squeeze optics |
| [100b](100b_prepare_responses.py) | Fixed taper, clean optics and six global responses with SVDs at eleven β* points | After changing the reference, radiation model, global targets, varies, weights or derivatives |
| [100c](100c_prepare_ip_responses.py) | Synchronous and off-momentum optics, waist response with SVD and chromatic Dy and coupling response | After changing the IP reference, momentum grid, waist or skew probes, or orbit/tune feedback used during calibration |
| [100d](100d_prepare_off_momentum_responses.py) | Chromatic optics response for normal quadrupoles | After changing the IP reference, momentum grid, chromatic optics probes or their orbit/tune feedback |

When switching from scalar IP targets, rerun 100c and 100d before 101.
The chromatic matrices now store physical derivatives in optimizer order.
The new fingerprints keep the previous caches in separate directories.

Rebuild dependent stages when upstream optics or responses change. For example,
changing the global orbit response affects the nominal feedback in both 100c
and 100d. None of the preparation steps needs a machine-error seed.

[optics.py](fccee_tuning/machine/optics.py) prepares the nominal working point,
interpolates the squeeze strengths and stores Twiss tables.
[response_cache.py](fccee_tuning/responses/response_cache.py) reads and writes global and IP response
matrices. The three IP fits use [parallel_response](fccee_tuning/responses/ip_references.py) to
divide the columns among independent nominal lines and restore their Vary
order. The worker count is set by `response_workers` in 100c and 100d.

Edit `SEED`, `OUTPUT_DIR` and the threading settings at the top of
[101_correct.py](101_correct.py). Choose a fresh output directory to keep a
previous run. Starting 101 removes any old `final_machine.json.gz` there.
Run `python 101_correct.py` or use IPython.

```ipython
%run 101_correct.py
```

[commissioning_run.py](fccee_tuning/commissioning/commissioning_run.py) loads the prepared references,
installs the errors and knobs, applies the fixed taper, and calls
[CommissioningWorkflow.run](fccee_tuning/commissioning/commissioning_workflow.py).
For a Python driver, import the entry point directly from the package.

```python
from fccee_tuning import CommissioningRunConfig, run_commissioning

config = CommissioningRunConfig(seed=seed, reference_dir=reference_dir, output_dir=output_dir)
state = run_commissioning(config)
```

## Live progress viewer

Start the read-only viewer in a separate terminal.

```sh
python progress_viewer.py
```

Open [localhost:8765](http://127.0.0.1:8765), paste the printed output folder
into **Run folder**, and click **Monitor**. The viewer follows `progress.jsonl`
and can replay a saved run. Use one tab per folder. Closing a tab leaves
the simulation running. The viewer uses existing readings and draws no noise.

Under **IP and chromatic corrections**, the momentum plots follow the
active correction as each iteration finishes. **Coupling** shows the joint Dy
and coupling correction. **Optics** shows the normal-quadrupole correction. Hover over
or tap a marker to compare all quantities at the same momentum offset
relative to the synchronous reference. Both tabs include the on-momentum
point at Δδ = 0. Optics errors use the clean reference at each momentum,
including zero. Older logs may lack the center point on the Optics tab.
Only markers represent samples.

Choose an iteration to hold its readings on screen. Rejected steps show
the settings kept from the preceding iteration. Choose **Latest** to follow
live updates again, or **Final** to see the retained result for a completed
stage. The iteration controls affect the plots only. The table below always
shows the latest readings. Expand **Objective convergence** below it
to see how each correction progressed.

## Inspect the result in IPython

Start with the selected machine and the **final** warnings.

```python
quality['tracking_ready'], quality['targets_met'], quality['final_warnings']
output                          # selected file
line, twiss                     # retained machine and its synchronous optics
global_twiss                    # before the IP stages, also at the septum
workflow.stage_seconds
workflow.squeeze_history        # each proposal, decision and correction report
workflow.recovery               # None unless a retry ran
```

`quality['tracking_ready']` means 101 exported `final_machine.json.gz`.
A finite machine can miss targets and still be available for tracking.
`issues` and `warnings` include earlier stages. `final_issues` and
`final_warnings` refer to the retained optics. The same fields are saved in
`correction_quality.json`. See [correction_quality.py](fccee_tuning/commissioning/correction_quality.py)
for the limits and [commissioning_run.py](fccee_tuning/commissioning/commissioning_run.py) for export status.

### Inspect a correction in IPython

The names distinguish what the machine did from what the instruments reported.

| Expression | What it holds |
| --- | --- |
| `c.measurement` | The configured instrument or group of instruments |
| `c.retained_reading` | The observables the correction kept, including any readout errors |
| `reading.acquisition` | The machine state shared by instruments, with cached samples |
| `reading.twiss` | The raw Twiss table for that reading |
| `c.twiss` | The synchronous Twiss table of the retained reading |

For a completed IP stage, inspect its feedback and retained reading together.

```python
c = chromatic_dy_and_coupling_correction
# Also try waist_correction and chromatic_optics_correction.
reading = c.retained_reading
c.twiss, c.retained_knobs
c.optimizer.targets, c.optimizer.vary, c.optimizer.constraints
c.optimizer.response.matrix.shape
c.response_spec                 # metadata for the prepared response matrix
c.objective(reading)
c.history                       # one row per completed direction
c.result                        # fit summary before independent validation
reading.acquisition.feedback_history
c.feedback.incoming_twiss       # fixed orbit and tune targets at entry
c.reference.twiss               # nominal machine
c.feedback.orbit_correction.optimizers
c.feedback.tune_correction.optimizer
```

Each IP correction keeps `c.initial_reading` fixed as the starting point.
Accepting a gain updates `c.retained_reading`. For the waist fit, inspect the
physical optics, response and weighted residuals from the same reading.

```python
c = waist_correction
reading = c.retained_reading
reading['alfx', 'ipa'], reading['betx', 'ipa']
reading.dmux[c.reference.bpm_indices]     # Includes the last-to-first pair
reading.uncertainty['betx']               # In physical beta units
c.optimizer.response['bpm_dmux']          # One row per BPM
cost, residual = c.objective(reading, return_residual=True)
status = c.optimizer.target_status(ret=True, expand=True, action_results=[reading])
```

For either chromatic fit, compare the same quantity
at the same momentum offset across the ideal, initial and retained optics.

```python
c = chromatic_dy_and_coupling_correction
d = .003
reading = c.retained_reading
c.reference_reading[d].dy, c.initial_reading[d].dy, reading[d].dy
reading[d].twiss.dy                      # Raw Dy before instrument errors
reading[d].acquisition                   # Acquisition at this offset
reading.acquisition.feedback_history     # Shared across the scan
c.optimizer.response_values(reading)     # Physical readings in optimizer row order
c.optimizer.response['bpm_dy']           # Synchronous Dy derivatives at the BPMs
c.optimizer.constraints['bpm_dy'].limit  # RMS limit in metres
c.bpm_coupling[d].tune_split             # Tune split frozen for the last skew direction
c.c_minus_constraints[d].limit           # C⁻ prediction limit including the margin
```

The skew correction uses the numerical momentum offset to select each C⁻
model. In `c.history`, the solver reports active nonlinear constraints by
tag in `row['solver']['active_constraints']`. Each gain trial reports
`predicted_c_minus` and `measured_c_minus` by momentum offset.

For global stages, `combined_correction.optics_correction.retained_reading`
holds the phase, dispersion and tune readings. The orbit correction retains
an `OrbitState` with the BPM table in `retained_reading.orbit_reading` and
the corrector strengths in `retained_reading.strengths`. Later stages can change
the shared line. Use `twiss` for the
final optics and `report`, `ip_report` and `chromatic_optics_report` for the
workflow decisions. A skipped stage can have no correction object.

## Commissioning sequence

| Stage | What changes | What decides the next step |
| --- | --- | --- |
| [Threading and closure](fccee_tuning/corrections/corr_threading.py) | Steer through successive 2 km sections, then correct across the turn boundary | Transmission and BPM residuals determine which monitors are usable |
| [Initial orbit](fccee_tuning/corrections/orbit_cleanup.py) and [tunes](fccee_tuning/corrections/corr_tune.py) | Select a strength penalty, close the orbit and find stable periodic optics at high β* | Keep the chosen penalty for subsequent optics points |
| [Global correction](fccee_tuning/commissioning/commissioning_correction.py) | Alternate coupling and vertical dispersion, phase advances and horizontal dispersion, with orbit/tune feedback | Require the enabled goals before squeezing |
| [Squeeze](fccee_tuning/commissioning/commissioning_workflow.py) | Lower β* in logarithmic steps and enable chromaticity correction | Use the actual step to the selected optics point. Retry a rejected step at a closer prepared point |
| [Polishing](fccee_tuning/commissioning/commissioning_workflow.py) | Tighten the coupling limit and correct Q′ | Retain the endpoint and save `global_machine.json.gz` |
| [IP waist](fccee_tuning/corrections/corr_waist.py) | Use normal quadrupoles to center the waist and restore β* at four IPs | Accept a lower measured cost and record the remaining mismatch |
| [Chromatic Dy and coupling](fccee_tuning/corrections/corr_chromatic_dy_and_coupling.py) | Use skew trims on momentum and at Δp/p = ±0.003 and ±0.006 | Check coupling, dispersion and preservation of the waist on the saved machine |
| [Chromatic optics](fccee_tuning/corrections/corr_chromatic_optics.py) | Fit off-momentum phase advances, Dx and tunes with IR quadrupoles | Require improvement after reload and pass the independent validation grid |

### Global optics and radiation

[100b](100b_prepare_responses.py) compensates energy loss once on the ideal
ring at nominal β*. It saves magnet tapers and cavity phase offsets by name
in `global_responses_5d/taper.json`. Every seed and squeeze point uses these
settings. Mean radiation is on from threading. At each point a clean 6D
Twiss supplies the local `delta0`. Periodic correction uses `method='5d'`
with `radiation_method='kick_as_co'`, closing the transverse orbit and
momentum while allowing a one-turn change in zeta.
[machine_preparation.py](fccee_tuning/machine/machine_preparation.py) configures radiation and
applies the fixed taper. [optics.py](fccee_tuning/machine/optics.py) defines the reference and
correction Twiss calculations.

[CommissioningCorrection](fccee_tuning/commissioning/commissioning_correction.py) takes an explicit
nominal Twiss table, including both chromaticities. Commissioning uses only
the β* points prepared by 100b. It loads the saved reference and responses
together and chooses the nearest prepared point below the current β* for
each proposal.

After a rejection, the squeeze restores the accepted machine, halves the
actual logarithmic step and selects the nearest prepared point strictly
between the accepted and rejected β*. If there is no intermediate point,
the squeeze stops at the last accepted machine. To allow smaller steps,
add intermediate optics indices to `OPTICS_INDICES` in 100b and rerun it.

Only 100b and the separate error ramp build global responses inside
[nominal_reference](fccee_tuning/machine/machine_preparation.py). This keeps errors and correction
trims disabled throughout preparation and restores the switches on exit.

`CommissioningCorrection.correct()` runs coupling and optics correction in order,
then applies chromaticity correction when enabled and the on-momentum goals pass.
The defaults in [commissioning_settings.py](fccee_tuning/commissioning/commissioning_settings.py) use
the following global criteria.

| Observable | Criterion |
| --- | --- |
| [Orbit](fccee_tuning/corrections/orbit_cleanup.py) | Aim for 50 µm RMS in each plane. Readiness requires at most 100 µm RMS and 2 mm peak |
| [Coupling and vertical dispersion](fccee_tuning/corrections/corr_coupling.py) | C⁻ below 0.003, tightened to 0.0003 in polishing. Dy RMS below 3 mm |
| [Phase advances and horizontal dispersion](fccee_tuning/corrections/corr_optics.py) | Phase RMS below 0.0003 turns and peak below 0.01 turns per plane. Dx RMS below 1 mm |
| [Tunes](fccee_tuning/corrections/corr_tune.py) | Absolute error below 10⁻⁵ in each plane |
| [Chromaticity](fccee_tuning/corrections/corr_chromaticity.py) | Tolerance of 0.1 in each plane |

Global orbit feedback aims for zero BPM readings, including instrument errors.
The initial cleanup scans the penalty on total installed kicks. It reuses
the two response SVDs across weights. Once a usable state meets the orbit
target, smaller total kick strength takes precedence over further RMS reduction.

The global coupling fit [rescales the complex RDT errors at the measured tunes](docs/response_matrices.pdf)
to reuse the response at the reference tunes. Section 6.3 derives the factors
for `f1001` and `f1010`. The fit leaves Dy unchanged, and trial acceptance
uses the original readings.

### IP stages and recovery

The commissioning line starts at `septum.p` and keeps that origin through
the IP stages. [optics.py](fccee_tuning/machine/optics.py) defines `COMMISSIONING_START` for both
preparation and correction. Each 5D Twiss uses the local synchronous
momentum at the septum plus the requested momentum offset. Checkpoint
reloads verify the origin and fixed taper before correction resumes.

[Orbit/tune feedback](fccee_tuning/corrections/orbit_tune_feedback.py) restores the orbit and tunes
measured at the start of each IP fit. It uses the nominal global responses, lattice-frame
positions and no simulated BPM noise. Calibration and live waist correction
rerun orbit correction after each tune change. The live chromatic stages
can reuse the post-tune reading if both orbit RMS values are within 1 nm
and both tune errors are within 10⁻⁶.

The default IP acceptance limits are 0.03 for |α|, 0.5% for relative β*
error, 1 µm for |Dy|, 0.0005 for C⁻ and 0.0003 for each IP coupling RDT
magnitude. [The distributed limits](fccee_tuning/commissioning/correction_quality.py) also cover BPM
RDTs and off-momentum changes relative to the waist. A missed waist goal
can still proceed to the skew fit.

In both chromatic corrections, `settings` holds the stage parameters and
`ip_settings` holds the absolute IP goals. During the skew fit,
`preservation_limits` allows for the waist error measured at entry. The
optics fit also uses `skew_settings` when checking inherited coupling and
dispersion limits.

Both chromatic corrections expose the same three checks.

- `is_accepted(candidate_reading, reading)` decides whether to keep a gain trial.
- `check_goals(reading)` returns one dictionary per unmet limit, with
  `observable`, `delta`, `value` and `limit`. An empty list means the reading
  passes. The skew fit uses BPM RDTs during gain trials and checks
  measured C⁻ after the fit. Chromatic optics rejects new or worsening
  violations of the incoming IP limits.
- `validate_checkpoint(path)` calls `c.measurement.measure_checkpoint(path)`
  to read the saved machine without feedback or noise, leaving `c.retained_reading` unchanged.
  The skew correction checks the absolute IP goals again, even if it
  allowed a larger incoming waist error during the fit. Chromatic optics
  also requires a lower objective and a valid scan over the wider momentum
  grid.

To compare the two waist criteria on the same retained skew reading, run

```python
c = chromatic_dy_and_coupling_correction
c.check_goals()               # Preserve the incoming waist
c.check_goals(absolute=True)  # Check the design tolerances
```

For chromatic optics, a pre-existing IP violation can still appear in the
final report even if the fit improves it enough to pass the acceptance checks.

```python
c = chromatic_optics_correction
c.check_goals()                       # Check whether the scan passes the fit criteria
c.check_goals(absolute_ip_only=True)  # List all IP violations, including inherited ones
```

The progress viewer receives text labels for failures. The correction keeps
the underlying dictionaries in its trial history.

For the validation points at ±0.8% and ±0.9%, the closed-orbit search
starts from the measured orbit at ±0.6% on the same side of nominal.
This reduces the initial position error caused by dispersion at the septum.
The solver still computes the orbit at each requested momentum.

Chromatic optics keeps the verified incoming machine if it finds no
improving step or its serialized candidate fails independent validation.
The workflow restores the incoming reading and both feedback corrections.
The fit history still describes the attempted steps. Inspect
`chromatic_optics_report['retained_input']` for the selection.

Absolute IP, on-momentum C⁻, BPM dispersion and BPM RDT misses warn above
twice the target. Orbit, tune and waist-relative preservation checks keep
their original limits. Final coupling or dispersion warnings trigger one
recovery attempt on a separate line from `ip_correction/after_waist.json.gz`.
It retries the skew fit and repeats the IP stages. The retry must reduce the
number of final warnings without introducing or worsening any warning at
any offset. See `workflow.recovery` and `recovery/progress.json`.

## Package layout

Run the numbered scripts and `progress_viewer.py` from the checkout root.
The implementation lives in [fccee_tuning](fccee_tuning/).

| Location | Contents |
| --- | --- |
| [machine](fccee_tuning/machine/) | Lattice layout, preparation, errors, correction knobs and optics |
| [corrections](fccee_tuning/corrections/) | Individual corrections, measurements, constraints, feedback and optimization |
| [responses](fccee_tuning/responses/) | Response builders, caches and IP references |
| [commissioning](fccee_tuning/commissioning/) | Settings, squeeze and error ramp workflows, progress and quality checks |
| [transmission](fccee_tuning/transmission/) | Injection, tracking and plots |
| [progress_log.py](fccee_tuning/progress_log.py) | Shared JSON reporting and live progress records |

For existing notebooks and drivers, change `import corr_optics` to
`from fccee_tuning.corrections import corr_optics`. The individual module
names are unchanged.

## Correction module interface

Each `corr_*` module lists its public workflow entry points in `__all__`.
For example, `corr_optics` exposes `install_optics_knobs` and
`build_optics_correction`. The optics, coupling, tune and chromaticity
builders all return a [Correction](fccee_tuning/corrections/correction.py). For startup,
[corr_tune](fccee_tuning/corrections/corr_tune.py) also exposes `find_stable_twiss` and `scan_tunes`.
Both take the tune correction as their first argument.

Each stage defines its measurement below the public entry points. Shared
beta and dispersion readings live in [measurement.py](fccee_tuning/corrections/measurement.py).
The three IP stages use [IPOpticsMeasurement](fccee_tuning/corrections/measurement.py) to combine
the individual readings at each momentum.

[build_waist_correction](fccee_tuning/corrections/corr_waist.py) defines the knobs and calls
`build_waist_targets` for the fit. Two tune targets and ten vector targets
give 15,900 response rows on the reference ring. `WaistMeasurement` reads
the physical optics independently of this list. For example, both the fit
and diagnostics read `betx` in metres. Only the IP target takes its natural
logarithm.

During calibration, `nominal=True` builds the correction for
`correction.measure_response()`. On a seed, the builder checks and attaches
the prepared response. `WaistMeasurement.measure()` resets and runs feedback
for each probe and trial. Use `waist_correction.retained_reading` to inspect the
retained reading without changing the machine.

Both chromatic corrections inherit directly from [Correction](fccee_tuning/corrections/correction.py).
Their constructors build the same optimizer for nominal probes and live
fits. [Chromatic Dy and coupling](fccee_tuning/corrections/corr_chromatic_dy_and_coupling.py) uses
74 targets for 103,371 rows. [Chromatic optics](fccee_tuning/corrections/corr_chromatic_optics.py)
uses 40 objective targets and 16 constraint-only targets for 95,352 rows.
The live builders attach the prepared response. The correction decides
which trials to keep.

- **Installation.** [Machine preparation](fccee_tuning/machine/machine_preparation.py) calls the
  five global `install_*_knobs` functions once per line. IP stages reuse
  installed trims.
- **Construction.** Global builders take a `reference_twiss` table. The IP
  builders take a `reference` with nominal optics and the IP and BPM indices.
  The correction holds its measurement
  and optimizer separately. The targets register the measurement as an
  Xdeps action, so the optimizer can use a reading supplied by the correction.
  [CommissioningCorrection](fccee_tuning/commissioning/commissioning_correction.py) supplies shared
  instruments, random streams and cached responses. For a
  clean reference, 100b uses the same builders without cached responses.
  The live IP builders take the prepared response as `response` and its
  metadata as `response_spec`. The waist specification comes from the saved
  optimizer layout. Both chromatic stages compare the current row and knob
  definitions with the saved specification before using the matrix.
- **Execution.** The workflow supplies stage-specific inputs and feedback.
  The global tune, coupling, phase and chromaticity corrections take
  `correction.correct(reading=..., ...)` and return `result.initial_reading`
  and `result.retained_reading` alongside the report. Inspect `correction.measurement`
  and `correction.optimizer` to follow the calculation. Orbit exposes
  `correction.optimizers` for the two planes. [OrbitCleanup](fccee_tuning/corrections/orbit_cleanup.py)
  takes that same correction and searches for the strength penalty.

[Threading](fccee_tuning/corrections/corr_threading.py) exposes `thread_trajectory` and
`close_trajectory`. It works on successive tracked sections before a
periodic orbit is available.

## Defining a measurement

Implement `Measurement._extract(acquisition)` to return an `xt.Table`.
Copy any arrays that instrument effects can modify. If the table also holds
scalars or metadata, list only row-dependent arrays in `col_names`, including
`name`. See [DispersionMeasurement](fccee_tuning/corrections/measurement.py) for a simple example and
[PhaseOpticsMeasurement](fccee_tuning/corrections/corr_optics.py) for a composite reading.

The base class supplies zero uncertainties for columns other than `name`
when the table omits `uncertainty`. Provide an explicit dictionary for scalar
or inherited uncertainties. The optional hooks `_apply_systematics(reading, twiss)`
and `_apply_noise(reading)` update the table in place. Ideal acquisitions
skip both hooks. `_validate(reading)` runs in either case.

Use `measurement.read(acquisition=acquisition)` to read an existing machine state.
Repeated calls on the same measurement and acquisition share the sampled
arrays, so treat the returned tables as read-only. Each momentum offset
has its own cache. For a single momentum, use `measurement.from_twiss(twiss=twiss)`
for a fresh acquisition.

Constructing a `MultiMomentumMeasurement` only configures the instruments.
Each chromatic correction acquires the incoming machine and reads the instruments
before setting preservation limits. The skew stage starts with the Twiss table
from the waist stage.

```python
acquisition = measurement.scan(on_momentum_twiss=feedback.incoming_twiss, ideal=nominal)
initial_reading = measurement.read(acquisition=acquisition)
self.retain_initial(reading=initial_reading)
```

`scan` requires `on_momentum_twiss` by keyword. It uses this table directly
and computes the requested offsets. Normal optics can also supply
`off_momentum_twiss` to reuse the offset tables from the skew stage.
During calibration this initial scan also supplies `c.reference_reading`.
On a seed, `read_reference()` reads the saved nominal tables without running
feedback or drawing noise.

For a fresh scan, `c.measurement.measure()` runs orbit/tune feedback
on momentum, then measures the off-momentum optics with those same trims.
This can change the live line. To inspect the retained scan without running
feedback again, use `c.retained_reading` or call
`c.measurement.read(acquisition=c.retained_reading.acquisition)`.

## Follow one correction

For a global phase-optics step, start in [corr_optics.py](fccee_tuning/corrections/corr_optics.py).

1. `PhaseOpticsMeasurement` extracts adjacent BPM phase advances, Dx and tunes
   from an [acquisition](fccee_tuning/corrections/measurement.py). A shared acquisition keeps the
   readings from the same point together. Reusing it avoids drawing noise twice.
2. `build_optics_correction` sets reference values and weights, then
   selects the quadrupole trims. If no saved response is supplied, the builder
   calls `normal_quadrupole_response` in the optimizer's target and vary order.
3. [CorrectionOptimizer](fccee_tuning/corrections/correction_optimizer.py) proposes a physical knob
   increment from the saved reading and response. The unconstrained solve
   uses Xdeps `compute_lstsq_step`. The two chromatic fits use
   [constraints](fccee_tuning/corrections/constraints.py) and SciPy SLSQP for the predicted step.
4. [Correction.scan_gains](fccee_tuning/corrections/correction.py) installs a trial, runs the configured
   feedback and measures the actual machine. `is_accepted` decides whether
   to keep the candidate. Global optics accounts for phase noise when testing
   improvement. A rejected scan restores the retained trims and feedback state.
5. The goal checks physical tolerances. A smaller fit cost alone does not
   establish that all goals are met.

To inspect a prediction after a fit, use a retained reading. This does
not install the proposed step or take a new measurement.

```python
c = combined_correction.optics_correction
reading = c.retained_reading
dk = c.correction_direction(reading)
c.objective(reading), c.predicted_objective(reading=reading, dk=dk)
```

`c.measure()` can run feedback, and `c.scan_gains(dk=dk)` can
change the machine. Use `c.history` and `c.last_trial` to inspect earlier
decisions without replaying them.

### Weights and constraints

For a response `R`, measured observables `y` and knobs `k`, the linear
prediction uses the following cost.

```math
J(\Delta k) = \| W(y + R\Delta k - y_{\rm target}) \|_2^2
+ \lambda^2 \| S^{-1}(k + \Delta k - k_{\rm ref}) \|_2^2 .
```

`W` contains the target weights. `S` contains the physical scales from
`Vary.weight`. The knob penalty uses `knob_regularization_weight` for λ
and `knob_regularization_target` for the reference. Global orbit cleanup
penalizes total kicks relative to zero, using the square root of
`corrector_strength_weight` for λ. The IP fits penalize changes from the
initial knob values of each stage. With no reference, the penalty applies
to the proposed increment. Changing λ leaves the scaled response and its
SVD unchanged.

A constraint bounds a predicted reading. For example, an RMS bound on
a group of N rows limits the squared distance from its center to N times
the squared limit. A row used only in a constraint has no contribution
to the objective. See [constraints.py](fccee_tuning/corrections/constraints.py) for the prediction
and [BPMCoupling](fccee_tuning/corrections/corr_chromatic_dy_and_coupling.py) for the phase-sensitive C⁻ check.

## Change a fit

For an existing observable or installed knob, edit the target or vary list
in the stage builder. These declarations must determine the measured residuals,
the response order, the weights and the saved layout. Regenerate the relevant
responses and check that a step from a saved reading follows the new fit.

- **Analytical responses** map targets to observable derivatives and varies
  to magnets by name. See [orbit](fccee_tuning/corrections/corr_orbit.py), [phase optics](fccee_tuning/corrections/corr_optics.py),
  [coupling](fccee_tuning/corrections/corr_coupling.py) and the [response equations](docs/response_matrices.pdf).
  Threading first selects causally reachable BPMs for each section.
- **Waist targets** select physical columns by name or with a callable.
  For example, to preserve horizontal momentum at the IPs, add
  `target('px', at=ips, value=initial_reading['px', ips], weight=1/1e-6, tag='ip_px')`
  to `build_waist_targets` in [corr_waist.py](fccee_tuning/corrections/corr_waist.py). The weight here
  is illustrative. Rerun [100c](100c_prepare_ip_responses.py) after changing
  the fit or switching from the previous scalar waist layout. The source
  fingerprint selects a new cache directory.
- **Chromatic corrections** declare `self.vary`, `self.targets` and
  `self.constraints` in each stage's `__init__`. On momentum, the skew
  correction targets the design waist and zero coupling. The normal
  correction preserves the incoming waist and coupling. Both declare
  separate targets for the real and imaginary parts of `f1001` and
  `f1010` at the IPs and BPMs. In a loop over momentum offsets, use
  `lambda reading, d=d: reading[d].y[ip] - reading[0.].y[ip]` to keep
  each target tied to its own offset. The optimizer puts objective rows
  first and appends distinct constraint-only rows in first-use order.
- **Skew quadrupoles** in
  [corr_chromatic_dy_and_coupling.py](fccee_tuning/corrections/corr_chromatic_dy_and_coupling.py)
  use the same four BPM RDT vectors for the objective, the two RMS limits
  and the C⁻ prediction. Rerun
  [100c](100c_prepare_ip_responses.py) after changing these declarations.
- **Normal quadrupoles** in [corr_chromatic_optics.py](fccee_tuning/corrections/corr_chromatic_optics.py)
  limit off-momentum Dy. To minimize it as well, change the local `dy`
  target from `value=None` to `value=0.` and add `self.targets.append(dy)`.
  Its RMS constraint will share the same response rows. Rerun
  [100d](100d_prepare_off_momentum_responses.py) after editing the fit.
- **New observables** may need a [measurement](fccee_tuning/corrections/measurement.py) and
  a derivative. Add instrument effects in `_apply_systematics` or
  `_apply_noise`. Global defaults use 1 µm BPM noise, 0.0001 turns of
  phase noise and 0.00125 RMS complex RDT noise, with independent streams.
- **Goals and guards** are explicit. Decide separately whether the new
  observable should stop a fit, reject a trial or produce a warning.

For example, the [skew correction](fccee_tuning/corrections/corr_chromatic_dy_and_coupling.py)
uses one target to preserve incoming on-momentum BPM Dy and to limit
its absolute RMS.

```python
bpm = measurement.reference.bpm_indices
norm = measurement.reference.bpm_norm  # square root of the number of BPMs
incoming = self.initial_reading[0.]
dy = measurement.target(lambda reading: reading[0.].dy[bpm],
                        value=incoming.dy[bpm], weight=1/(1e-4*norm), tag='bpm_dy')
self.targets.append(dy)
self.constraints.append(Constraint.rms(targets=dy, limit=settings.dy_limit_m, tag='bpm_dy'))
```

For a constraint-only quantity, pass `value=None` and use the target only
in the constraint. For a complex IP RDT, use
`Constraint.norm(targets=[real, imag], limit=tol, per_component=True)` to bound
the magnitude independently at each IP. Without `per_component`, one
limit applies to the norm of the entire concatenated vector.

Use `Constraint.nonlinear` to bound a scalar function of predicted observables.
For example, the skew correction limits C⁻ at each momentum using four BPM
vectors. The prediction takes the real and imaginary parts of `f1001` first,
then the real and imaginary parts of `f1010`.

```python
Constraint.nonlinear(
    targets=bpm_f1001 + bpm_f1010,
    function=c_minus_from_bpm_rdts,
    gradient=c_minus_from_bpm_rdts.gradient,
    upper=c_minus_limit*(1-settings.phase_margin),
    tag=prefix+'c_minus',
)
```

Both callbacks receive a flat array of unweighted values in target order.
The gradient returns one derivative per input value. The optimizer uses
the response matrix to convert these to derivatives with respect to the knobs.

[IP cache checks](fccee_tuning/responses/ip_references.py) include the lattice, taper, momentum
grid, readout, nominal feedback, probe and fit declarations. The binding
step checks the actual layout against the saved one. Changing a live gain
scan, stopping rule or report alone should leave the response usable.
The move into `fccee_tuning` preserves existing cache keys by spelling the
moved local imports as before when hashing the probe source.
After changing a probe, test both regeneration and rejection of stale data.

## Error ramp

Run [101b_correct_error_ramp.py](101b_correct_error_ramp.py) at nominal β*
with 4D optics. It builds clean responses in memory at full nonlinear
strength, then starts at zero errors and nonlinear strength. Both increase
together. Readout noise is disabled and BPM alignment errors remain.
Chromaticity correction starts during polishing.

[ErrorRampWorkflow](fccee_tuning/commissioning/error_ramp_workflow.py) and
[CommissioningWorkflow](fccee_tuning/commissioning/commissioning_workflow.py) both use
[CommissioningCorrection](fccee_tuning/commissioning/commissioning_correction.py). Each workflow controls
its own step size, rollback and polishing. The ramp writes `experiments/error_ramp/final_machine.json`
on completion or `partial_machine.json` for an incomplete returned result.
It ends after global polishing.

## Transmission

Tracking is a separate run. Set `MACHINE` in [110_transmission.py](110_transmission.py)
to the selected file, choose a fresh `OUTPUT_DIR` and run `python 110_transmission.py`.
The hybrid launch fixes the betatron amplitude and solves for the energy
offset using the local dispersion and the synchronous radiation sawtooth.
The default clearance is four circulating and 2.5 injected RMS beam sizes
plus a 2.8 mm gap at `septum.p`. The 25 mm circular aperture at the launch
point does not model septum interception.

The defaults track 50 particles for 6,000 turns, with beam-beam lenses at
the four IPs and quantum beamstrahlung. Strong-bunch population, energy
spread and bunch length are independent inputs. The script saves the launch
geometry, settings, input hashes, checkpoints, survival and profile plots.
See [transmission.py](fccee_tuning/transmission/transmission.py) and [transmission_tracking.py](fccee_tuning/transmission/transmission_tracking.py).

## Lattice and errors

The [LCC_108.4.0 lattice](lattice/) uses the positron ring `env.z_p` without
solenoids. The [large-beta optics workflow](large_beta_optics/README.md)
uses `lattice/fccee.json` and `lattice/optics_z.json`. Commissioning loads
the matched machine and installs errors and correction knobs in memory.

[The error recipe](fccee_tuning/machine/error_recipe.py) uses the aperture parity in the
[August magnet tables, slides 9–10](https://indico.cern.ch/event/1721388/contributions/7241892/attachments/3332620/5970546/260826_tuning.pdf#page=9).
Adjacent arcs alternate apertures. Even normal and odd skew systematic
terms reverse in dipoles, and odd normal and even skew terms reverse in
quadrupoles. Arc 0 keeps the left-aperture dipole signs, so systematic b4
alternates between +0.5 and −0.5 units. The metadata records
`systematic_sign_convention='aperture_parity_v1'`. Auxiliary `ssxt`
sextupoles use the other arc element tolerances. SF/SD trim-coil errors
apply only to SF/SD magnets.

## Tests and references

Run `python -m pytest -q tests` for response, readout, correction, rollback
and viewer tests. Full commissioning and transmission are separate numerical runs.

- [FCC-ee response matrices and coupling](docs/response_matrices.pdf) covers the correction
  equations, tune rescaling of the RDTs (§6.3) and reconstruction of C⁻ (§6.4).
- [Phase-averaged radiation balance](docs/phase_averaged_radiation_balance.pdf)
- [FCC-ee optics tuning working group](https://indico.cern.ch/category/18470/)

Build the two notes independently from the repository root.

```sh
make -C docs
make -C docs DOCUMENT=phase_averaged_radiation_balance
```
