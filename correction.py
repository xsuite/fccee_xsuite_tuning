"""Iteration and gain selection for corrections with a retained measurement."""

import logging
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from measurement import IPOpticsMeasurement, MultiMomentumAcquisition
from optics import ip_twiss


logger = logging.getLogger(__name__)


IP_GAINS = (1., .5, .25, .125, .0625)
IP_KNOB_REGULARIZATION_WEIGHT = .03


class Correction:
    """Propose from a saved reading and judge each gain on the machine.

    The stage owns measurement (including feedback), acceptance and the
    settings needed to restore the retained machine. Only an accepted trial
    advances the starting point for the next direction.
    """

    measured = retained_metrics = accepted_knob_values = None
    orbit_tune_feedback = _feedback_state = None
    report = last_trial = direction = None
    history = result = retained_objective = scan_stop_reason = None
    max_orbit_failures = max_consecutive_orbit_failures = None
    iterations_attempted = accepted_steps = 0
    prepare_fit = max_trim_change = None
    knob_regularization_weight = 0.
    knob_regularization_target = None
    trial_errors = (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError)
    retry_set_errors = True
    error_format = staticmethod(str)

    def __init__(self, line, *, measurement, optimizer, max_trim_change=None,
                 prepare_fit=None, validate_reading=None,
                 baseline_failure_status='failed', min_iterations=0):
        self.line = line
        self.optimizer = optimizer
        self.measurement = measurement
        self.knobs = [vary.name for vary in optimizer.vary]
        self.max_trim_change = max_trim_change
        self.prepare_fit = prepare_fit
        self.validate_reading = validate_reading
        self.baseline_failure_status = baseline_failure_status
        self.default_min_iterations = min_iterations
        self.noise_margin_sigma = None

    @property
    def feedback(self):
        return self.orbit_tune_feedback

    @property
    def last_twiss(self):
        return self.twiss

    @property
    def knob_names(self):
        feedback = self.orbit_tune_feedback
        if feedback is None:
            return self.knobs
        return list(dict.fromkeys([*self.knobs, *feedback.knob_names]))

    @property
    def twiss(self):
        return self.measured.twiss

    # Keep the inner result with the outer reading, without retaining the response matrices.
    _snapshot_fields = ('measured', 'retained_metrics', 'accepted_knob_values', 'report',
                        'direction', 'iterations_attempted', 'accepted_steps',
                        'orbit_tune_feedback', '_feedback_state', 'last_trial',
                        'history', 'result', 'retained_objective', 'scan_stop_reason',
                        'max_orbit_failures', 'max_consecutive_orbit_failures')

    def snapshot(self):
        return {name: getattr(self, name) for name in self._snapshot_fields}

    def restore_snapshot(self, state):
        """Restore the inner result. The outer correction installs the trims."""
        for name, value in state.items():
            setattr(self, name, value)

    def _capture_settings(self, acquisition, *, knob_values=None, line=None):
        """One Twiss can supply several corrections, each with its own trims."""
        if not hasattr(acquisition, '_correction_settings'):
            acquisition._correction_settings = {}
        snapshots = acquisition._correction_settings
        knobs = self.knob_names
        names = tuple(knobs)
        if names not in snapshots:
            if line is None:
                line = self.line
            if knob_values is None:
                knob_values = line.get(knobs)
            values = np.array(knob_values, dtype=float)
            feedback = self.orbit_tune_feedback if line is self.line else None
            snapshots[names] = values, feedback.snapshot() if feedback is not None else None
        return snapshots[names]

    def capture_settings(self, acquisition, *, iterations=(), line=None):
        """Expose the two groups separately for IP objectives and diagnostics."""
        values, _ = self._capture_settings(acquisition, line=line)
        acquisition.knob_values = values[:len(self.knobs)]
        acquisition.feedback_values = values[len(self.knobs):]
        acquisition.iterations = iterations
        return acquisition

    def retain_initial(self, measured):
        """Keep the first reading and its trims as the fixed reference for the fit."""
        self.initial = measured
        self.knob_regularization_target = measured.acquisition.knob_values
        self.retain(measured)

    def trim_report(self):
        """Record the physical settings at stage entry and on the line being saved."""
        before = self.initial.acquisition.knob_values
        after = self.line.get(self.knobs)
        return {name: dict(before=float(start), after=float(end))
                for name, start, end in zip(self.knobs, before, after, strict=True)}

    def retain(self, measured):
        """Select a reading without installing it on the machine."""
        self.accepted_knob_values, self._feedback_state = self._capture_settings(measured.acquisition)
        if measured is not self.measured:
            self.retained_metrics = self.retained_objective = None
        self.measured = measured

    @property
    def retained_knobs(self):
        """Return just the stage knobs, in the order used by its direction."""
        return self.accepted_knob_values[:len(self.knobs)]

    def restore(self, acquisition=None):
        """Reinstall stage and feedback trims without another measurement."""
        if acquisition is None:
            values, state = self.accepted_knob_values, self._feedback_state
        else:
            values, state = acquisition._correction_settings[tuple(self.knob_names)]
        self.line.set(self.knob_names, values)
        if self.orbit_tune_feedback is not None:
            self.orbit_tune_feedback.restore(state)

    def _fit_options(self, measured):
        """Use the same physical point and penalty for scoring and solving."""
        values, _ = self._capture_settings(measured.acquisition)
        return dict(knob_values=values[:len(self.knobs)],
                    knob_regularization_weight=self.knob_regularization_weight,
                    knob_regularization_target=self.knob_regularization_target)

    def objective(self, measured, *, return_residual=False):
        return self.optimizer.objective(measured, return_residual=return_residual,
                                        **self._fit_options(measured))

    def predicted_objective(self, measured, dk, *, return_change=False):
        return self.optimizer.predicted_objective(measured, dk, return_change=return_change,
                                                  **self._fit_options(measured))

    def correction_direction(self, measured, *, return_info=False):
        """Propose physical increments without installing them on the line."""
        dk = self._direction(measured)
        if not np.all(np.isfinite(dk)):
            raise ValueError('Non-finite correction direction')
        return (dk, None) if return_info else dk

    def apply_step(self, measured):
        """Apply one full direction. The feedback loop owns readback and acceptance."""
        dk = self.correction_direction(measured)
        values = self._fit_options(measured)['knob_values']
        self.line.set(self.knobs, values + dk)
        return dk

    def _direction(self, measured):
        # A transformed reading is only for the solve. Score the original reading.
        fit = measured if self.prepare_fit is None else self.prepare_fit(self.optimizer, measured)
        direction = self.optimizer.correction_direction(fit, **self._fit_options(measured))
        if self.max_trim_change is not None:
            largest = np.max(np.abs(direction))
            if largest > self.max_trim_change:
                direction *= self.max_trim_change / largest
        return direction

    def _reset_iterations(self):
        # Replace these objects so a parent snapshot still owns the old run.
        self.history = []
        self.result = self.direction = self.last_trial = self.scan_stop_reason = None
        self.iterations_attempted = self.accepted_steps = 0

    def _iterate(self, *, max_iterations, initial_objective, min_iterations=0, report=None):
        """Keep one history row per attempted direction, including declined solves."""
        self.retained_objective = initial_objective
        if self.retained_metrics is None:
            self.retained_metrics = self.optimizer.compute_metrics(self.measured)
        if min_iterations == 0 and self._goal(self.measured):
            return self._result(initial_objective, 'targets_met')

        for index in range(max_iterations):
            previous = self.retained_objective
            self.iterations_attempted += 1
            self.direction, solver = self.correction_direction(self.measured, return_info=True)
            if self.direction is None:
                accepted, trials = False, []
            else:
                accepted, trials = self.scan_gains(self.direction, iteration_cost=previous)
            if accepted:
                self.accepted_steps += 1
            row = dict(iteration=index, accepted=accepted, accepted_steps=self.accepted_steps,
                       objective=self.retained_objective, metrics=self.retained_metrics, trials=trials)
            reason = self._finish_step(row, solver, previous)
            self.history.append(row)
            if report is not None:
                report(row)
            if reason:
                break
            if self.iterations_attempted >= min_iterations and self._goal(self.measured):
                reason = 'targets_met'
                break
            if not accepted:
                reason = 'stalled'
                break
        else:
            reason = 'iteration_limit'
        return self._result(initial_objective, reason)

    def _result(self, initial_objective, reason):
        self.result = dict(initial_objective=initial_objective, objective=self.retained_objective,
                           attempts=self.iterations_attempted, accepted_steps=self.accepted_steps,
                           stop_reason=reason)
        return self.result

    def _scan_options(self, dk, current_cost):
        """Reset the per-direction orbit budget and reuse the starting score."""
        self.orbit_tune_feedback.consecutive_orbit_failures = 0
        if self.retained_metrics is None:
            self.retained_metrics = self._metrics(self.measured)
        self.retained_objective = self.retained_metrics['objective']
        return dict(diagnostics=self._feedback_diagnostics)

    def _feedback_diagnostics(self, trial, values, candidate):
        history = self.orbit_tune_feedback.history
        if len(history) == 1:
            trial.update(history[0])
        elif history:
            trial['feedback'] = history

    def _finish_step(self, row, solver, previous):
        return self.scan_stop_reason

    def _goal(self, measured):
        metrics = self.retained_metrics if measured is self.measured else None
        return self.optimizer.goal(measured, metrics=metrics)

    def scan_gains(self, dk, *, gains=None, diagnostics=None, error_format=None,
                   iteration_cost=None, **acceptance_options):
        """Try physical increments from the retained knobs. Return (accepted, trials).

        Each trial has gain, accepted, objective, metrics and error. Diagnostics
        receive the trial, proposed settings and candidate (None on failure).
        A rejected or interrupted scan restores the previous endpoint.
        The iteration loop supplies its cached cost. Standalone scans can
        evaluate the retained reading with the current fit settings.
        """
        gains = self.default_gains if gains is None else gains
        error_format = error_format or self.error_format
        measured = self.measured
        knobs = self.retained_knobs
        dk = np.asarray(dk, dtype=float)
        if dk.shape != knobs.shape or not np.all(np.isfinite(dk)):
            raise ValueError('Expected one finite physical increment per knob')
        self.scan_stop_reason = None
        options = self._scan_options(dk, iteration_cost)
        callbacks = (options.pop('diagnostics', None), diagnostics)
        options.update(acceptance_options)
        before = self.retained_objective
        trials = []
        retained = False
        try:
            for gain in gains:
                values = knobs + gain * dk
                trial, candidate = self._evaluate_trial(gain, values, measured, options, error_format)
                trials.append(trial)
                keep = trial['accepted']
                self.scan_stop_reason = self._trial_stop_reason(trial)
                objective, metrics = trial['objective'], trial['metrics']
                for callback in callbacks:
                    if callback is not None:
                        callback(trial, values, candidate)
                if keep:
                    self.retain(candidate)
                    retained = True
                    self.retained_objective = objective
                    self.retained_metrics = metrics
                self._record_trial(trial, before)
                if keep or self.scan_stop_reason:
                    break
        finally:
            if not retained:
                self.restore()
        return retained, trials

    def _evaluate_trial(self, gain, values, measured, options, error_format):
        """Install one candidate and check it without changing the retained reading."""
        self.last_trial = trial = dict(gain=gain, accepted=False, objective=None, metrics=None, error=None)
        if self.orbit_tune_feedback is not None:
            self.orbit_tune_feedback.history = []
        installed = False
        try:
            self.set(values)
            installed = True
            candidate = self.measure()
            keep, info = self.is_accepted(candidate, measured, return_info=True, **options)
        except self.trial_errors as error:
            if not installed and not self.retry_set_errors:
                raise
            trial['error'] = error_format(error)
            return trial, None
        trial.update(info, accepted=keep)
        return trial, candidate

    # Default policy for tune, coupling, optics and chromaticity corrections.
    def correct(self, *, measured, max_iterations, gains, orbit_tune_feedback=None,
                min_iterations=None, noise_margin_sigma=None,
                max_orbit_failures=None, max_consecutive_orbit_failures=None):
        """Backtrack directions and retain all accepted trims together.

        Optional feedback cleans the baseline orbit and runs on each trial.
        Its measurement must be the stage's own readout. Each call starts
        with fresh failure counters. Consecutive orbit failures can stop a
        direction and total failures can stop the call. With noise_margin_sigma,
        the improvement must exceed that many standard deviations of the
        objective difference between independent measurements.
        """
        if orbit_tune_feedback is None:
            from orbit_tune_feedback import GlobalOrbitTuneFeedback
            orbit_tune_feedback = GlobalOrbitTuneFeedback(self.measurement)
        orbit_tune_feedback.begin_correction(self, default_gains=gains)
        self.orbit_tune_feedback = orbit_tune_feedback
        self.default_gains = gains
        self.noise_margin_sigma = noise_margin_sigma
        if min_iterations is None:
            min_iterations = self.default_min_iterations
        self.max_orbit_failures = max_orbit_failures
        self.max_consecutive_orbit_failures = max_consecutive_orbit_failures
        self._reset_iterations()
        self.retain(measured)
        self.retained_metrics = self._metrics(measured)
        initial_objective = self.retained_objective = self.retained_metrics['objective']
        self.report = dict(before=self.retained_metrics, ready=False, trials=[])

        try:
            self._prepare_baseline(min_iterations)
            initial_objective = self.retained_metrics['objective']
            self._iterate(max_iterations=max_iterations, min_iterations=min_iterations,
                          initial_objective=initial_objective)
        except self.trial_errors as error:
            self._result(initial_objective, 'failed')
            self.report['error'] = str(error)
        except KeyboardInterrupt:
            self._result(initial_objective, 'interrupted')
        finally:
            self.restore()

        self._finish_report(min_iterations)
        return SimpleNamespace(initial_measurement=measured, measurement=self.measured,
                               twiss=self.twiss, report=self.report)

    def _prepare_baseline(self, min_iterations):
        """Retain a cleaned orbit only after the stage validates its new reading."""
        feedback = self.orbit_tune_feedback
        measured, metrics = self.measured, self.retained_metrics
        clean_orbit = feedback.orbit_correction is not None and (
            min_iterations or not self._goal(measured) or not feedback.orbit_ready(measured))
        if clean_orbit:
            measured, orbit_report = feedback.clean_orbit(measured)
            if measured is not self.measured:
                metrics = self._metrics(measured)
        self._validate(measured, metrics)
        if clean_orbit:
            self.retain(measured)
            self.retained_metrics = metrics
            self.report.update(baseline=metrics, baseline_orbit=orbit_report)
        self.report['ready'] = True

    def _finish_report(self, min_iterations):
        """Report the retained endpoint, including the outcome of inner feedback."""
        feedback = self.orbit_tune_feedback
        alternate_orbit = feedback.orbit_correction is not None
        orbit_ready = feedback.orbit_ready(self.measured) if alternate_orbit else None
        target_met = self._goal(self.measured)
        reason = self.result['stop_reason']
        if reason == 'failed' and not self.report['ready']:
            status = self.baseline_failure_status
        elif reason in ('failed', 'interrupted'):
            status = reason
        elif reason == 'orbit_failure_limit':
            status = 'failed'
        elif target_met and self.iterations_attempted >= min_iterations:
            status = 'converged'
        elif reason in ('stalled', 'consecutive_orbit_failure_limit'):
            status = 'stalled'
        else:
            status = 'iteration_limit'
        self.report.update(status=status, after=self.retained_metrics, target_met=target_met,
            stop_reason=reason if reason in ('orbit_failure_limit', 'consecutive_orbit_failure_limit') else None,
            iterations_attempted=self.iterations_attempted, orbit_failures=feedback.orbit_failures,
            orbit_ready=orbit_ready, alternate_orbit=alternate_orbit,
            orbit_only_if_needed=feedback.orbit_only_if_needed,
            alternate_tunes=feedback.tune_correction is not None,
            orbit_corrector_strength_weight=(float(feedback.orbit_corrector_strength_weight)
                                             if alternate_orbit else None))
        logger.debug('%s %s: %s', type(self.measurement).__name__, status, self.retained_metrics)

    def set(self, values):
        # Each candidate starts from the accepted orbit and tune trims too.
        if self.orbit_tune_feedback is None:
            self.line.set(self.knobs, values)
            return
        self.orbit_tune_feedback.restore(self._feedback_state)
        knobs = self.accepted_knob_values.copy()
        knobs[:len(self.knobs)] = values
        self.line.set(self.knob_names, knobs)

    def measure(self):
        measured, _ = self.orbit_tune_feedback.correct(co_guess=self.twiss.particle_on_co)
        self._capture_settings(measured.acquisition)
        return measured

    def is_accepted(self, candidate, measured, *, return_info=False):
        """Return the decision, optionally with candidate objective, metrics and stage checks."""
        before = (self.retained_metrics if measured is self.measured and self.retained_metrics is not None
                  else self._metrics(measured))
        after = self._metrics(candidate)
        info = {}
        if self.noise_margin_sigma is None:
            accepted = bool(after['objective'] < before['objective'])
        else:
            margin = self.noise_margin_sigma * np.sqrt(
                before['objective_variance'] + after['objective_variance'])
            info['noise_margin'] = float(margin)
            accepted = bool(np.isfinite(margin) and before['objective'] - after['objective'] > margin)
        try:
            self._validate(candidate, after)
        except self.trial_errors as error:
            # Keep the measured metrics and noise margin even when a guard fails.
            accepted = False
            info['error'] = str(error)
        if return_info:
            return accepted, dict(objective=after['objective'], metrics=after, **info)
        return accepted

    def _trial_stop_reason(self, trial):
        if trial['accepted']:
            return
        fb = self.orbit_tune_feedback
        if self.max_orbit_failures is not None and fb.orbit_failures >= self.max_orbit_failures:
            return 'orbit_failure_limit'
        if (self.max_consecutive_orbit_failures is not None
                and fb.consecutive_orbit_failures >= self.max_consecutive_orbit_failures):
            return 'consecutive_orbit_failure_limit'

    def _record_trial(self, trial, before):
        """Keep the detailed global and orbit reports separate from inspection."""
        if self.report is None:
            return
        row = trial.copy()
        self._format_trial(row)
        row.update(iteration=self.iterations_attempted, objective_before=before)
        if row['error'] is None:
            del row['error']
        self.report['trials'].append(row)
        logger.debug('%s iteration %d, gain %g: %s',
                     type(self.measurement).__name__, row['iteration'], row['gain'], row)

    def _format_trial(self, row):
        metrics = row.pop('metrics')
        del row['objective']
        if metrics is not None:
            row['after'] = metrics

    def _metrics(self, measured):
        metrics = self.optimizer.compute_metrics(measured, **self._fit_options(measured))
        return {key: np.asarray(value).tolist() for key, value in metrics.items()}

    def _validate(self, measured, metrics):
        if not np.isfinite(metrics['objective']):
            raise ValueError('Non-finite correction objective')
        feedback = self.orbit_tune_feedback
        if (feedback is not None and feedback.orbit_correction is not None
                and not feedback.orbit_ready(measured)):
            raise ValueError('Full-Twiss orbit is outside the BPM bounds')
        if self.validate_reading is not None:
            self.validate_reading(measured)


class MultiMomentumCorrection(Correction):
    """Acquire the full scan with feedback applied only on momentum."""

    default_gains = IP_GAINS
    knob_regularization_weight = IP_KNOB_REGULARIZATION_WEIGHT
    trial_errors = (ValueError, RuntimeError)
    retry_set_errors = False
    error_format = staticmethod(repr)

    def __init__(self, line, reference, feedback, settings, ip_settings, *, momentum_offsets,
                 stage, measurement, vary, nominal, initial_off=None):
        from ip_references import chromatic_response_spec

        self.line, self.reference, self.orbit_tune_feedback = line, reference, feedback
        self.settings, self.ip_settings = settings, ip_settings
        self.nominal = nominal
        self.vary = vary
        self.knobs = [v.name for v in vary]
        self.momentum_offsets = offsets = tuple(momentum_offsets)
        if initial_off is not None and tuple(initial_off) != offsets:
            raise ValueError('Incoming off-momentum offsets differ')

        # Read the incoming machine once. Its optics define the preservation targets.
        optics = IPOpticsMeasurement(line, reference.twiss,
                                     observation_names=reference.twiss.name[reference.bpm_indices])
        self.measurement = measurement(self, optics)
        acquisition = self.scan(feedback.base, off=initial_off, ideal=nominal)
        self.initial = self.measurement.read_optics(acquisition)

        # The ideal optics include the synchronous point and every fitted offset.
        if nominal:
            reference.off_momentum = {d: acquisition[d].twiss for d in offsets}
            self.reference_optics = self.initial
        else:
            if tuple(reference.off_momentum) != offsets:
                raise ValueError('Nominal off-momentum reference offsets differ')
            clean = MultiMomentumAcquisition({0.: reference.twiss, **reference.off_momentum}, ideal=True)
            self.reference_optics = optics.read(clean)

        # Only now are the target and constraint rows known.
        self.measurement.declare_fit(vary)
        self.retain_initial(self.measurement.project(self.initial))
        self.spec = chromatic_response_spec(self, stage)

    def correct(self, *, report=None):
        """Minimize with measured gain trials, keeping the initial trims as the reference."""
        self._reset_iterations()
        if self.refresh_at_start:
            self.retain(self.measure())
        return self._iterate(max_iterations=self.settings.max_iterations,
                             initial_objective=self.objective(self.measured), report=report)

    def correction_direction(self, measured, *, return_info=False):
        """Return a physical step or let the iteration record an unsuccessful solve."""
        step, info = self._propose(measured)
        if step is None and not return_info:
            raise RuntimeError(f'No feasible {self.optimizer.name} proposal')
        return (step, info) if return_info else step

    def _constrained_step(self, measured, bound):
        return self.optimizer.compute_constrained_lstsq_step(
            action_results=[measured], max_scaled_step=bound, return_info=True,
            **self._fit_options(measured))

    def _scan_options(self, dk, current_cost):
        return {} if current_cost is None else dict(current_cost=current_cost)

    def _goal(self, measured):
        # The chromatic fits check the physical limits only after minimization.
        return False

    def check_spec(self, spec):
        if spec != self.spec:
            keys = sorted(k for k in set(spec) | set(self.spec) if spec.get(k) != self.spec.get(k))
            raise ValueError(f'Chromatic response mismatch: {keys}')

    def build_optimizer(self, response, spec, *, name, reference_twiss):
        """Bind the declared rows and nominal response to the retained reading."""
        self.check_spec(spec)
        measurement = self.measurement
        if response['matrix'].shape != (len(measurement.readings), len(measurement.vary)):
            raise ValueError(f'Incompatible {name} response shape')
        optimizer = CorrectionOptimizer(
            line=self.line, name=name, reference_twiss=reference_twiss, settings=self.settings,
            vary=measurement.vary, targets=measurement.objectives, constraints=measurement.constraints,
            action_results={measurement: self.measured},
            goal=lambda opt, measured: not opt.correction.check_goals(measured),
            compute_metrics=lambda opt, measured: opt.correction.metrics(measured))
        optimizer.correction = self

        # Restore physical derivatives in optimizer order before Xdeps applies weights.
        order = [target.tar[1] for target in optimizer.targets]
        matrix = response['matrix'][order]
        matrix *= measurement.scales[order, None]
        matrix /= [v.weight for v in measurement.vary]
        optimizer.set_response(matrix)
        self.optimizer = optimizer
        return optimizer

    def measure_checkpoint(self, candidate):
        """Read the saved machine without feedback, noise or changes to the live fit."""
        from machine_preparation import load_correction_line

        ref = self.reference
        line = load_correction_line(candidate, ref.reference_dir, start=ref.twiss.name[0])
        acquisition = self.scan(ip_twiss(line, ref), line=line, ideal=True)
        return self.measurement.read(acquisition)

    def evaluate(self, *, ideal=False):
        """Return normalized rows for a finite-difference response probe."""
        self.retain(self.measure(ideal=ideal))
        return self.measured.value / self.measurement.scales

    def metrics(self, measured=None):
        """Share diagnostics across guards and reports for this stage's reading."""
        measured = self.measured if measured is None else measured
        if measured.metrics is None:
            measured.metrics = self._compute_metrics(measured)
        return measured.metrics

    def off(self, sync, *, offsets=None, line=None):
        line = self.line if line is None else line
        offsets = self.momentum_offsets if offsets is None else offsets
        kw = self.reference.twiss_kwargs
        return {d: line.twiss(method='5d', delta0=kw['delta0'] + d,
                    co_guess=sync.particle_on_co, radiation_method=kw['radiation_method'],
                    chrom=False, coupling_edw_teng=True, steps_R_matrix=kw['steps_R_matrix'])
                for d in offsets}

    def scan(self, sync, *, off=None, iterations=(), ideal=False, line=None):
        line = self.line if line is None else line
        if off is None:
            off = self.off(sync, line=line)
        acquisition = MultiMomentumAcquisition({0.: sync, **off}, ideal=ideal, line=line)
        return self.capture_settings(acquisition, iterations=iterations, line=line)

    def measure(self, *, ideal=False):
        return self.measurement.read(self.acquire(ideal=ideal))

    def acquire(self, *, ideal=False):
        sync, iterations = self.feedback.correct()
        return self.scan(sync, iterations=iterations, ideal=ideal)

    def set(self, values):
        self.feedback.reset()
        self.line.set(self.knobs, values)

    @property
    def last_off(self):
        return {d: self.measured.acquisition[d].twiss for d in self.momentum_offsets}

    @property
    def last_feedback(self):
        return self.measured.feedback
