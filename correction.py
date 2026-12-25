"""Iteration and gain selection for corrections with a retained measurement."""

import numpy as np


class Correction:
    """Propose from a saved reading and judge each gain on the machine.

    The stage owns measurement (including feedback), acceptance and the
    settings needed to restore the retained machine. Only an accepted trial
    advances the starting point for the next direction.
    """

    measured = retained_metrics = accepted_knob_values = None
    orbit_tune_feedback = _feedback_state = None
    knob_regularization_weight = 0.
    knob_regularization_target = None
    trial_errors = (ValueError, RuntimeError)
    retry_set_errors = False
    error_format = staticmethod(repr)

    # Keep the inner result with the outer reading, without retaining the response matrices.
    _snapshot_fields = ('measured', 'retained_metrics', 'accepted_knob_values', 'report',
                        'direction', 'iterations_attempted', 'accepted_steps')

    def snapshot(self):
        return {name: getattr(self, name) for name in self._snapshot_fields}

    def restore_snapshot(self, state):
        """Restore the inner result. The outer correction installs the trims."""
        for name, value in state.items():
            setattr(self, name, value)

    def _capture_settings(self, acquisition, *, knob_values=None):
        """One Twiss can supply several corrections, each with its own trims."""
        if not hasattr(acquisition, '_correction_settings'):
            acquisition._correction_settings = {}
        snapshots = acquisition._correction_settings
        names = tuple(self.knob_names)
        if names not in snapshots:
            if knob_values is None:
                knob_values = self.line.get(self.knob_names)
            values = np.array(knob_values, dtype=float)
            feedback = self.orbit_tune_feedback
            snapshots[names] = values, feedback.snapshot() if feedback is not None else None
        return snapshots[names]

    def retain(self, measured):
        """Select a reading without installing it on the machine."""
        self.accepted_knob_values, self._feedback_state = self._capture_settings(measured.acquisition)
        if measured is not self.measured:
            self.retained_metrics = None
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
        return self.optimizer.correction_direction(measured, **self._fit_options(measured))

    def _constrained_step(self, measured, *, max_scaled_step, return_info):
        return self.optimizer.compute_constrained_lstsq_step(
            action_results={self.optimizer.measurement: measured},
            max_scaled_step=max_scaled_step, return_info=return_info,
            **self._fit_options(measured))

    def correct(self, *, max_iterations, min_iterations=0, gains=None,
                on_step=None, prepare_scan=None, **scan_options):
        """Run one response's iteration budget, starting at self.measured.

        prepare_scan(dk) supplies per-direction options for scan_gains.
        on_step(index, accepted, trials, solver) records the outcome and may
        return a stopping reason. A constrained solver can decline a step by
        returning None for dk. The loop then reports an empty list of trials.
        """
        self.iterations_attempted = self.accepted_steps = 0
        self.direction = None
        if min_iterations == 0 and self._goal(self.measured):
            return 'targets_met'
        for index in range(max_iterations):
            self.iterations_attempted += 1
            self.direction, solver = self.correction_direction(self.measured, return_info=True)
            if self.direction is None:
                accepted, trials = False, []
            else:
                options = prepare_scan(self.direction) if prepare_scan else {}
                accepted, trials = self.scan_gains(self.direction, gains=gains, **options, **scan_options)
            if accepted:
                self.accepted_steps += 1
            if on_step is not None:
                reason = on_step(index, accepted, trials, solver)
                if reason:
                    return reason
            if self.iterations_attempted >= min_iterations and self._goal(self.measured):
                return 'targets_met'
            if not accepted:
                return 'stalled'
        return 'iteration_limit'

    def _goal(self, measured):
        # Some fits minimize to a stall and only check physical limits at exit.
        return False

    def scan_gains(self, dk, *, gains=None, diagnostics=None, error_format=None,
                   **acceptance_options):
        """Try physical increments from the retained knobs. Return (accepted, trials).

        Diagnostics receive the trial row, physical settings and candidate
        reading (None on error). Restore the previous endpoint on interruption.
        """
        gains = self.default_gains if gains is None else gains
        error_format = error_format or self.error_format
        measured = self.measured
        knobs = self.retained_knobs
        dk = np.asarray(dk, dtype=float)
        if dk.shape != knobs.shape or not np.all(np.isfinite(dk)):
            raise ValueError('Expected one finite physical increment per knob')
        trials = []
        retained = False
        try:
            for gain in gains:
                trial = knobs + gain * dk
                row = self._start_trial(gain)
                installed = False
                try:
                    self.set(trial)
                    installed = True
                    candidate = self.measure()
                    keep, info = self.is_accepted(
                        candidate, measured, return_info=True, **acceptance_options)
                except self.trial_errors as error:
                    if not installed and not self.retry_set_errors:
                        raise
                    candidate, keep = None, False
                    row['error'] = error_format(error)
                else:
                    row.update(info)
                if diagnostics is not None:
                    diagnostics(row, trial, candidate)
                trials.append(row)
                if keep:
                    self.retain(candidate)
                    retained = True
                stop = self._finish_trial(row, keep)
                if keep:
                    return True, trials
                if stop:
                    break
        finally:
            if not retained:
                self.restore()
        return False, trials

    def _start_trial(self, gain):
        return dict(gain=gain)

    def _finish_trial(self, row, accepted):
        """Return True if a trial failure budget has been exhausted."""
        return False
