"""Iteration and gain selection for corrections with a retained measurement."""

import numpy as np


class Correction:
    """Propose from a saved reading and judge each gain on the machine.

    The stage owns measurement (including feedback), acceptance and the
    settings needed to restore the retained machine. Only an accepted trial
    advances the starting point for the next direction.
    """

    trial_errors = (ValueError, RuntimeError)
    retry_set_errors = False
    error_format = staticmethod(repr)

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
                self.retain(measured)
        return False, trials

    def _start_trial(self, gain):
        return dict(gain=gain)

    def _finish_trial(self, row, accepted):
        """Return True if a trial failure budget has been exhausted."""
        return False
