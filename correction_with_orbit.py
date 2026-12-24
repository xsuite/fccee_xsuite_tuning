"""Correction trials with optional orbit/tune correction and joint rollback."""

import logging
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from correction import Correction
from orbit_tune_feedback import GlobalOrbitTuneFeedback


logger = logging.getLogger(__name__)


class CorrectionWithOrbit(Correction):
    """Share trial mechanics while subclasses supply measurements and physics rules.

    Construction reuses prepared optimizers without measuring or changing the
    machine. Each correct() call resets its history. Retained measurements are
    reused on rejection; measurement RNGs are never rewound.
    """

    trial_errors = (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError)
    retry_set_errors = True
    error_format = staticmethod(str)

    def __init__(self, line, *, optimizer):
        self.line = line
        self.optimizer = optimizer
        self.measurement = optimizer.measurement
        self.orbit_tune_feedback = None
        self.correction_knobs = [vary.name for vary in optimizer.vary]
        self.knob_names = self.correction_knobs
        self.measured = self.retained_metrics = self.accepted_knob_values = None
        self.direction = self.last_trial = self.report = None

    @property
    def twiss(self):
        return self.measured.twiss

    def correct(self, *, measured, max_iterations, gains, orbit_tune_feedback=None,
                min_iterations=0, max_orbit_failures=None, max_consecutive_orbit_failures=None):
        """Backtrack directions and retain all accepted trims together.

        Optional feedback cleans the baseline orbit and runs on each trial.
        Its measurement must be the stage's own readout. Each call starts
        with fresh failure counters. Consecutive orbit failures can stop a
        direction and total failures can stop the call.
        """
        if orbit_tune_feedback is None:
            orbit_tune_feedback = GlobalOrbitTuneFeedback(self.measurement)
        orbit_tune_feedback.begin_correction(self, default_gains=gains)
        self.orbit_tune_feedback = orbit_tune_feedback
        self.knob_names = list(dict.fromkeys(self.correction_knobs + orbit_tune_feedback.knob_names))
        alternate_orbit = orbit_tune_feedback.orbit_correction is not None
        self.default_gains = gains
        self.max_orbit_failures = max_orbit_failures
        self.max_consecutive_orbit_failures = max_consecutive_orbit_failures
        self.iterations_attempted = self.accepted_steps = 0
        initial_measurement = measured
        self.retain(measured)
        self.direction = self.last_trial = None
        self.report = report = dict(status='iteration_limit', stop_reason=None, ready=False, iterations_attempted=0,
            alternate_orbit=alternate_orbit,
            orbit_only_if_needed=orbit_tune_feedback.orbit_only_if_needed,
            alternate_tunes=orbit_tune_feedback.tune_correction is not None,
            orbit_corrector_strength_weight=(float(orbit_tune_feedback.orbit_corrector_strength_weight)
                                             if alternate_orbit else None),
            before=self._metrics(measured), trials=[])
        # Keep metrics with the retained reading. Validation and reporting use
        # the same objective as acceptance, even after a rejected trial.
        self.retained_metrics = report['before']
        try:
            self._validate_input(measured, self.retained_metrics)
            if alternate_orbit and (min_iterations or not self._goal(measured)
                                    or not orbit_tune_feedback.orbit_ready(measured)):
                measured, orbit_report = orbit_tune_feedback.clean_orbit(measured)
                baseline = self.retained_metrics if measured is self.measured else self._metrics(measured)
                self._validate(measured, baseline)
                self.retain(measured)
                self.retained_metrics = baseline
                report.update(baseline=baseline, baseline_orbit=orbit_report)
            else:
                self._validate(measured, self.retained_metrics)
            report['ready'] = True

            stop = super().correct(max_iterations=max_iterations, min_iterations=min_iterations)
            if stop == 'stalled' and report['status'] != 'failed':
                report['status'] = 'stalled'
        except self.trial_errors as error:
            report.update(status='failed', error=str(error))
        except KeyboardInterrupt:
            report['status'] = 'interrupted'
        finally:
            self.restore()

        report['orbit_failures'] = orbit_tune_feedback.orbit_failures
        report['iterations_attempted'] = self.iterations_attempted
        report['after'] = self.retained_metrics
        report['orbit_ready'] = orbit_tune_feedback.orbit_ready(self.measured) if alternate_orbit else None
        report['target_met'] = self._goal(self.measured)
        if (report['target_met'] and report['iterations_attempted'] >= min_iterations
                and report['status'] not in ('failed', 'interrupted')):
            report['status'] = 'converged'
        logger.debug('%s %s: %s', type(self).__name__, report['status'], report['after'])
        return SimpleNamespace(initial_measurement=initial_measurement,
            measurement=self.measured, twiss=self.twiss, report=report)

    @property
    def retained_knobs(self):
        return self.accepted_knob_values[:len(self.correction_knobs)]

    def set(self, values):
        # Each candidate starts from the accepted orbit and tune trims too.
        knobs = self.accepted_knob_values.copy()
        knobs[:len(self.correction_knobs)] = values
        self.line.set(self.knob_names, knobs)

    def measure(self):
        measured, _ = self.orbit_tune_feedback.correct(co_guess=self.twiss.particle_on_co)
        return measured

    def retain(self, measured):
        self.accepted_knob_values = np.array(self.line.get(self.knob_names))
        if measured is not self.measured:
            self.retained_metrics = None
        self.measured = measured

    def restore(self):
        self.line.set(self.knob_names, self.accepted_knob_values)

    def correction_direction(self, measured, *, return_info=False):
        dk = self._direction(measured)
        if not np.all(np.isfinite(dk)):
            raise ValueError('Non-finite correction direction')
        return (dk, None) if return_info else dk

    def is_accepted(self, candidate, measured, *, return_info=False):
        before = (self.retained_metrics if measured is self.measured and self.retained_metrics is not None
                  else self._metrics(measured))
        after = self._metrics(candidate)
        info = self._accept(before, after)
        accepted = info.pop('accepted')
        try:
            self._validate(candidate, after)
        except self.trial_errors as error:
            # Keep the measured metrics and noise margin even when a guard fails.
            accepted = False
            info['error'] = str(error)
        return (accepted, dict(after=after, **info)) if return_info else accepted

    def _start_trial(self, gain):
        self.orbit_tune_feedback.history = []
        self.last_trial = dict(iteration=self.iterations_attempted, gain=float(gain),
                               objective_before=self.retained_metrics['objective'], accepted=False)
        return self.last_trial

    def _finish_trial(self, row, accepted):
        history = self.orbit_tune_feedback.history
        if len(history) == 1:
            row.update(history[0])
        elif history:
            row['feedback'] = history
        row['accepted'] = accepted
        self.report['trials'].append(row)
        logger.debug('%s iteration %d, gain %g: %s, %s',
            type(self).__name__, row['iteration'], row['gain'], 'accepted' if accepted else 'rejected',
            row.get('after', row.get('error')))
        if accepted:
            self.retained_metrics = row['after']
            return False
        fb = self.orbit_tune_feedback
        if self.max_orbit_failures is not None and fb.orbit_failures >= self.max_orbit_failures:
            self.report.update(status='failed', stop_reason='orbit_failure_limit')
            return True
        if (self.max_consecutive_orbit_failures is not None
                and fb.consecutive_orbit_failures >= self.max_consecutive_orbit_failures):
            self.report['stop_reason'] = 'consecutive_orbit_failure_limit'
            return True
        return False

    def scan_gains(self, dk, **kwargs):
        if self.retained_metrics is None:
            self.retained_metrics = self._metrics(self.measured)
        self.orbit_tune_feedback.consecutive_orbit_failures = 0
        return super().scan_gains(dk, **kwargs)

    def _metrics(self, measured):
        return {key: np.asarray(value).tolist()
                for key, value in self.optimizer.compute_metrics(measured).items()}

    def _direction(self, measured):
        return self.optimizer.correction_direction(measured)

    def _goal(self, measured):
        metrics = self.retained_metrics if measured is self.measured else None
        return self.optimizer.goal(measured, metrics=metrics)

    def _accept(self, before, after):
        return dict(accepted=bool(after['objective'] < before['objective']))

    def _validate_input(self, measured, metrics):
        pass

    def _validate(self, measured, metrics):
        if not np.isfinite(metrics['objective']):
            raise ValueError('Non-finite correction objective')
        feedback = self.orbit_tune_feedback
        if feedback.orbit_correction is not None and not feedback.orbit_ready(measured):
            raise ValueError('Full-Twiss orbit is outside the BPM bounds')
