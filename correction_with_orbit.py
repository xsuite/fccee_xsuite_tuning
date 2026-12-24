"""Correction trials with optional orbit/tune correction and joint rollback."""

import logging
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from orbit_cleanup import OrbitState


logger = logging.getLogger(__name__)


class CorrectionWithOrbit:
    """Share trial mechanics while subclasses supply measurements and physics rules.

    Construction reuses prepared optimizers without measuring or changing the
    machine. Each correct() call resets its history. Retained measurements are
    reused on rejection; measurement RNGs are never rewound.
    """

    def __init__(self, line, *, optimizer, orbit_correction=None, tune_correction=None):
        self.line = line
        self.optimizer = optimizer
        self.measurement = optimizer.measurement
        self.orbit_correction = orbit_correction
        self.tune_correction = tune_correction
        self.correction_knobs = [vary.name for vary in optimizer.vary]
        orbit_knobs = orbit_correction.knob_names if orbit_correction is not None else []
        tune_knobs = tune_correction.knob_names if tune_correction is not None else []
        self.knob_names = list(dict.fromkeys(self.correction_knobs + orbit_knobs + tune_knobs))
        self.measured = self.accepted_knob_values = None
        self.direction = self.last_trial = self.report = None

    @property
    def twiss(self):
        return self._twiss(self.measured)

    def correct(self, *, measured, max_iterations, gains, alternate_orbit=False,
                orbit_corrector_strength_weight=None, orbit_only_if_needed=False, alternate_tunes=False,
                tune_gains=None, min_iterations=0, max_orbit_failures=None,
                max_consecutive_orbit_failures=None):
        """Backtrack fixed directions, accepting all trial changes together.

        With orbit alternation, clean the baseline and every trial at the supplied
        weight. With orbit_only_if_needed, retain the existing measurement and
        trims when the preferred orbit RMS target and peak bound already pass.
        Optionally adjust tunes after each trial's orbit cleanup, then
        judge the complete change. On failure or interruption retain the accepted
        endpoint; unexpected errors propagate after restoring it. Subclasses may require an initial
        attempt before testing their goal through min_iterations.
        Optional orbit-failure limits apply only to this call. Consecutive
        failures stop a direction; total failures stop the call as failed.
        The result reports the count and stopping reason; no counters are shared.
        """
        if alternate_orbit and (self.orbit_correction is None or orbit_corrector_strength_weight is None):
            raise ValueError('Orbit alternation requires an orbit correction and a fixed weight')
        if alternate_tunes and self.tune_correction is None:
            raise ValueError('Tune alternation requires a tune correction')
        self.alternate_orbit = alternate_orbit
        self.orbit_only_if_needed = orbit_only_if_needed
        self.orbit_corrector_strength_weight = orbit_corrector_strength_weight
        self.tune_gains = gains if tune_gains is None else tune_gains
        self.measured = initial_measurement = measured
        self.accepted_knob_values = np.array(self.line.get(self.knob_names))
        self.direction = self.last_trial = None
        orbit_failures = 0
        self.report = report = dict(status='iteration_limit', stop_reason=None, ready=False, iterations_attempted=0,
            alternate_orbit=alternate_orbit,
            orbit_only_if_needed=orbit_only_if_needed,
            alternate_tunes=alternate_tunes,
            orbit_corrector_strength_weight=float(orbit_corrector_strength_weight) if alternate_orbit else None,
            before=self._metrics(measured), trials=[])
        # Keep metrics with the retained reading. Validation and reporting use
        # the same objective as acceptance, even after a rejected trial.
        retained_metrics = report['before']
        try:
            self._validate_input(measured, retained_metrics)
            if alternate_orbit and (min_iterations or not self._goal(measured) or not self._orbit_ready(measured)):
                try:
                    measured, orbit_report = self._clean_orbit(measured)
                except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError):
                    orbit_failures += 1
                    raise
                baseline = self._metrics(measured)
                self._validate(measured, baseline)
                self.measured = measured
                retained_metrics = baseline
                self.accepted_knob_values = np.array(self.line.get(self.knob_names))
                report.update(baseline=baseline, baseline_orbit=orbit_report)
            else:
                self._validate(measured, retained_metrics)
            report['ready'] = True

            for iteration in range(1, max_iterations + 1):
                if iteration > min_iterations and self._goal(self.measured):
                    break
                report['iterations_attempted'] += 1
                consecutive_orbit_failures = 0
                self.direction = self._direction(self.measured)
                if not np.all(np.isfinite(self.direction)):
                    raise ValueError('Non-finite correction direction')
                accepted = False
                for gain in gains:
                    self.last_trial = trial = dict(iteration=iteration, gain=float(gain),
                        objective_before=retained_metrics['objective'], accepted=False)
                    try:
                        self.line.set(self.correction_knobs,
                            self.accepted_knob_values[:len(self.correction_knobs)] + gain * self.direction)
                        candidate_measurement = self._measure(co_guess=self.twiss.particle_on_co)
                        if alternate_orbit:
                            try:
                                candidate_measurement, trial['orbit'] = self._clean_orbit(candidate_measurement)
                            except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError):
                                orbit_failures += 1
                                consecutive_orbit_failures += 1
                                raise
                            consecutive_orbit_failures = 0
                        if alternate_tunes:
                            candidate_measurement, trial['tunes'] = self._correct_tunes(candidate_measurement)
                        after = self._metrics(candidate_measurement)
                        trial.update(after=after, **self._accept(retained_metrics, after))
                        self._validate(candidate_measurement, after)
                        accepted = trial['accepted']
                        if accepted:
                            self.accepted_knob_values = np.array(self.line.get(self.knob_names))
                            self.measured = candidate_measurement
                            retained_metrics = after
                    except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
                        trial.update(accepted=False, error=str(error))
                        accepted = False
                    finally:
                        self.line.set(self.knob_names, self.accepted_knob_values)
                    report['trials'].append(trial)
                    logger.debug('%s iteration %d, gain %g: %s; %s',
                        type(self).__name__, iteration, gain, 'accepted' if accepted else 'rejected',
                        trial.get('after', trial.get('error')))
                    if accepted:
                        break
                    if max_orbit_failures is not None and orbit_failures >= max_orbit_failures:
                        report.update(status='failed', stop_reason='orbit_failure_limit')
                        break
                    if (max_consecutive_orbit_failures is not None
                            and consecutive_orbit_failures >= max_consecutive_orbit_failures):
                        report['stop_reason'] = 'consecutive_orbit_failure_limit'
                        break
                if report['status'] == 'failed':
                    break
                if iteration >= min_iterations and self._goal(self.measured):
                    break
                if not accepted:
                    report['status'] = 'stalled'
                    break
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
            report.update(status='failed', error=str(error))
        except KeyboardInterrupt:
            report['status'] = 'interrupted'
        finally:
            self.line.set(self.knob_names, self.accepted_knob_values)

        report['orbit_failures'] = orbit_failures
        report['after'] = retained_metrics
        report['orbit_ready'] = self._orbit_ready(self.measured) if alternate_orbit else None
        report['target_met'] = self._goal(self.measured)
        if (report['target_met'] and report['iterations_attempted'] >= min_iterations
                and report['status'] not in ('failed', 'interrupted')):
            report['status'] = 'converged'
        logger.debug('%s %s: %s', type(self).__name__, report['status'], report['after'])
        return SimpleNamespace(initial_measurement=initial_measurement,
            measurement=self.measured, twiss=self.twiss, report=report)

    def _twiss(self, measured):
        return measured.twiss

    def _measure(self, *, co_guess):
        return self.measurement.run(co_guess=co_guess)

    def _metrics(self, measured):
        return {key: np.asarray(value).tolist()
                for key, value in self.optimizer.compute_metrics(measured).items()}

    def _direction(self, measured):
        return self.optimizer.correction_direction(measured)

    def _goal(self, measured):
        return self.optimizer.goal(measured)

    def _accept(self, before, after):
        return dict(accepted=bool(after['objective'] < before['objective']))

    def _validate_input(self, measured, metrics):
        pass

    def _validate(self, measured, metrics):
        if not np.isfinite(metrics['objective']):
            raise ValueError('Non-finite correction objective')
        if self.alternate_orbit and not self._orbit_ready(measured):
            raise ValueError('Full-Twiss orbit is outside the BPM bounds')

    def _clean_orbit(self, measured):
        cleanup = self.orbit_correction
        orbit = measured.acquisition.get(cleanup.measurement)
        if self.orbit_only_if_needed:
            state = OrbitState(orbit=orbit, optimizers=cleanup.optimizers,
                               settings=cleanup.settings, source={})
            if state.target_met:
                return measured, dict(ready=True, endpoint_target_met=True,
                    iterations_attempted=0, stop_reason='already_at_orbit_target',
                    metrics=state.metrics, trials=[])
        result = cleanup.correct_orbit_at_fixed_weight(
            orbit=orbit,
            corrector_strength_weight=self.orbit_corrector_strength_weight, require_ready=True)
        measured = self._measure(co_guess=result.orbit.particle_on_co)
        return measured, result.report

    def _correct_tunes(self, measured):
        """One tune direction; the parent owns final acceptance and joint rollback."""
        twiss = self._twiss(measured)
        tune_readings = measured.acquisition.get(self.tune_correction.measurement)
        result = self.tune_correction.correct(measured=tune_readings, max_iterations=1,
            gains=self.tune_gains, alternate_orbit=False)
        if result.report['status'] == 'interrupted':
            raise KeyboardInterrupt
        if result.report['status'] == 'failed':
            raise ValueError(result.report['error'])
        if result.twiss is not twiss:
            measured = result.measurement.acquisition.get(self.measurement)
        return measured, result.report

    def _orbit_ready(self, measured):
        cleanup = self.orbit_correction
        orbit = measured.acquisition.get(cleanup.measurement)
        readings = np.array([orbit.bx, orbit.by])
        return bool(np.all(np.isfinite(readings))
            and np.all(np.sqrt(np.mean(readings**2, axis=1)) <= cleanup.settings.max_bpm_rms)
            and np.max(np.abs(readings)) <= cleanup.settings.max_bpm_abs)
