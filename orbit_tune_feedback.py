"""Orbit and tune feedback inside a correction trial."""

from dataclasses import dataclass

import numpy as np
import xtrack as xt

from orbit_cleanup import OrbitState


@dataclass(frozen=True)
class FeedbackSettings:
    """Without a tune tolerance, run a fixed number of orbit/tune passes.

    A tune tolerance adds a final readback. An orbit tolerance requests a
    simultaneous check on the post-tune reading, with no extra orbit solve
    when that reading is already inside the orbit bound.
    """

    max_tune_steps: int = 1
    tune_tolerance: float | None = None
    orbit_tolerance_m: float | None = None
    retry_above: float | None = None

    def __post_init__(self):
        if not isinstance(self.max_tune_steps, int) or self.max_tune_steps < 1:
            raise ValueError('Expected at least one feedback pass')
        for value in (self.tune_tolerance, self.orbit_tolerance_m, self.retry_above):
            if value is not None and not (0 < value < np.inf):
                raise ValueError('Expected a positive finite feedback tolerance')
        if self.joint and self.retry_above is not None:
            raise ValueError('Joint feedback cannot retry a failed tune check')
        if (self.joint or self.retry_above is not None) and self.tune_tolerance is None:
            raise ValueError('A feedback check requires a tune tolerance')

    @property
    def joint(self):
        return self.orbit_tolerance_m is not None


class OrbitTuneFeedback:
    """Alternate orbit and tune steps on the current line. The caller owns rollback.

    Each step returns a reading and an optional report. The reading may be
    absent before a fresh orbit solve. Joint checks always require a reading
    immediately after the tune step.
    """

    def __init__(self, settings):
        self.settings = settings
        self.history = []

    def correct(self, *, co_guess=None):
        self.history = []
        measured = self._run(self.initial_reading(co_guess))
        retry = self.settings.retry_above
        if retry is not None and max(map(abs, self.history[-1]['tune_error'])) > retry:
            # Continue once from the current trims, without resetting the machine.
            measured = self._run(measured)
        return measured, self.history

    def _run(self, measured):
        settings = self.settings
        passes = settings.max_tune_steps
        if settings.tune_tolerance is not None:
            passes += 1  # Include the readback after the last allowed tune change.
        for step in range(passes):
            row = {}
            self.history.append(row)
            measured, orbit = self._orbit_step(measured, after_tune=step > 0)
            if orbit is not None:
                row['orbit'] = orbit
            if settings.tune_tolerance is not None:
                residual = self.tune_error(measured)
                row['tune_error'] = residual.tolist()
                final = step == settings.max_tune_steps
                if self._converged(measured, orbit, residual, final=final) or final:
                    break

            measured, tunes = self.correct_tunes(measured)
            if tunes is not None:
                row['tunes'] = tunes
        return measured

    def _orbit_step(self, measured, *, after_tune):
        limit = self.settings.orbit_tolerance_m
        if after_tune and limit is not None:
            errors = self.errors(measured)
            if not np.isfinite([*errors.values(), *self.tune_error(measured)]).all():
                raise ValueError('Nonfinite orbit or tune residual')
            if max(errors.values()) <= limit:
                return measured, dict(before=errors, iterations=0, skipped=True,
                                      threshold={p: limit for p in errors})
        return self.clean_orbit(measured)

    def _converged(self, measured, orbit, residual, *, final):
        if not np.isfinite(residual).all():
            raise ValueError('Nonfinite tune residual')
        tune_error = max(abs(residual))
        if not self.settings.joint:
            return tune_error < self.settings.tune_tolerance
        orbit['after'] = self.errors(measured)
        if not np.isfinite(list(orbit['after'].values())).all():
            raise ValueError('Nonfinite orbit or tune residual')
        orbit_error = max(orbit['after'].values())
        if tune_error <= self.settings.tune_tolerance and orbit_error <= self.settings.orbit_tolerance_m:
            return True
        if final:
            raise RuntimeError(f'Inner correction failed: orbit RMS={orbit_error:g}, '
                               f'tune error={tune_error:g}')
        return False


class GlobalOrbitTuneFeedback(OrbitTuneFeedback):
    """Apply fixed-weight orbit cleanup and backtrack the optional tune direction.

    The counters belong to one outer correct() call. Only failures during
    orbit cleanup (including its readback) count against the orbit budget.
    """

    def __init__(self, measurement, *, orbit_correction=None, tune_correction=None,
                 orbit_corrector_strength_weight=None, orbit_only_if_needed=False,
                 tune_gains=None, settings=FeedbackSettings()):
        super().__init__(settings)
        if (orbit_correction is None) != (orbit_corrector_strength_weight is None):
            raise ValueError('Orbit feedback requires an orbit correction and a fixed weight')
        if orbit_only_if_needed and orbit_correction is None:
            raise ValueError('Conditional cleanup requires an orbit correction')
        if tune_gains is not None and tune_correction is None:
            raise ValueError('Tune gains require a tune correction')
        if settings.tune_tolerance is not None and tune_correction is None:
            raise ValueError('Tune checks require a tune correction')
        if settings.joint and orbit_correction is None:
            raise ValueError('Joint checks require an orbit correction')
        self.measurement = measurement
        self.orbit_correction = orbit_correction
        self.tune_correction = tune_correction
        self.orbit_corrector_strength_weight = orbit_corrector_strength_weight
        self.orbit_only_if_needed = orbit_only_if_needed
        self.tune_gains = tune_gains
        self._tune_gains = tune_gains
        self.orbit_failures = self.consecutive_orbit_failures = 0

    def begin_correction(self, correction, *, default_gains):
        """Check the wiring before touching the machine and start a fresh budget."""
        if self.measurement is not correction.measurement:
            raise ValueError('Feedback must use the correction measurement')
        if self.tune_correction is correction:
            raise ValueError('A tune correction cannot provide its own feedback')
        if self.tune_correction is not None and self.tune_correction.line is not correction.line:
            raise ValueError('Tune feedback belongs to a different line')
        if self.orbit_correction is not None and self.orbit_correction.measurement.line is not correction.line:
            raise ValueError('Orbit feedback belongs to a different line')
        self.history = []
        self.orbit_failures = self.consecutive_orbit_failures = 0
        self._tune_gains = default_gains if self.tune_gains is None else self.tune_gains

    @property
    def knob_names(self):
        """Return the trims the outer correction must retain and restore."""
        knobs = []
        if self.orbit_correction is not None:
            knobs.extend(self.orbit_correction.knob_names)
        if self.tune_correction is not None:
            knobs.extend(self.tune_correction.correction_knobs)
        return knobs

    def initial_reading(self, co_guess):
        return self.measurement.run(co_guess=co_guess)

    def tune_error(self, measured):
        tunes = measured.acquisition.get(self.tune_correction.measurement)
        return self.tune_correction.optimizer.compute_metrics(tunes)['tune_error']

    def errors(self, measured):
        orbit = measured.acquisition.get(self.orbit_correction.measurement)
        return {p: float(np.sqrt(np.mean(values**2))) for p, values in zip('xy', (orbit.bx, orbit.by))}

    def clean_orbit(self, measured):
        """Also used for the baseline, before the first gain scan."""
        if self.orbit_correction is None:
            return measured, None
        try:
            result = self._clean_orbit(measured)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError):
            self.orbit_failures += 1
            self.consecutive_orbit_failures += 1
            raise
        self.consecutive_orbit_failures = 0
        return result

    def _clean_orbit(self, measured):
        cleanup = self.orbit_correction
        orbit = measured.acquisition.get(cleanup.measurement)
        if self.orbit_only_if_needed:
            state = OrbitState(orbit=orbit, optimizers=cleanup.optimizers,
                               settings=cleanup.settings, source={})
            limit = self.settings.orbit_tolerance_m
            if state.target_met and (limit is None or max(self.errors(measured).values()) <= limit):
                return measured, dict(ready=True, endpoint_target_met=True,
                    iterations_attempted=0, stop_reason='already_at_orbit_target',
                    metrics=state.metrics, trials=[])
        result = cleanup.correct_orbit_at_fixed_weight(
            orbit=orbit,
            corrector_strength_weight=self.orbit_corrector_strength_weight, require_ready=True)
        measured = self.measurement.run(co_guess=result.orbit.particle_on_co)
        return measured, result.report

    def correct_tunes(self, measured):
        """One tune direction; the parent owns final acceptance and joint rollback."""
        if self.tune_correction is None:
            return measured, None
        twiss = measured.twiss
        tune_readings = measured.acquisition.get(self.tune_correction.measurement)
        # A configured feedback tolerance may be tighter than the standalone
        # tune goal. The loop has already decided a step is needed in that case.
        result = self.tune_correction.correct(measured=tune_readings, max_iterations=1,
            min_iterations=1 if self.settings.tune_tolerance is not None else 0,
            gains=self._tune_gains)
        if result.report['status'] == 'interrupted':
            raise KeyboardInterrupt
        if result.report['status'] == 'failed':
            raise ValueError(result.report['error'])
        if result.twiss is not twiss:
            measured = result.measurement.acquisition.get(self.measurement)
        return measured, result.report

    def orbit_ready(self, measured):
        cleanup = self.orbit_correction
        orbit = measured.acquisition.get(cleanup.measurement)
        readings = np.array([orbit.bx, orbit.by])
        return bool(np.all(np.isfinite(readings))
            and np.all(np.sqrt(np.mean(readings**2, axis=1)) <= cleanup.settings.max_bpm_rms)
            and np.max(np.abs(readings)) <= cleanup.settings.max_bpm_abs)
