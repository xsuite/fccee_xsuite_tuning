"""Orbit/tune feedback inside a correction trial."""

from dataclasses import dataclass

import numpy as np
import xtrack as xt

from fccee_tuning.corrections.correction import Correction
from fccee_tuning.corrections.measurement import Acquisition
from fccee_tuning.corrections.corr_orbit import (
    OrbitCorrection, OrbitMeasurement, OrbitState, build_orbit_corr_optimizer, full_orbit_ready,
    rms)
from fccee_tuning.machine.optics import ip_twiss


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

    def __post_init__(self):
        if not isinstance(self.max_tune_steps, int) or self.max_tune_steps < 1:
            raise ValueError('Expected at least one feedback pass')
        for value in (self.tune_tolerance, self.orbit_tolerance_m):
            if value is not None and not (0 < value < np.inf):
                raise ValueError('Expected a positive finite feedback tolerance')
        if self.joint and self.tune_tolerance is None:
            raise ValueError('A feedback check requires a tune tolerance')

    @property
    def joint(self):
        return self.orbit_tolerance_m is not None


class OrbitTuneFeedback:
    """Alternate orbit and tune steps on the current line. The caller owns rollback.

    Global feedback returns an instrument reading. IP feedback returns the
    synchronous Twiss table used to start the next scan. Either can be absent
    before an orbit solve. Joint checks use the data just after a tune step.
    """

    def __init__(self, settings):
        self.settings = settings
        self.history = []

    @property
    def knob_names(self):
        """Return the trims the outer correction must retain and restore."""
        knobs = []
        if self.orbit_correction is not None:
            knobs.extend(self.orbit_correction.knob_names)
        if self.tune_correction is not None:
            knobs.extend(self.tune_correction.knobs)
        return knobs

    def snapshot(self):
        """Keep the inner endpoints belonging to one outer measurement."""
        return tuple(correction.snapshot() if correction is not None else None
                     for correction in (self.orbit_correction, self.tune_correction))

    def restore(self, state):
        """Restore inner endpoints only. The parent installs all trims together."""
        if state is None:  # A standalone tune scan has no inner corrections.
            return
        for correction, snapshot in zip((self.orbit_correction, self.tune_correction), state):
            if correction is not None:
                correction.restore_snapshot(snapshot)

    def correct(self, *, co_guess=None):
        self.history = []
        reading_or_twiss = self._run(self.initial_reading(co_guess))
        return reading_or_twiss, self.history

    def _run(self, reading_or_twiss):
        settings = self.settings
        passes = settings.max_tune_steps
        if settings.tune_tolerance is not None:
            passes += 1  # Include the readback after the last allowed tune change.
        for step in range(passes):
            row = {}
            self.history.append(row)
            reading_or_twiss, orbit_report = self._orbit_step(reading_or_twiss, after_tune=step > 0)
            if orbit_report is not None:
                row['orbit'] = orbit_report
            if settings.tune_tolerance is not None:
                residual = self.tune_error(reading_or_twiss)
                row['tune_error'] = residual.tolist()
                final = step == settings.max_tune_steps
                if self._converged(reading_or_twiss, orbit_report, residual, final=final) or final:
                    break

            reading_or_twiss, tune_report = self.correct_tunes(reading_or_twiss)
            if tune_report is not None:
                row['tunes'] = tune_report
        return reading_or_twiss

    def _orbit_step(self, reading_or_twiss, *, after_tune):
        limit = self.settings.orbit_tolerance_m
        if after_tune and limit is not None:
            errors = self.errors(reading_or_twiss)
            if not np.isfinite([*errors.values(), *self.tune_error(reading_or_twiss)]).all():
                raise ValueError('Nonfinite orbit or tune residual')
            if max(errors.values()) <= limit:
                orbit_report = dict(before=errors, iterations=0, skipped=True,
                                    threshold={p: limit for p in errors})
                return reading_or_twiss, orbit_report
        return self.clean_orbit(reading_or_twiss)

    def _converged(self, reading_or_twiss, orbit_report, residual, *, final):
        if not np.isfinite(residual).all():
            raise ValueError('Nonfinite tune residual')
        tune_error = max(abs(residual))
        if not self.settings.joint:
            return tune_error < self.settings.tune_tolerance
        orbit_report['after'] = self.errors(reading_or_twiss)
        if not np.isfinite(list(orbit_report['after'].values())).all():
            raise ValueError('Nonfinite orbit or tune residual')
        orbit_error = max(orbit_report['after'].values())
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
        super().__init__(settings=settings)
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

    def initial_reading(self, co_guess):
        return self.measurement.run(co_guess=co_guess)

    def tune_error(self, reading):
        tune_reading = self.tune_correction.measurement.read(acquisition=reading.acquisition)
        return self.tune_correction.optimizer.compute_metrics(tune_reading)['tune_error']

    def errors(self, reading):
        orbit_reading = self.orbit_correction.measurement.read(acquisition=reading.acquisition)
        return {p: rms(values) for p, values in zip('xy', (orbit_reading.bx, orbit_reading.by))}

    def clean_orbit(self, reading):
        """Also used for the baseline, before the first gain scan."""
        if self.orbit_correction is None:
            return reading, None
        try:
            result = self._clean_orbit(reading)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError):
            self.orbit_failures += 1
            self.consecutive_orbit_failures += 1
            raise
        self.consecutive_orbit_failures = 0
        return result

    def _clean_orbit(self, reading):
        correction = self.orbit_correction
        orbit_reading = correction.measurement.read(acquisition=reading.acquisition)
        if self.orbit_only_if_needed:
            state = OrbitState(orbit_reading=orbit_reading, optimizers=correction.optimizers,
                               settings=correction.settings, source={})
            limit = self.settings.orbit_tolerance_m
            if state.target_met and (limit is None or max(self.errors(reading).values()) <= limit):
                return reading, dict(ready=True, endpoint_target_met=True,
                    iterations_attempted=0, stop_reason='already_at_orbit_target',
                    metrics=state.metrics, trials=[])
        result = correction.correct(
            orbit_reading=orbit_reading,
            corrector_strength_weight=self.orbit_corrector_strength_weight, require_ready=True)
        reading = self.measurement.run(co_guess=result.orbit_reading.particle_on_co)
        return reading, result.report

    def correct_tunes(self, reading):
        """One tune direction; the parent owns final acceptance and joint rollback."""
        if self.tune_correction is None:
            return reading, None
        twiss = reading.twiss
        tune_reading = self.tune_correction.measurement.read(acquisition=reading.acquisition)
        # A configured feedback tolerance may be tighter than the standalone
        # tune goal. The loop has already decided a step is needed in that case.
        result = self.tune_correction.correct(reading=tune_reading, max_iterations=1,
            min_iterations=1 if self.settings.tune_tolerance is not None else 0,
            gains=self._tune_gains)
        if result.report['status'] == 'interrupted':
            raise KeyboardInterrupt
        if result.report['status'] == 'failed':
            raise ValueError(result.report['error'])
        if result.twiss is not twiss:
            reading = self.measurement.read(acquisition=result.retained_reading.acquisition)
        return reading, result.report

    def orbit_ready(self, reading):
        correction = self.orbit_correction
        orbit_reading = correction.measurement.read(acquisition=reading.acquisition)
        return full_orbit_ready(orbit_reading, correction.settings)


@dataclass(frozen=True)
class IPFeedbackSettings(FeedbackSettings):
    """Defaults for the waist and all nominal response probes."""

    max_tune_steps: int = 5
    tune_tolerance: float = 2e-9
    max_orbit_steps: int = 10
    orbit_floor_m: float = 2e-11
    orbit_reduction: float = 1e-3
    orbit_rcond: float = 1e-8

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.max_orbit_steps, int) or self.max_orbit_steps < 1 or self.tune_tolerance is None:
            raise ValueError('IP feedback requires an orbit solve and a tune tolerance')
        if not (0 <= self.orbit_floor_m < np.inf and 0 <= self.orbit_reduction <= 1
                and 0 <= self.orbit_rcond < 1):
            raise ValueError('Invalid IP feedback settings')


CHROMATIC_FEEDBACK = IPFeedbackSettings(tune_tolerance=1e-6, orbit_tolerance_m=1e-9)


def check_inner_feedback(iterations):
    """Check the tight orbit and tune tolerances used by waist and nominal skew probes."""
    final = iterations[-1]
    orbit_error = max(final['orbit']['after'].values())
    tune_error = max(abs(v) for v in final['tune_error'])
    if orbit_error > 1e-9 or tune_error > 1e-7:
        raise RuntimeError(f'Inner correction failed: orbit RMS={orbit_error:g}, tune error={tune_error:g}')
    return final


class IPOrbitTuneFeedback(OrbitTuneFeedback):
    """Restore the incoming lattice-frame orbit and tunes using the nominal responses."""

    def __init__(self, line, reference, incoming_twiss, responses, *, settings=IPFeedbackSettings()):
        from fccee_tuning.corrections.corr_tune import TuneMeasurement, build_tune_corr_optimizer
        super().__init__(settings=settings)
        self.line, self.reference, self.incoming_twiss = line, reference, incoming_twiss
        orbit_measurement = OrbitMeasurement(line=line, apply_alignment=False)
        incoming_orbit_reading = orbit_measurement.from_twiss(twiss=incoming_twiss, ideal=True)
        optimizers = []
        self.indices = {}
        for plane in 'xy':
            response = responses['orbit_' + plane]
            opt = build_orbit_corr_optimizer(
                line=self.line, reference_twiss=incoming_twiss, plane=plane, measurement=orbit_measurement,
                orbit_reading=incoming_orbit_reading, target_orbit_reading=incoming_orbit_reading,
                response=response, use_response_weights=True)
            opt.rcond = settings.orbit_rcond
            optimizers.append(opt)
            self.indices[plane] = incoming_twiss.rows.indices[opt.monitor_names]
        self.orbit_correction = OrbitCorrection(line=line, optimizers=optimizers, measurement=orbit_measurement)
        tune_measurement = TuneMeasurement(line=line, reference_twiss=incoming_twiss)
        tune_optimizer = build_tune_corr_optimizer(
            line=line, reference_twiss=incoming_twiss, measurement=tune_measurement,
            response=responses['tunes'], tunes_only=True)
        self.tune_correction = Correction(line=line, measurement=tune_measurement, optimizer=tune_optimizer)
        self.names = self.knob_names
        self.initial_knob_values = np.array(line.get(self.names), float)
        self._retain(incoming_orbit_reading.acquisition)
        self._initial_state = self.snapshot()

    def _retain(self, acquisition):
        """Keep both corrections at the same synchronous point, even after a skipped solve."""
        orbit_correction, tune_correction = self.orbit_correction, self.tune_correction
        orbit_reading = orbit_correction.measurement.read(acquisition=acquisition)
        orbit_correction.retain(orbit_correction.state_from_orbit(orbit_reading))
        tune_correction.retain(tune_correction.measurement.read(acquisition=acquisition))

    def correct(self, *, co_guess=None) -> tuple[xt.TwissTable, list]:
        twiss, history = super().correct(co_guess=co_guess)
        self._retain(Acquisition(twiss=twiss, ideal=True))
        return twiss, history

    def initial_reading(self, co_guess):
        # clean_orbit starts with an orbit-only Twiss at the current trims.
        return None

    def clean_orbit(self, twiss):
        report = self.orbit()
        return ip_twiss(line=self.line, reference=self.reference), report

    def tune_error(self, twiss):
        return np.array([twiss.qx - self.incoming_twiss.qx, twiss.qy - self.incoming_twiss.qy])

    def correct_tunes(self, twiss):
        tune_correction = self.tune_correction
        tune_correction.apply_step(tune_correction.measurement.from_twiss(twiss=twiss, ideal=True))
        # A strict pass starts with a fresh orbit-only solve instead.
        return (ip_twiss(line=self.line, reference=self.reference) if self.settings.joint else None), None

    def reset(self):
        self.line.set(self.names, self.initial_knob_values)
        self.restore(self._initial_state)

    def errors(self, reading_or_twiss):
        targets = self.orbit_correction.targets
        return {p: rms(reading_or_twiss[p][idx] - targets[p])
                for p, idx in self.indices.items()}

    def orbit(self):
        # Restore the existing BPM orbit, not a new zero-orbit target. BPM
        # offsets cancel. Use the saved nominal response/SVD and actual 5D CO.
        kw = dict(self.reference.twiss_kwargs, only_orbit=True)
        kw.pop('coupling_edw_teng')
        twiss = self.line.twiss(**kw)
        first = self.errors(twiss)
        threshold = {p: max(self.settings.orbit_floor_m, first[p] * self.settings.orbit_reduction)
                     for p in first}
        errors = first
        iteration = 0
        while True:
            if not np.isfinite(list(errors.values())).all():
                raise ValueError('Nonfinite orbit residual')
            if iteration == self.settings.max_orbit_steps or all(errors[p] <= threshold[p] for p in errors):
                break
            iteration += 1
            correction = self.orbit_correction
            orbit_reading = correction.measurement.from_twiss(twiss=twiss, ideal=True)
            correction.apply_step(correction.state_from_orbit(orbit_reading))
            twiss = self.line.twiss(co_guess=twiss.particle_on_co, **kw)
            errors = self.errors(twiss)
        return dict(iterations=iteration, before=first, after=errors, threshold=threshold)
