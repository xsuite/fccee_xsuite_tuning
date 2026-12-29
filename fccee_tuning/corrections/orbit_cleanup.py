"""Search for the orbit strength penalty using one prepared two-plane correction."""

import logging
from time import perf_counter
from types import SimpleNamespace

import numpy as np

logger = logging.getLogger(__name__)


class OrbitCleanup:
    """Choose the strength penalty and retain the best usable orbit after threading.

    Each weight starts from the best state seen so far. The fixed-weight
    endpoint determines the next weight, while every accepted intermediate
    point can become the best state. On exit or interruption, install the
    best state's trims. The two response SVDs are shared across weights.
    """

    def __init__(self, correction):
        self.correction = correction
        self.initial_state = self.best_state = None

    @property
    def current_state(self):
        return self.correction.retained_reading

    def _consider(self, state, iteration, accepted):
        if accepted and state.better_than(self.best_state):
            self.best_state = state
        logger.info('Orbit cleanup iteration %d, weight %g: BPM RMS x/y = %.3f/%.3f um.',
            iteration, self.correction.corrector_strength_weight,
            state.metrics['x']['bpm_rms'] * 1e6, state.metrics['y']['bpm_rms'] * 1e6,
            extra={'event': 'orbit_progress', 'progress': {'orbit': state.metrics}})

    def run(self, *, orbit_reading=None, co_guess=None, require_ready=False):
        """Raise the weight by decades, then bisect the successful/failed bracket in log space.

        Supply a retained ``orbit_reading`` or acquire one using ``co_guess``. Each call
        starts a new weight search from that measurement.
        With ``require_ready=True``, raise ValueError if the selected state
        is outside the BPM bounds. The preferred RMS target need not be met.

        Returns
        -------
        result : types.SimpleNamespace
            Initial/selected orbits, readiness, selected corrector strength weight
            and the search report. The optimizers and SVDs stay on the correction.
        """
        started = perf_counter()
        logger.info('Cleaning the initial orbit and selecting its weight.')
        correction = self.correction
        settings = correction.settings
        if orbit_reading is None:
            orbit_reading = correction.measurement.run(co_guess=co_guess)
        self.initial_state = correction.state_from_orbit(orbit_reading,
            dict(stage='input', corrector_strength_weight=None, iteration=None))
        self.best_state = self.initial_state
        logger.info('Initial orbit readings.', extra={'event': 'orbit_progress',
                    'progress': {'orbit': self.initial_state.metrics}})
        history = []
        iterations_attempted = 0
        corrector_strength_weight = settings.corrector_strength_weight_min
        lower_weight = upper_weight = None
        stop_reason = 'weight_budget'
        try:
            for stage_index in range(settings.max_weight_trials):
                remaining = settings.max_total_iterations - iterations_attempted
                result = correction.correct(
                    orbit_reading=self.best_state.orbit_reading,
                    corrector_strength_weight=corrector_strength_weight,
                    stage_index=stage_index, on_iteration=self._consider,
                    max_iterations=min(settings.max_iterations, remaining))
                report = result.report
                history.append(report)
                iterations_attempted += report['iterations_attempted']
                if iterations_attempted >= settings.max_total_iterations:
                    stop_reason = 'iteration_budget'
                    break

                # Did correction at this weight finish within the RMS target?
                # Use its last accepted state to choose the next weight.
                if self.current_state.target_met:
                    lower_weight = corrector_strength_weight
                    if corrector_strength_weight == settings.corrector_strength_weight_max:
                        stop_reason = 'upper_weight_bound'
                        break
                else:
                    upper_weight = corrector_strength_weight
                    if lower_weight is None:
                        stop_reason = 'lower_weight_target_unmet'
                        break

                if upper_weight is None:
                    corrector_strength_weight = min(
                        10 * corrector_strength_weight, settings.corrector_strength_weight_max)
                    continue
                if np.log10(upper_weight / lower_weight) <= settings.weight_log_tolerance:
                    stop_reason = 'weight_bracket_converged'
                    break
                corrector_strength_weight = float(np.sqrt(lower_weight * upper_weight))
        finally:
            correction.line.set(correction.knobs, self.best_state.strengths)

        best = self.best_state
        report = dict(
            status='ready' if best.ready else 'not_ready', ready_for_optics=best.ready,
            target_met=best.target_met, stop_reason=stop_reason, selected_state=best.source,
            before=self.initial_state.metrics, after=best.metrics,
            total_trim_squared=best.total_trim_squared, iterations_attempted=iterations_attempted,
            orbit_trials=sum(len(report['trials']) for report in history),
            settings=vars(settings), history=history, seconds=perf_counter()-started)
        logger.info(f'Orbit cleanup: {report["status"]}; preferred target: {best.target_met}; '
                 f'stop: {stop_reason}; selected: {best.source}; {report["seconds"]:.1f} s',
                 extra={'event': 'orbit_progress', 'progress': {'orbit': best.metrics}})
        if require_ready and not best.ready:
            raise ValueError('Orbit cleanup did not reach the BPM bounds')
        return SimpleNamespace(initial_orbit_reading=self.initial_state.orbit_reading,
                               orbit_reading=best.orbit_reading, ready=best.ready,
                               corrector_strength_weight=best.source['corrector_strength_weight'],
                               report=report)
