"""Initial orbit cleanup and fixed-penalty recovery using shared response SVDs."""

import logging
from time import perf_counter
from copy import copy
from types import SimpleNamespace

import numpy as np

from correction import Correction
from corr_orbit import (DEFAULT_ORBIT_CORR_SETTINGS, OrbitMeasurement,
                        build_orbit_corr_optimizer)


logger = logging.getLogger(__name__)


DEFAULT_ORBIT_CLEANUP_SETTINGS = SimpleNamespace(
    bpm_scale=50e-6, kick_scale=100e-6,
    target_bpm_rms=50e-6, max_bpm_rms=100e-6, max_bpm_abs=2e-3,
    corrector_strength_weight_min=1e-3, corrector_strength_weight_max=100.,
    weight_log_tolerance=.1,
    max_weight_trials=12, max_total_iterations=90, max_iterations=15,
    max_backtracks=7, relative_tolerance=1e-6,
)


class OrbitState:
    """A measured machine state, kept independently of subsequent trials.

    Attributes
    ----------
    orbit : xtrack.Table
        BPM readings, trim readbacks and the closed-orbit particle.
    strengths : numpy.ndarray
        All trim readbacks in horizontal then vertical order.
    strengths_x, strengths_y : numpy.ndarray
        Horizontal and vertical trims in each optimizer's knob order, in radians.
    metrics : dict
        BPM and kick RMS/peak values for each plane.
    ready, target_met : bool
        Outer-bound and preferred-target checks, respectively.
    bpm_bound_ratio : float
        Largest RMS/limit or peak/limit ratio; values above one violate a bound.
    worst_bpm_rms, total_trim_squared : float
        Quantities used to select the best usable state.
    scaled_bpm_sum_squared, scaled_trim_sum_squared : float
        Sums of squared readings and trims normalized by the cleanup scales.
        Their weighted sum gives the objective at any corrector strength weight.
    source : dict
        Stage, weight and iteration that produced the state.
    """

    def __init__(self, *, orbit, optimizers, settings, source, targets=None):
        """Evaluate the supplied measurement without tracking or changing the machine.

        Parameters
        ----------
        orbit : xtrack.Table
            BPM readings, corrector readbacks and the closed-orbit particle.
        optimizers : sequence of CorrectionOptimizer
            BPM selections and corrector knob names for each plane.
        settings : types.SimpleNamespace
            BPM and kick normalization scales, bounds and preferred RMS target.
        source : dict
            Stage, corrector strength weight and iteration for the report.
        """
        metrics, strengths = {}, {}
        scaled_bpm_sum_squared = scaled_trim_sum_squared = 0.
        for opt in optimizers:
            readings = orbit['b' + opt.plane][opt.monitor_indices]
            if targets is not None:
                readings = readings - targets[opt.plane]
            theta = np.array([orbit[name] for name in opt.knob_names])
            strengths[opt.plane] = theta
            scaled_bpm_sum_squared += np.sum((readings / settings.bpm_scale)**2)
            scaled_trim_sum_squared += np.sum((theta / settings.kick_scale)**2)
            metrics[opt.plane] = dict(
                bpm_rms=float(np.sqrt(np.mean(readings**2))), bpm_max=float(np.max(np.abs(readings))),
                kick_rms=float(np.sqrt(np.mean(theta**2))), kick_max=float(np.max(np.abs(theta))))
        finite = all(np.isfinite(value) for plane in metrics.values() for value in plane.values())
        worst_rms = max(plane['bpm_rms'] for plane in metrics.values()) if finite else np.inf
        peak = max(plane['bpm_max'] for plane in metrics.values()) if finite else np.inf
        ready = bool(finite and worst_rms <= settings.max_bpm_rms and peak <= settings.max_bpm_abs)
        all_strengths = np.concatenate([strengths['x'], strengths['y']])
        self.orbit = orbit
        self.strengths = all_strengths
        self.strengths_x, self.strengths_y = np.split(all_strengths, [len(strengths['x'])])
        self.metrics = metrics
        self.ready = ready
        self.bpm_bound_ratio = max(worst_rms / settings.max_bpm_rms,
                                   peak / settings.max_bpm_abs)
        self.target_met = bool(ready and worst_rms <= settings.target_bpm_rms)
        self.worst_bpm_rms = worst_rms
        self.total_trim_squared = float(np.sum(all_strengths**2))
        self.source = source
        self.scaled_bpm_sum_squared = float(scaled_bpm_sum_squared)
        self.scaled_trim_sum_squared = float(scaled_trim_sum_squared)

    @property
    def twiss(self):
        return self.orbit.twiss

    @property
    def acquisition(self):
        return self.orbit.acquisition

    def better_than(self, other):
        """Compare states using the specification's priority order.

        Parameters
        ----------
        other : OrbitState
            Best state retained so far.

        Returns
        -------
        better : bool
            Target states: minimize trim norm, then RMS. Other usable states:
            minimize worst-plane RMS, then trim norm. Never select an unusable
            state; exact ties retain the earlier state.
        """
        if not self.ready:
            return False
        if not other.ready:
            return True
        if self.target_met != other.target_met:
            return self.target_met
        if self.target_met:
            return (self.total_trim_squared, self.worst_bpm_rms) < (
                other.total_trim_squared, other.worst_bpm_rms)
        return (self.worst_bpm_rms, self.total_trim_squared) < (
            other.worst_bpm_rms, other.total_trim_squared)


class OrbitCorrection(Correction):
    """Fit both planes with one gain per orbit, relative to the declared BPM targets.

    Global cleanup uses correct() with a fixed strength weight and BPM bounds.
    IP feedback applies full unregularized steps and checks its own tolerances.
    """

    knob_regularization_target = 0.
    retry_set_errors = False

    def __init__(self, line, *, optimizers, measurement, settings=None):
        self.line = line
        self.settings = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS) if settings is None else settings
        self.optimizers, self.measurement = optimizers, measurement
        self.targets = {opt.plane: np.array([t.value for t in opt.targets[:len(opt.monitor_indices)]])
                        for opt in optimizers}
        self.knobs = [name for opt in optimizers for name in opt.knob_names]
        if len(set(self.knobs)) != len(self.knobs):
            raise ValueError('The two planes must have disjoint correction knobs')
        self.corrector_strength_weight = 0.
        self.stage_index = 'orbit_correction'

    _snapshot_fields = Correction._snapshot_fields + (
        'corrector_strength_weight', 'stage_index')

    @property
    def default_gains(self):
        return tuple(2.**-i for i in range(self.settings.max_backtracks + 1))

    @property
    def knob_regularization_weight(self):
        # Xdeps squares its weight. The cleanup schedule weights the squared kick.
        return np.sqrt(self.corrector_strength_weight)

    def state_from_orbit(self, orbit, source=None):
        """Project one BPM readout onto the two declared orbit targets."""
        state = OrbitState(orbit=orbit, optimizers=self.optimizers, settings=self.settings,
                           source=source, targets=self.targets)
        # The orbit already contains the trim readbacks, even for an earlier point.
        self._capture_settings(orbit.acquisition, knob_values=state.strengths)
        return state

    def retain(self, measured):
        super().retain(measured)
        self.retained_metrics = measured.metrics

    def measure(self):
        orbit = self.measurement.run(co_guess=self.measured.orbit.particle_on_co)
        return self.state_from_orbit(orbit, dict(stage=self.stage_index,
            corrector_strength_weight=self.corrector_strength_weight, iteration=self.iterations_attempted))

    def _planes(self, measured):
        options = self._fit_options(measured)
        strengths = options.pop('knob_values')
        start = 0
        for opt in self.optimizers:
            stop = start + len(opt.knob_names)
            yield opt, slice(start, stop), dict(knob_values=strengths[start:stop], **options)
            start = stop

    def _direction(self, measured):
        return np.concatenate([opt.correction_direction(measured.orbit, **options)
                               for opt, _, options in self._planes(measured)])

    def objective(self, measured, *, return_residual=False):
        # Reuse both sums when the search changes weight at the same orbit.
        cost = (measured.scaled_bpm_sum_squared
                + self.corrector_strength_weight * measured.scaled_trim_sum_squared)
        if return_residual:
            residual = np.concatenate([opt.weighted_residual(measured.orbit, knob_values=options['knob_values'])
                                       for opt, _, options in self._planes(measured)])
            return cost, residual
        return cost

    def predicted_objective(self, measured, dk, *, return_change=False):
        dk = np.asarray(dk, dtype=float)
        if dk.shape != measured.strengths.shape:
            raise ValueError('Expected one increment per orbit corrector')
        return sum(opt.predicted_objective(measured.orbit, dk[indices], return_change=return_change, **options)
                   for opt, indices, options in self._planes(measured))

    def is_accepted(self, candidate, measured, *, return_info=False):
        before, after = self.objective(measured), self.objective(candidate)
        improves_bounds = not measured.ready and candidate.bpm_bound_ratio < measured.bpm_bound_ratio
        accepted = bool(np.isfinite(after) and after < before and (candidate.ready or improves_bounds))
        if not return_info:
            return accepted
        small = (measured.ready and candidate.ready
                 and abs(before - after) <= self.settings.relative_tolerance * max(before, 1e-30))
        return accepted, dict(objective_after=after, within_bounds=candidate.ready,
                              metrics=candidate.metrics, small_change=small)

    def _goal(self, measured):
        # Keep minimizing at this weight even inside the preferred BPM bounds.
        return False

    def _begin_scan(self):
        self.retained_objective = self.objective(self.measured)

    def _accepted_trial(self, info):
        self.retained_objective = info['objective_after']

    def _trial_stop_reason(self, info, accepted):
        if info.get('small_change'):
            return 'small_objective_change'

    def _record_trial(self, row):
        row.pop('small_change', None)
        self.report['trials'].append(row)
        logger.debug('Orbit iteration %d, gain %g: %s', row['iteration'], row['gain'], row)

    def _finish_step(self, row, trials, solver, previous):
        row['trials'] = trials
        if self.scan_stop_reason:
            return self.scan_stop_reason
        if not row['accepted']:
            return 'no_acceptable_step'

    def correct(self, orbit=None, *, corrector_strength_weight, co_guess=None,
                max_iterations=None, stage_index='orbit_correction', on_iteration=None, require_ready=False):
        """Fit both planes even when the input meets the preferred RMS target.

        Start from the supplied orbit or measure once with co_guess. Retry
        smaller gains from the last accepted settings and closed orbit.
        Stop on a small change of either sign only when both readings are
        within bounds. Keep a small improvement and roll back a small loss.
        Return the retained orbit and the trial report.
        """
        self._reset_iterations()
        if orbit is None:
            orbit = self.measurement.run(co_guess=co_guess)
        self.stage_index = stage_index
        self.corrector_strength_weight = float(corrector_strength_weight)
        self.retain(self.state_from_orbit(orbit, dict(stage='input', corrector_strength_weight=None, iteration=None)))
        self.restore()
        self.report = report = dict(corrector_strength_weight=self.corrector_strength_weight, trials=[])

        def notify(row):
            on_iteration(self.measured, self.iterations_attempted, row['accepted'])

        if max_iterations is None:
            max_iterations = self.settings.max_iterations
        result = self._iterate(max_iterations=max_iterations, initial_objective=self.objective(self.measured),
                               report=notify if on_iteration is not None else None)
        endpoint = self.measured
        report.update(iterations_attempted=self.iterations_attempted, stop_reason=result['stop_reason'],
                      endpoint_target_met=endpoint.target_met, ready=endpoint.ready, metrics=endpoint.metrics)
        if require_ready and not endpoint.ready:
            raise ValueError('Orbit correction endpoint is outside the BPM bounds')
        return SimpleNamespace(orbit=endpoint.orbit, report=report)


class OrbitCleanup:
    """Choose the strength penalty and retain the best usable orbit after threading.

    Each weight starts from the best state seen so far. The fixed-weight
    endpoint determines the next weight, while every accepted intermediate
    point can become the best state. On exit or interruption, install the
    best state's trims. The two response SVDs are shared across weights.
    """

    def __init__(self, line, reference, *, settings=None, measurement=None, responses=None):
        """Prepare the clean response models without acquiring the machine orbit."""
        self.settings = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS if settings is None else settings)
        _validate_settings(self.settings)
        self.line = line
        self.measurement = OrbitMeasurement(line) if measurement is None else measurement
        if self.measurement.line is not line:
            raise ValueError('Measurement must use the supplied line')
        self.optimizers = _build_optimizers(line, reference, self.measurement, self.settings, responses)
        self.correction = OrbitCorrection(line, optimizers=self.optimizers, measurement=self.measurement,
                                          settings=self.settings)
        self.knob_names = self.correction.knobs
        self.initial_state = self.best_state = None

    @property
    def current_state(self):
        return self.correction.measured

    def _consider(self, state, iteration, accepted):
        if accepted and state.better_than(self.best_state):
            self.best_state = state
        logger.info('Orbit cleanup iteration %d, weight %g: BPM RMS x/y = %.3f/%.3f um.',
            iteration, self.correction.corrector_strength_weight,
            state.metrics['x']['bpm_rms'] * 1e6, state.metrics['y']['bpm_rms'] * 1e6,
            extra={'event': 'orbit_progress', 'progress': {'orbit': state.metrics}})

    def run(self, *, orbit=None, co_guess=None, require_ready=False):
        """Raise the weight by decades, then bisect the successful/failed bracket in log space.

        Supply a retained ``orbit`` or acquire one using ``co_guess``. Each call
        starts a new weight search from that measurement.
        With ``require_ready=True``, raise ValueError if the selected state
        is outside the BPM bounds. The preferred RMS target need not be met.

        Returns
        -------
        result : types.SimpleNamespace
            Initial/selected orbits, readiness, selected corrector strength weight
            and the search report. Optimizers stay on
            this controller so retaining results does not retain their SVDs.
        """
        started = perf_counter()
        logger.info('Cleaning the initial orbit and selecting its weight.')
        settings = self.settings
        if orbit is None:
            orbit = self.measurement.run(co_guess=co_guess)
        self.initial_state = self.correction.state_from_orbit(orbit,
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
                result = self.correct_orbit_at_fixed_weight(
                    orbit=self.best_state.orbit,
                    corrector_strength_weight=corrector_strength_weight,
                    stage_index=stage_index, select_best=True,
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
            self.line.set(self.knob_names, self.best_state.strengths)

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
        return SimpleNamespace(initial_orbit=self.initial_state.orbit, orbit=best.orbit,
                               ready=best.ready,
                               corrector_strength_weight=best.source['corrector_strength_weight'],
                               report=report)

    def correct_orbit_at_fixed_weight(self, orbit=None, *, corrector_strength_weight,
                                     co_guess=None, max_iterations=None, stage_index='orbit_correction',
                                     select_best=False, require_ready=False):
        """Run one weight, optionally ranking accepted states during the adaptive search.

        A supplied orbit includes its trim readbacks. Other machine settings
        must still match that reading. With require_ready, the endpoint must
        satisfy the BPM bounds, even if it misses the preferred RMS target.
        """
        return self.correction.correct(orbit=orbit, corrector_strength_weight=corrector_strength_weight,
            co_guess=co_guess, max_iterations=max_iterations, stage_index=stage_index,
            on_iteration=self._consider if select_best else None, require_ready=require_ready)


def _build_optimizers(line, reference, measurement, settings, responses=None):
    """Build the two ordinary orbit optimizers with response A = R*kick_scale/bpm_scale.

    Parameters
    ----------
    line, reference, measurement, settings
        Machine, clean optics, shared action and cleanup settings.

    Returns
    -------
    optimizers : list of CorrectionOptimizer
        BPM-only optimizers; each response SVD is reused across weights.
    """
    model_orbit = measurement.from_twiss(reference, ideal=True)
    orbit_settings = copy(DEFAULT_ORBIT_CORR_SETTINGS)
    orbit_settings.orbit_tol = settings.target_bpm_rms
    orbit_settings.corrector_weight = 0.
    orbit_settings.rcond = 0.  # The strength penalty already damps weak modes.
    optimizers = []
    for plane in 'xy':
        opt = build_orbit_corr_optimizer(line, reference, plane=plane,
            measurement=measurement, orbit=model_orbit, settings=orbit_settings,
            response=None if responses is None else responses[plane],
            bpm_weight=1 / settings.bpm_scale, kick_weight=settings.kick_scale)
        optimizers.append(opt)
    return optimizers


def _validate_settings(settings):
    """Reject invalid controls before measuring or changing the machine.

    Parameters
    ----------
    settings : types.SimpleNamespace
        Cleanup scales, bounds, weight range and iteration budgets.
    """
    positive = ('bpm_scale', 'kick_scale', 'target_bpm_rms', 'max_bpm_rms',
                'max_bpm_abs', 'corrector_strength_weight_min',
                'corrector_strength_weight_max', 'weight_log_tolerance')
    if any(not np.isfinite(getattr(settings, name)) or getattr(settings, name) <= 0
           for name in positive):
        raise ValueError('Cleanup scales, bounds and weights must be finite and positive')
    if (settings.target_bpm_rms > settings.max_bpm_rms
            or settings.corrector_strength_weight_min > settings.corrector_strength_weight_max):
        raise ValueError('Invalid cleanup target/bound or weight range')
    for name in ('max_weight_trials', 'max_total_iterations', 'max_iterations', 'max_backtracks'):
        value = getattr(settings, name)
        minimum = 0 if name == 'max_backtracks' else 1
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f'Invalid cleanup {name}')
    if not np.isfinite(settings.relative_tolerance) or settings.relative_tolerance < 0:
        raise ValueError('Invalid relative objective tolerance')
