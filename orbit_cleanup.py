"""Initial orbit cleanup and fixed-penalty recovery using shared response SVDs."""

import logging
from time import perf_counter
from copy import copy
from types import SimpleNamespace

import numpy as np
import xtrack as xt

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

    def __init__(self, *, orbit, optimizers, settings, source):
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
        self.strengths_x = strengths['x']
        self.strengths_y = strengths['y']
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


class OrbitCleanup:
    """Reduce the closed orbit and corrector strengths after threading.

    Holds the machine line, BPM measurement action, horizontal and vertical
    correction optimizers, and cleanup settings. Stores the initial, current
    accepted, and best retained states as ``OrbitState`` objects containing
    measured orbits, corrector strengths, and quality metrics.

    ``run()`` searches the corrector strength weight. At each fixed weight,
    it computes correction steps using the nominal response matrices and
    tests them on the machine, reducing the step size until the measured
    objective decreases and the orbit stays within the bounds or moves closer
    to them from outside. It reuses the
    two response SVDs, installs the best retained state, and returns the
    selected orbit and a report of the search.

    Parameters
    ----------
    line : xtrack.Line
        Threaded machine. Errors and nonlinear strengths remain fixed.
    reference : xtrack.TwissTable
        Clean periodic optics; model-preparation switches must be restored.
    settings : types.SimpleNamespace, optional
        Copy of ``DEFAULT_ORBIT_CLEANUP_SETTINGS``.
    measurement : corr_orbit.OrbitMeasurement, optional
        Shared orbit-only acquisition for both planes.
    responses : dict, optional
        Raw matrices or exported Xdeps response data keyed by x/y. Otherwise
        compute the responses from the reference.

    Notes
    -----
    ``current_state`` is the latest accepted state at this weight;
    ``best_state`` is the selected state across all weights. Each weight
    starts from the best state. The workflow restores it even on interruption.
    Two response SVDs are reused throughout. No tune guard or full-Twiss veto.
    """

    def __init__(self, line, reference, *, settings=None, measurement=None, responses=None):
        """Prepare orbit cleanup; call ``run()`` to perform the correction.

        Store the machine, BPM measurement action, two correction optimizers,
        and settings. Construction uses the ideal reference without acquiring
        the machine orbit. Parameters are described in the class docstring.

        Notes
        -----
        The aim is to remove unnecessarily large corrector kicks left by
        threading while keeping the orbit small. The corrector strength
        weight, lambda, controls the compromise: small lambda prioritizes
        a small orbit; large lambda favors weaker correctors.

        The algorithm has two loops:

        1. Inner loop: correct at one fixed weight. Starting from the best
           retained machine, calculate a correction that reduces the combined
           orbit-and-strength objective. Apply it and remeasure. Accept only
           if the objective decreases and the BPM readings satisfy the outer
           bounds, or improve the worst normalized violation while starting
           outside. Otherwise try a smaller step. Repeat until progress stalls
           or the iteration allowance is exhausted.
        2. Outer loop: try increasingly strong weights. Start at 0.001. If
           the inner loop ends with both BPM RMS values at most 50 um, try
           a weight ten times larger, capped at 100. On a miss, try a weight
           between the last successful and unsuccessful values (geometric mean).

        """
        self.settings = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS if settings is None else settings)
        _validate_settings(self.settings)
        self.line = line
        self.measurement = OrbitMeasurement(line) if measurement is None else measurement
        if self.measurement.line is not line:
            raise ValueError('Measurement must use the supplied line')
        self.optimizers = _build_optimizers(line, reference, self.measurement, self.settings, responses)
        self.knob_names = [name for opt in self.optimizers for name in opt.knob_names]
        if len(set(self.knob_names)) != len(self.knob_names):
            raise ValueError('The two planes must have disjoint correction knobs')
        self.initial_state = self.current_state = self.best_state = None

    def run(self, *, orbit=None, co_guess=None, require_ready=False):
        """Run the search described in ``__init__`` and install the best state.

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
        self.initial_state = OrbitState(
            orbit=orbit, optimizers=self.optimizers, settings=settings,
            source=dict(stage='input', corrector_strength_weight=None, iteration=None))
        self.current_state = self.best_state = self.initial_state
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
            self.line.set(self.knob_names, np.concatenate(
                [self.best_state.strengths_x, self.best_state.strengths_y]))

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
        """Correct from the supplied orbit at a caller-supplied fixed penalty.

        Supply a retained ``orbit`` or acquire one using ``co_guess``.
        Restore the orbit's trim readbacks; other machine settings must still
        match that measurement. Reuse the response SVDs and return the last
        accepted endpoint, even if the input already meets the 50 um target.

        Stop when the absolute objective change is within relative_tolerance
        times the starting objective and both states satisfy the BPM bounds.
        Improving trials are retained; worsening trials are rolled back.
        Outside the BPM bounds, intermediate trials may remain outside if they
        reduce both the objective and the largest normalized bound violation.
        Once inside, all subsequent trials must stay inside the bounds.

        Initial cleanup passes ``select_best=True`` to retain candidates in
        ``best_state``. Other callers leave it false. ``stage_index`` labels
        the trial history; ``max_iterations`` defaults to the cleanup setting.

        Return ``orbit`` and ``report`` with endpoint metrics, trial history
        and ``ready`` for the BPM bounds. Restore the last accepted orbit trims
        on interruption and propagate the exception. The workflow owns full
        periodic Twiss validation and rollback of combined magnet/orbit trials.
        With ``require_ready=True``, raise ValueError if the endpoint is outside
        the BPM bounds; reaching the preferred RMS target is not required.
        """
        settings = self.settings
        if max_iterations is None:
            max_iterations = settings.max_iterations
        if orbit is None:
            orbit = self.measurement.run(co_guess=co_guess)
        self.current_state = OrbitState(
            orbit=orbit, optimizers=self.optimizers, settings=settings,
            source=dict(stage='input', corrector_strength_weight=None, iteration=None))
        self.line.set(self.knob_names, np.concatenate(
            [self.current_state.strengths_x, self.current_state.strengths_y]))
        report = dict(corrector_strength_weight=float(corrector_strength_weight),
                     iterations_attempted=0, stop_reason='iteration_limit', trials=[])
        logger.debug('Corrector strength weight %g, starting from %s',
                     corrector_strength_weight, self.current_state.source)

        for iteration in range(1, max_iterations + 1):
            report['iterations_attempted'] += 1
            state_at_start_iter = self.current_state
            plane_strengths = (state_at_start_iter.strengths_x, state_at_start_iter.strengths_y)
            strengths_at_start_iter = np.concatenate(plane_strengths)

            # Solve for total strengths in each plane using the cached SVD.
            kick_change = []
            for opt, kicks in zip(self.optimizers, plane_strengths):
                svd = opt.response.svd
                readings = state_at_start_iter.orbit['b' + opt.plane][opt.monitor_indices]
                scaled_kicks = kicks / settings.kick_scale
                scaled_orbit = readings / settings.bpm_scale

                # Express the required correction in the SVD basis.
                kick_modes = svd.Vh @ scaled_kicks
                orbit_modes = svd.U.T @ scaled_orbit
                rhs = svd.s * kick_modes - orbit_modes

                # Solve for total kicks, with the corrector strength weight.
                inverse_response = svd.s / (svd.s**2 + corrector_strength_weight)
                new_kick_modes = inverse_response * rhs
                new_kicks = settings.kick_scale * (svd.Vh.T @ new_kick_modes)
                kick_change.append(new_kicks - kicks)
            kick_change = np.concatenate(kick_change)
            if not np.all(np.isfinite(kick_change)):
                raise ValueError('Non-finite corrector kick change')

            objective_before = (
                state_at_start_iter.scaled_bpm_sum_squared
                + corrector_strength_weight * state_at_start_iter.scaled_trim_sum_squared)
            accepted = small_change = False
            try:
                # Retry smaller steps from the iteration-start state in both planes.
                for backtrack in range(settings.max_backtracks + 1):
                    gain = 2.**(-backtrack)
                    self.line.set(self.knob_names, strengths_at_start_iter + gain * kick_change)
                    trial_log = dict(iteration=iteration, gain=gain,
                                     objective_before=objective_before, accepted=False)
                    try:
                        orbit = self.measurement.run(co_guess=state_at_start_iter.orbit.particle_on_co)
                        candidate_state = OrbitState(
                            orbit=orbit, optimizers=self.optimizers, settings=settings,
                            source=dict(stage=stage_index,
                                        corrector_strength_weight=float(corrector_strength_weight),
                                        iteration=iteration))
                        objective_after = (
                            candidate_state.scaled_bpm_sum_squared
                            + corrector_strength_weight * candidate_state.scaled_trim_sum_squared)
                        accepted = bool(
                            np.isfinite(objective_after)
                            and objective_after < objective_before
                            and (candidate_state.ready or (not state_at_start_iter.ready
                                and candidate_state.bpm_bound_ratio < state_at_start_iter.bpm_bound_ratio)))
                        small_change = bool(state_at_start_iter.ready and candidate_state.ready
                            and abs(objective_before - objective_after)
                                <= settings.relative_tolerance * max(objective_before, 1e-30))
                        trial_log.update(
                            objective_after=objective_after, within_bounds=candidate_state.ready,
                            metrics=candidate_state.metrics, accepted=accepted)
                    except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
                        trial_log['error'] = str(error)
                    report['trials'].append(trial_log)
                    logger.debug('Iteration %d, gain %g: %s; %s',
                                 iteration, gain, 'accepted' if accepted else 'rejected', trial_log)
                    if accepted:
                        self.current_state = candidate_state
                        if select_best and candidate_state.better_than(self.best_state):
                            self.best_state = candidate_state
                        break
                    if small_change:
                        break
                    self.line.set(self.knob_names, strengths_at_start_iter)
            finally:
                self.line.set(self.knob_names, np.concatenate(
                    [self.current_state.strengths_x, self.current_state.strengths_y]))

            if select_best:
                logger.info('Orbit cleanup iteration %d, weight %g: BPM RMS x/y = %.3f/%.3f um.',
                    iteration, corrector_strength_weight,
                    self.current_state.metrics['x']['bpm_rms'] * 1e6,
                    self.current_state.metrics['y']['bpm_rms'] * 1e6,
                    extra={'event': 'orbit_progress', 'progress': {'orbit': self.current_state.metrics}})
            if small_change:
                report['stop_reason'] = 'small_objective_change'
                break
            if not accepted:
                report['stop_reason'] = 'no_acceptable_step'
                break

        report['endpoint_target_met'] = self.current_state.target_met
        report['ready'] = self.current_state.ready
        report['metrics'] = self.current_state.metrics
        logger.debug('Corrector strength weight %g: %s; %s',
                     corrector_strength_weight, report['stop_reason'], self.current_state.metrics)
        if require_ready and not self.current_state.ready:
            raise ValueError('Orbit correction endpoint is outside the BPM bounds')
        return SimpleNamespace(orbit=self.current_state.orbit, report=report)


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
    orbit_settings.rcond = None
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
