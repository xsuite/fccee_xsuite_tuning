"""Initial closed-orbit cleanup: weight search, iterations, then trial steps."""

from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from corr_orbit import (DEFAULT_ORBIT_CORR_SETTINGS, OrbitMeasurement,
                        build_orbit_corr_optimizer)


DEFAULT_ORBIT_CLEANUP_SETTINGS = SimpleNamespace(
    bpm_scale=50e-6, kick_scale=100e-6,
    target_bpm_rms=50e-6, max_bpm_rms=100e-6, max_bpm_abs=2e-3,
    corrector_strength_weight_min=1e-3, corrector_strength_weight_max=100.,
    weight_log_tolerance=.1,
    max_weight_trials=12, max_total_iterations=90, max_iterations=15,
    max_backtracks=7, relative_tolerance=1e-6,
)


@dataclass(frozen=True)
class OrbitState:
    """A measured machine state, kept independently of subsequent trials.

    Attributes
    ----------
    orbit : xtrack.Table
        BPM readings, trim readbacks and the closed-orbit particle.
    strengths : numpy.ndarray
        Physical trims in the combined optimizer knob order, in radians.
    metrics : dict
        BPM and kick RMS/peak values for each plane.
    ready, target_met : bool
        Outer-bound and preferred-target checks, respectively.
    worst_bpm_rms, total_trim_squared : float
        Quantities used to select the best usable state.
    source : dict
        Stage, weight and iteration that produced the state.
    """

    orbit: xt.Table
    strengths: np.ndarray
    metrics: dict
    ready: bool
    target_met: bool
    worst_bpm_rms: float
    total_trim_squared: float
    source: dict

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
    objective decreases and BPM readings satisfy the bounds. It reuses the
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
        Shared noise-free, orbit-only acquisition for both planes.
    orbit : xtrack.Table, optional
        Initial acquisition, including ``particle_on_co`` for subsequent guesses.
    log : callable, optional
        Receives trial, stage and selection messages.

    Notes
    -----
    ``current_state`` is the latest accepted state at this weight;
    ``best_state`` is the selected state across all weights. Each weight
    starts from the best state. The workflow restores it even on interruption.
    Two response SVDs are reused throughout. No tune guard or full-Twiss veto.
    """

    def __init__(self, line, reference, *, settings=None, measurement=None,
                 orbit=None, log=print):
        """Prepare orbit cleanup; call ``run()`` to perform the correction.

        Store the machine, BPM measurement action, two correction optimizers,
        settings, and initial/current/best machine states. Construction takes
        an initial measurement if none is supplied, but does not correct the
        machine. Parameters are described in the class docstring.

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
           bounds. Otherwise try a smaller step. Repeat until progress stalls
           or the iteration allowance is exhausted.
        2. Outer loop: try increasingly strong weights. Start at 0.001. If
           the inner loop ends with both BPM RMS values at most 50 um, try
           a weight ten times larger, capped at 100. On a miss, try a weight
           between the last successful and unsuccessful values (geometric mean).

        """
        self.settings = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS if settings is None else settings)
        _validate_settings(self.settings)
        self.line = line
        self.log = log
        self.measurement = OrbitMeasurement(line) if measurement is None else measurement
        if self.measurement.line is not line:
            raise ValueError('Measurement must use the supplied line')
        if orbit is None:
            orbit = self.measurement.run()
        self.optimizers = _build_optimizers(line, reference, self.measurement, orbit, self.settings)
        self.knob_names = [name for opt in self.optimizers for name in opt.knob_names]
        if len(set(self.knob_names)) != len(self.knob_names):
            raise ValueError('The two planes must have disjoint correction knobs')
        self.initial_state = describe_state(
            orbit, self.optimizers, self.settings,
            dict(stage='input', corrector_strength_weight=None, iteration=None))
        self.current_state = self.best_state = self.initial_state

    def run(self):
        """Run the search described in ``__init__`` and install the best state.

        Returns
        -------
        result : types.SimpleNamespace
            Initial/selected orbits, optimizers, and the search report.
        """
        settings = self.settings
        history = []
        iterations_attempted = 0
        corrector_strength_weight = settings.corrector_strength_weight_min
        lower_weight = upper_weight = None
        stop_reason = 'weight_budget'
        try:
            for stage_index in range(settings.max_weight_trials):
                remaining = settings.max_total_iterations - iterations_attempted
                stage = self.correct_at_fixed_weight(
                    corrector_strength_weight, stage_index=stage_index,
                    max_iterations=min(settings.max_iterations, remaining))
                history.append(stage)
                iterations_attempted += stage['iterations_attempted']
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
            orbit_trials=sum(len(stage['trials']) for stage in history),
            settings=vars(settings), history=history)
        self.log(f'Orbit cleanup: {report["status"]}; preferred target: {best.target_met}; '
                 f'stop: {stop_reason}; selected: {best.source}')
        return SimpleNamespace(initial_orbit=self.initial_state.orbit, orbit=best.orbit,
                               optimizers=self.optimizers, report=report)

    def correct_at_fixed_weight(self, corrector_strength_weight, *, stage_index, max_iterations):
        """Start from the best state and iterate at one fixed weight.

        Parameters
        ----------
        corrector_strength_weight : float
            Dimensionless lambda multiplying squared normalized corrector
            strengths in the objective, fixed for this stage.
        stage_index, max_iterations : int
            Stage number and iteration allowance.

        Returns
        -------
        stage : dict
            Trial history, stop reason and endpoint metrics.
        """
        self.current_state = self.best_state
        self.line.set(self.knob_names, self.current_state.strengths)
        stage = dict(corrector_strength_weight=float(corrector_strength_weight),
                     iterations_attempted=0, stop_reason='iteration_limit', trials=[])
        self.log(f'Corrector strength weight {corrector_strength_weight:g}, '
                 f'starting from {self.best_state.source}')
        for iteration in range(1, max_iterations + 1):
            stage['iterations_attempted'] += 1
            candidate, trials = self.try_step(corrector_strength_weight, iteration, stage_index=stage_index)
            stage['trials'].extend(trials)
            if candidate is None:
                stage['stop_reason'] = 'no_acceptable_step'
                break

            self.current_state = candidate
            if candidate.better_than(self.best_state):
                self.best_state = candidate

            before = trials[-1]['objective_before']
            after = trials[-1]['objective_after']
            if before - after <= self.settings.relative_tolerance * max(before, 1e-30):
                stage['stop_reason'] = 'small_objective_change'
                break
        stage['endpoint_target_met'] = self.current_state.target_met
        stage['metrics'] = self.current_state.metrics
        self.log(f'Corrector strength weight {corrector_strength_weight:g}: '
                 f'{stage["stop_reason"]}; {self.current_state.metrics}')
        return stage

    def try_step(self, corrector_strength_weight, iteration, *, stage_index):
        """Backtrack one combined direction from the current accepted state.

        Parameters
        ----------
        corrector_strength_weight : float
            Current positive lambda.
        iteration, stage_index : int
            Indices for trial reporting and accepted-state provenance.

        Returns
        -------
        candidate : OrbitState or None
            Accepted state, or None with the baseline restored.
        trials : list of dict
            Gain, objective, bounds and any orbit-search error for every trial.
        """
        baseline = self.current_state
        direction = np.concatenate([
            _regularized_direction(opt, baseline.orbit, corrector_strength_weight, self.settings)
            for opt in self.optimizers])
        if not np.all(np.isfinite(direction)):
            raise ValueError('Non-finite regularized orbit direction')
        before = _objective(baseline.orbit, self.optimizers, corrector_strength_weight, self.settings)
        trials = []
        accepted = False
        try:
            for backtrack in range(self.settings.max_backtracks + 1):
                gain = 2.**(-backtrack)
                self.line.set(self.knob_names, baseline.strengths + gain * direction)
                record = dict(iteration=iteration, gain=gain, objective_before=before, accepted=False)
                try:
                    orbit = self.measurement.run(co_guess=baseline.orbit.particle_on_co)
                    candidate = describe_state(
                        orbit, self.optimizers, self.settings,
                        dict(stage=stage_index,
                             corrector_strength_weight=float(corrector_strength_weight),
                             iteration=iteration))
                    after = _objective(orbit, self.optimizers, corrector_strength_weight, self.settings)
                    accepted = bool(np.isfinite(after) and after < before and candidate.ready)
                    record.update(objective_after=after, within_bounds=candidate.ready,
                                  metrics=candidate.metrics, accepted=accepted)
                except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
                    record['error'] = str(error)
                trials.append(record)
                self.log(f'  Iteration {iteration}, gain {gain:g}: '
                         f'{"accepted" if accepted else "rejected"}; {record}')
                if accepted:
                    return candidate, trials
                self.line.set(self.knob_names, baseline.strengths)
        finally:
            if not accepted:
                self.line.set(self.knob_names, baseline.strengths)
        return None, trials


def describe_state(orbit, optimizers, settings, source):
    """Calculate bounds and selection quantities from a measured snapshot.

    Parameters
    ----------
    orbit : xtrack.Table
        BPM readings and trim readbacks; never read live machine values here.
    optimizers : sequence of CorrectionOptimizer
        Plane-specific BPM selections and knob names.
    settings : types.SimpleNamespace
        BPM RMS/peak bounds and preferred RMS target.
    source : dict
        State provenance for the final report.

    Returns
    -------
    state : OrbitState
        Named, immutable fields describing the measurement and its controls.
    """
    metrics, strengths = {}, []
    for opt in optimizers:
        readings = orbit['b' + opt.plane][opt.monitor_indices]
        theta = np.array([orbit[name] for name in opt.knob_names])
        strengths.extend(theta)
        metrics[opt.plane] = dict(
            bpm_rms=float(np.sqrt(np.mean(readings**2))), bpm_max=float(np.max(np.abs(readings))),
            kick_rms=float(np.sqrt(np.mean(theta**2))), kick_max=float(np.max(np.abs(theta))))
    finite = all(np.isfinite(value) for plane in metrics.values() for value in plane.values())
    worst_rms = max(plane['bpm_rms'] for plane in metrics.values()) if finite else np.inf
    peak = max(plane['bpm_max'] for plane in metrics.values()) if finite else np.inf
    ready = bool(finite and worst_rms <= settings.max_bpm_rms and peak <= settings.max_bpm_abs)
    return OrbitState(
        orbit=orbit, strengths=np.array(strengths), metrics=metrics, ready=ready,
        target_met=bool(ready and worst_rms <= settings.target_bpm_rms),
        worst_bpm_rms=worst_rms, total_trim_squared=float(np.sum(np.square(strengths))), source=source)


def _build_optimizers(line, reference, measurement, orbit, settings):
    """Build the two ordinary orbit optimizers with response A = R*kick_scale/bpm_scale.

    Parameters
    ----------
    line, reference, measurement, orbit, settings
        Machine, clean optics, shared action, initial snapshot and cleanup settings.

    Returns
    -------
    optimizers : list of CorrectionOptimizer
        BPM-only optimizers; each response SVD is reused across weights.
    """
    orbit_settings = copy(DEFAULT_ORBIT_CORR_SETTINGS)
    orbit_settings.orbit_tol = settings.target_bpm_rms
    orbit_settings.corrector_weight = 0.
    orbit_settings.rcond = None
    optimizers = []
    for plane in 'xy':
        opt = build_orbit_corr_optimizer(line, reference, plane=plane,
            measurement=measurement, orbit=orbit, settings=orbit_settings)
        for target in opt.targets:
            target.weight = 1 / settings.bpm_scale
        for vary in opt.vary:
            vary.weight = settings.kick_scale
        optimizers.append(opt)
    return optimizers


def _regularized_direction(optimizer, orbit, corrector_strength_weight, settings):
    """Return the total-strength ridge solution minus the present trims.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        BPM-only optimizer scaled by ``_build_optimizers``.
    orbit : xtrack.Table
        Fixed baseline readings and trim readbacks.
    corrector_strength_weight : float
        Positive lambda in the scaled sum-of-squares objective.
    settings : types.SimpleNamespace
        Supplies the BPM and kick scales.

    Returns
    -------
    delta : numpy.ndarray
        Physical kick changes in radians, including removal of null-space kicks.
    """
    svd = optimizer.response.svd
    theta = np.array([orbit[name] for name in optimizer.knob_names])
    residual = orbit['b' + optimizer.plane][optimizer.monitor_indices] / settings.bpm_scale
    projected = svd.s * (svd.Vh @ (theta / settings.kick_scale)) - svd.U.T @ residual
    total = settings.kick_scale * (
        svd.Vh.T @ (svd.s / (svd.s**2 + corrector_strength_weight) * projected))
    return total - theta


def _objective(orbit, optimizers, corrector_strength_weight, settings):
    """Evaluate the specified summed BPM-plus-strength objective.

    Parameters
    ----------
    orbit, optimizers, corrector_strength_weight, settings
        Snapshot, plane optimizers, lambda and fixed scales.

    Returns
    -------
    objective : float
        Sum of scaled BPM squares plus lambda times scaled total-trim squares.
    """
    value = 0.
    for opt in optimizers:
        readings = orbit['b' + opt.plane][opt.monitor_indices]
        strengths = np.array([orbit[name] for name in opt.knob_names])
        value += np.sum((readings / settings.bpm_scale)**2)
        value += corrector_strength_weight * np.sum((strengths / settings.kick_scale)**2)
    return float(value)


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
