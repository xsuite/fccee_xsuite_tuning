"""Initial closed-orbit cleanup following the prototype's penalty-search recipe."""

from copy import copy
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from corr_orbit import (DEFAULT_ORBIT_CORR_SETTINGS, OrbitMeasurement,
                        build_orbit_corr_optimizer)


DEFAULT_ORBIT_CLEANUP_SETTINGS = SimpleNamespace(
    bpm_scale=50e-6, kick_scale=100e-6,
    target_bpm_rms=50e-6, max_bpm_rms=100e-6, max_bpm_abs=2e-3,
    penalty_min=1e-3, penalty_max=100., penalty_log_tolerance=.1,
    max_penalty_trials=12, max_total_iterations=90, max_iterations=15,
    max_backtracks=7, relative_tolerance=1e-6,
)


def clean_initial_orbit(line, reference, *, settings=None, measurement=None,
                        orbit=None, log=print):
    """Search the strength penalty and retain the best usable orbit.

    Parameters
    ----------
    line : xtrack.Line
        Machine after threading, with errors and nonlinear strengths retained.
    reference : xtrack.TwissTable
        Clean periodic optics, with errors and orbit trims off during its
        calculation only. The machine must already be restored on entry.
    settings : types.SimpleNamespace, optional
        Copy of ``DEFAULT_ORBIT_CLEANUP_SETTINGS``. Scales and bounds are in
        metres/radians; penalty and relative tolerances are dimensionless.
    measurement : corr_orbit.OrbitMeasurement, optional
        Shared noise-free BPM readout. Uses orbit-only Twiss for acceptance.
    orbit : xtrack.Table, optional
        Initial measurement, including its ``particle_on_co`` search guess.
    log : callable, optional
        Receives progress messages for trials, stages and final selection.

    Returns
    -------
    result : types.SimpleNamespace
        ``initial_orbit``, selected ``orbit``, two ordinary ``optimizers`` and
        a JSON-serializable ``report`` with settings, history and readiness.
        The selected trims are installed, including after an ordinary stall.

    Notes
    -----
    Two nominal response SVDs serve every penalty. Each stage starts from the
    best retained state. Prefer minimum total squared trims among states with
    BPM RMS <= 50 um per plane; otherwise prefer smallest worst-plane RMS
    within the 100 um RMS / 2 mm peak bounds. Input is always a candidate.
    If no state is usable, restore input and report ``not_ready``. Unexpected
    exceptions and interruptions restore the best state before propagating.
    No tune guard, error ramp, nonlinear-strength change or full-Twiss veto.
    """
    settings = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS if settings is None else settings)
    _validate_settings(settings)
    if measurement is None:
        measurement = OrbitMeasurement(line)
    if measurement.line is not line:
        raise ValueError('Measurement must use the supplied line')
    if orbit is None:
        orbit = measurement.run()
    initial = orbit
    optimizers = _build_optimizers(line, reference, measurement, orbit, settings)
    knobs = [name for opt in optimizers for name in opt.knob_names]
    if len(set(knobs)) != len(knobs):
        raise ValueError('The two planes must have disjoint correction knobs')
    best = _candidate(orbit, optimizers, settings,
                      dict(stage='input', penalty=None, iteration=None))
    initial_metrics = best['metrics']
    history, attempted = [], 0
    penalty, low, high = settings.penalty_min, None, None
    stop_reason = 'penalty_budget'
    try:
        for stage_index in range(settings.max_penalty_trials):
            line.set(knobs, best['strengths'])
            limit = min(settings.max_iterations, settings.max_total_iterations - attempted)
            best, endpoint, stage = _run_penalty(
                measurement, optimizers, best, penalty, settings,
                stage_index=stage_index, max_iterations=limit, log=log)
            history.append(stage)
            attempted += stage['iterations_attempted']
            if attempted >= settings.max_total_iterations:
                stop_reason = 'iteration_budget'
                break
            if endpoint['target_met']:
                low = penalty
                if penalty == settings.penalty_max:
                    stop_reason = 'upper_penalty_bound'
                    break
            else:
                high = penalty
                if low is None:
                    stop_reason = 'lower_penalty_target_unmet'
                    break
            if high is None:
                penalty = min(10 * penalty, settings.penalty_max)
            elif np.log10(high / low) <= settings.penalty_log_tolerance:
                stop_reason = 'penalty_bracket_converged'
                break
            else:
                penalty = float(np.sqrt(low * high))
    finally:
        line.set(knobs, best['strengths'])
    report = dict(status='ready' if best['ready'] else 'not_ready',
        ready_for_optics=best['ready'], target_met=best['target_met'],
        stop_reason=stop_reason, selected_state=best['source'],
        before=initial_metrics, after=best['metrics'],
        total_trim_squared=best['total_trim_squared'],
        iterations_attempted=attempted,
        orbit_trials=sum(len(stage['trials']) for stage in history),
        settings=vars(settings), history=history)
    log(f'Orbit cleanup: {report["status"]}; preferred target: {best["target_met"]}; '
        f'stop: {stop_reason}; selected: {best["source"]}')
    return SimpleNamespace(initial_orbit=initial, orbit=best['orbit'],
                           optimizers=optimizers, report=report)


def _build_optimizers(line, reference, measurement, orbit, settings):
    """Use ordinary orbit optimizers, scaling their cached response to A.

    Parameters
    ----------
    line, reference, measurement, orbit, settings
        Inputs to ``clean_initial_orbit``.

    Returns
    -------
    optimizers : list of CorrectionOptimizer
        BPM-only targets with weights 1/bpm_scale and Vary weights kick_scale.
        Thus ``response.svd`` decomposes A = R*kick_scale/bpm_scale, once per
        plane. No augmented identity block or singular-value truncation.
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


def _regularized_direction(optimizer, orbit, penalty, settings):
    """Return the total-strength ridge solution minus the present trims.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        BPM-only optimizer scaled by ``_build_optimizers``.
    orbit : xtrack.Table
        Fixed baseline readings and trim readbacks.
    penalty : float
        Positive lambda in the scaled sum-of-squares objective.
    settings : types.SimpleNamespace
        Supplies the BPM and kick scales.

    Returns
    -------
    delta : numpy.ndarray
        Physical kick changes in radians. No machine changes or new SVD when
        lambda changes. The total solution removes inherited null-space kicks.
    """
    svd = optimizer.response.svd
    theta = np.array([orbit[name] for name in optimizer.knob_names])
    residual = orbit['b' + optimizer.plane][optimizer.monitor_indices] / settings.bpm_scale
    projected = svd.s * (svd.Vh @ (theta / settings.kick_scale)) - svd.U.T @ residual
    total = settings.kick_scale * (svd.Vh.T @ (svd.s / (svd.s**2 + penalty) * projected))
    return total - theta


def _objective(orbit, optimizers, penalty, settings):
    """Evaluate the specification's summed BPM-plus-strength objective.

    Parameters
    ----------
    orbit, optimizers, penalty, settings
        Measurement, plane optimizers, lambda and fixed scales.

    Returns
    -------
    objective : float
        Sum of squared normalized readings plus lambda times squared
        normalized total trims. Evaluates only the supplied snapshot.
    """
    value = 0.
    for opt in optimizers:
        readings = orbit['b' + opt.plane][opt.monitor_indices]
        strengths = np.array([orbit[name] for name in opt.knob_names])
        value += np.sum((readings / settings.bpm_scale)**2)
        value += penalty * np.sum((strengths / settings.kick_scale)**2)
    return float(value)


def _candidate(orbit, optimizers, settings, source):
    """Describe and rank an input or accepted state without reading the machine.

    Parameters
    ----------
    orbit, optimizers, settings, source
        Measurement, plane optimizers, bounds and state provenance.

    Returns
    -------
    candidate : dict
        Readiness, preferred-target flag, rank, snapshot and scalar metrics.
        Nonusable candidates tie, so an unusable input is retained if no
        accepted state satisfies the outer bounds.
    """
    metrics, strengths = {}, []
    for opt in optimizers:
        b = orbit['b' + opt.plane][opt.monitor_indices]
        theta = np.array([orbit[name] for name in opt.knob_names])
        strengths.extend(theta)
        metrics[opt.plane] = dict(bpm_rms=float(np.sqrt(np.mean(b**2))),
            bpm_max=float(np.max(np.abs(b))),
            kick_rms=float(np.sqrt(np.mean(theta**2))), kick_max=float(np.max(np.abs(theta))))
    finite = all(np.isfinite(value) for plane in metrics.values() for value in plane.values())
    rms = max(plane['bpm_rms'] for plane in metrics.values()) if finite else np.inf
    peak = max(plane['bpm_max'] for plane in metrics.values()) if finite else np.inf
    ready = bool(finite and rms <= settings.max_bpm_rms and peak <= settings.max_bpm_abs)
    target = bool(ready and rms <= settings.target_bpm_rms)
    norm = float(np.sum(np.square(strengths)))
    rank = (0, norm, rms) if target else (1, rms, norm) if ready else (2, np.inf, np.inf)
    return dict(orbit=orbit, strengths=np.array(strengths), metrics=metrics,
                ready=ready, target_met=target, total_trim_squared=norm, rank=rank, source=source)


def _try_step(measurement, optimizers, baseline, penalty, settings, iteration, log):
    """Try one combined direction with rollback and gains 1 through 1/128.

    Parameters
    ----------
    measurement, optimizers, baseline, penalty, settings, iteration, log
        Shared action, plane optimizers, accepted snapshot, lambda, controls,
        iteration number and logger.

    Returns
    -------
    candidate : dict or None
        Accepted candidate, or None with the baseline restored.
    trials : list of dict
        Each attempt's gain, objective, bounds, outcome and any search error.
    """
    line = measurement.line
    knobs = [name for opt in optimizers for name in opt.knob_names]
    orbit = baseline['orbit']
    direction = np.concatenate([_regularized_direction(opt, orbit, penalty, settings)
                                for opt in optimizers])
    if not np.all(np.isfinite(direction)):
        raise ValueError('Non-finite regularized orbit direction')
    before = _objective(orbit, optimizers, penalty, settings)
    trials, accepted = [], False
    try:
        for backtrack in range(settings.max_backtracks + 1):
            gain = 2.**(-backtrack)
            line.set(knobs, baseline['strengths'] + gain * direction)
            record = dict(iteration=iteration, gain=gain, objective_before=before, accepted=False)
            try:
                trial = measurement.run(co_guess=orbit.particle_on_co)
                candidate = _candidate(trial, optimizers, settings,
                    dict(stage=baseline['source']['stage'], penalty=float(penalty), iteration=iteration))
                after = _objective(trial, optimizers, penalty, settings)
                accepted = bool(np.isfinite(after) and after < before and candidate['ready'])
                record.update(objective_after=after, within_bounds=candidate['ready'],
                              metrics=candidate['metrics'], accepted=accepted)
            except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
                record['error'] = str(error)
            trials.append(record)
            log(f'  Iteration {iteration}, gain {gain:g}: '
                f'{"accepted" if accepted else "rejected"}; {record}')
            if accepted:
                return candidate, trials
            line.set(knobs, baseline['strengths'])
    finally:
        if not accepted:
            line.set(knobs, baseline['strengths'])
    return None, trials


def _run_penalty(measurement, optimizers, best, penalty, settings, *,
                 stage_index, max_iterations, log):
    """Run a fixed-penalty stage, retaining every accepted state as a candidate.

    Parameters
    ----------
    measurement, optimizers, best, penalty, settings
        Shared action, optimizers, best state so far, lambda and controls.
    stage_index, max_iterations : int
        Stage number and remaining iteration allowance.
    log : callable
        Receives progress messages.

    Returns
    -------
    best, endpoint, stage : dict
        Best candidate, last accepted stage state, and serializable stage log.
    """
    endpoint = best
    stage = dict(penalty=float(penalty), iterations_attempted=0,
                 stop_reason='iteration_limit', trials=[])
    log(f'Cleanup penalty {penalty:g}, starting from {best["source"]}')
    for iteration in range(1, max_iterations + 1):
        stage['iterations_attempted'] += 1
        candidate, trials = _try_step(measurement, optimizers, endpoint, penalty,
                                      settings, iteration, log)
        stage['trials'].extend(trials)
        if candidate is None:
            stage['stop_reason'] = 'no_acceptable_step'
            break
        candidate['source']['stage'] = stage_index
        endpoint = candidate
        if candidate['rank'] < best['rank']:
            # Update the shared selection so interruption also restores the
            # best state accepted inside this stage, not just earlier stages.
            best.clear()
            best.update(candidate)
        record = trials[-1]
        if record['objective_before'] - record['objective_after'] <= (
                settings.relative_tolerance * max(record['objective_before'], 1e-30)):
            stage['stop_reason'] = 'small_objective_change'
            break
    stage['endpoint_target_met'] = endpoint['target_met']
    stage['metrics'] = endpoint['metrics']
    log(f'Penalty {penalty:g}: {stage["stop_reason"]}; {endpoint["metrics"]}')
    return best, endpoint, stage


def _validate_settings(settings):
    """Reject invalid cleanup settings before measuring or changing controls.

    Parameters
    ----------
    settings : types.SimpleNamespace
        Cleanup scales, bounds, penalty range and iteration budgets.
    """
    positive = ('bpm_scale', 'kick_scale', 'target_bpm_rms', 'max_bpm_rms',
                'max_bpm_abs', 'penalty_min', 'penalty_max', 'penalty_log_tolerance')
    if any(not np.isfinite(getattr(settings, name)) or getattr(settings, name) <= 0
           for name in positive):
        raise ValueError('Cleanup scales, bounds and penalties must be finite and positive')
    if settings.target_bpm_rms > settings.max_bpm_rms or settings.penalty_min > settings.penalty_max:
        raise ValueError('Invalid cleanup target/bound or penalty range')
    for name in ('max_penalty_trials', 'max_total_iterations', 'max_iterations', 'max_backtracks'):
        value = getattr(settings, name)
        minimum = 0 if name == 'max_backtracks' else 1
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f'Invalid cleanup {name}')
    if not np.isfinite(settings.relative_tolerance) or settings.relative_tolerance < 0:
        raise ValueError('Invalid relative objective tolerance')
