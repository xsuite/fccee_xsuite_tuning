"""Gain scans for the IP corrections and the waist iteration loop."""
import numpy as np


def trim_report(line, knobs, before):
    """Record the exact physical settings of the line saved at stage exit."""
    return {name: dict(before=float(start), after=float(end))
            for name, start, end in zip(knobs, before, line.get(knobs), strict=True)}


def scan_gains(correction, dk, *, gains=(1., .5, .25, .125, .0625), diagnostics=None,
               error_format=repr, **acceptance_options):
    """Try physical knob increments from the retained reading. Return (accepted, trials).

    Diagnostics receive the trial row, physical knob values and candidate
    reading (None on error). Restore the accepted trims if no gain works.
    """
    measured = correction.measured
    knobs = measured.acquisition.knob_values
    dk = np.asarray(dk, dtype=float)
    if dk.shape != knobs.shape or not np.all(np.isfinite(dk)):
        raise ValueError('Expected one finite physical increment per knob')
    trials = []
    retained = False
    try:
        for gain in gains:
            trial = knobs + gain * dk
            correction.set(trial)
            row = dict(gain=gain)
            try:
                candidate = correction.measure()
                keep, info = correction.is_accepted(
                    candidate, measured, return_info=True, **acceptance_options)
            except (ValueError, RuntimeError) as error:
                candidate, keep = None, False
                row['error'] = error_format(error)
            else:
                row.update(info)
            if diagnostics is not None:
                diagnostics(row, trial, candidate)
            trials.append(row)
            if keep:
                correction.retain(candidate)
                retained = True
                return True, trials
    finally:
        if not retained:
            correction.restore(measured.acquisition)
            correction.retain(measured)
    return False, trials


def fit_waist(correction, values, scales, *, settings, measured, fallback, report, trial_guard=None):
    """Stop on physical waist tolerances, even if preservation residuals remain."""
    if settings.max_iterations < 1:
        raise ValueError('IP max_iterations must be positive')
    optimizer = correction.optimizer

    def check_goal(reading):
        metrics = optimizer.compute_metrics(reading)
        return metrics, optimizer.goal(reading, metrics=metrics)

    correction.set(values)
    snapshot = correction.measure()
    cost, snapshot['residual'] = correction.objective(snapshot, return_residual=True)
    correction.retain(snapshot)
    metrics, reached = check_goal(snapshot)
    attempt = response_attempt = accepted_steps = 0
    stop_reason = 'iteration_limit'
    while response_attempt < settings.max_iterations:
        if reached:
            stop_reason = 'targets_met'
            break
        dk = correction.correction_direction(snapshot)
        # Limit the largest change to 20 Vary weights, preserving the direction.
        peak = np.max(np.abs(dk / scales))
        if peak > 20.:
            dk = dk * (20. / peak)
        before = cost
        accepted, trials = scan_gains(
            correction, dk, current_cost=cost, trial_guard=trial_guard, error_format=str)
        if accepted:
            cost = trials[-1]['objective']
            snapshot = correction.measured
            snapshot['residual'] = trials[-1]['residual']
            metrics, reached = check_goal(snapshot)
            accepted_steps += 1
        trial_errors = [row for row in trials if 'error' in row]
        guard_failures = next((row['guard_failures'] for row in reversed(trials)
                               if 'guard_failures' in row), [])
        report(dict(iteration=attempt, accepted=accepted,
                    objective=cost, metrics=metrics,
                    target_met=bool(reached),
                    guard_failures=guard_failures,
                    trial_errors=trial_errors,
                    inner_feedback=correction.last_feedback))
        attempt += 1
        response_attempt += 1
        if reached:
            stop_reason = 'targets_met'
            break
        if not accepted:
            if measured or not settings.allow_measured_fallback:
                stop_reason = 'stalled'
                break
            response = fallback(snapshot.acquisition.knob_values.copy(),
                                'Nominal response stalled before physical targets were met')
            optimizer.set_response(response['matrix'])
            measured = True
            # The replacement must get correction attempts, even if the nominal
            # response stalled on its last allowed iteration.
            response_attempt = 0
            correction.restore(snapshot.acquisition)
            continue
        if before - cost < settings.minimum_relative_improvement * max(before, 1.):
            stop_reason = 'small_improvement'
            break
    u = (snapshot.acquisition.knob_values - values) / scales
    return dict(u=u, metrics=metrics, objective=cost,
                stop_reason=stop_reason, target_met=bool(reached),
                accepted_steps=accepted_steps, attempts=attempt, measured=measured)
