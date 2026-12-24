"""Gain scans for the IP corrections and the waist iteration loop."""
import numpy as np


def scan_gains(correction, step, *, initial, scales, total,
               gains=(1., .5, .25, .125, .0625), diagnostics=None,
               error_format=repr, **acceptance_options):
    """Retain the first acceptable trial and return its total trim and the trial log.

    Both total and step are in units of Vary.weight relative to the physical
    settings at stage entrance. The optional diagnostics function fills in
    each trial row, including failed trials where candidate is None.
    If no gain works, restore the accepted trims and return (None, trials).
    """
    measured = correction.measured
    trials = []
    retained = False
    try:
        for gain in gains:
            trial = total + gain * step
            correction.set(initial + scales * trial)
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
                return trial, trials
    finally:
        if not retained:
            correction.restore(measured.acquisition)
            correction.retain(measured)
    return None, trials


def fit_waist(correction, values, scales, *, settings, measured, fallback, report, trial_guard=None):
    """Stop on physical waist tolerances, even if preservation residuals remain."""
    if settings.max_iterations < 1:
        raise ValueError('IP max_iterations must be positive')
    u = np.zeros(len(values))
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
        # Xdeps returns physical increments. The trial loop uses normalized trims.
        step = correction.correction_direction(snapshot) / scales
        step *= min(1., 20 / max(1e-20, max(abs(step))))
        before = cost
        updated, trials = scan_gains(
            correction, step, initial=values, scales=scales, total=u,
            current_cost=cost, trial_guard=trial_guard, error_format=str)
        accepted = updated is not None
        if accepted:
            u, cost = updated, trials[-1]['objective']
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
            response = fallback(values + u * scales,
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
    return dict(u=u, metrics=metrics, objective=cost,
                stop_reason=stop_reason, target_met=bool(reached),
                accepted_steps=accepted_steps, attempts=attempt, measured=measured)
