"""IP waist correction with at most one measured-response fallback."""
import numpy as np


def fit_waist(correction, values, scales, *, settings, measured, fallback, report, trial_guard=None):
    """Stop on physical waist tolerances, even if preservation residuals remain."""
    if settings.max_iterations < 1:
        raise ValueError('IP max_iterations must be positive')
    u = np.zeros(len(values))
    optimizer = correction.optimizer

    def retain(reading):
        correction.retain(reading)
        metrics = optimizer.compute_metrics(reading)
        return metrics, optimizer.goal(reading, metrics=metrics)

    correction.set(values)
    snapshot = correction.measure()
    cost, snapshot['residual'] = correction.objective(snapshot, return_residual=True)
    metrics, reached = retain(snapshot)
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
        accepted = False
        guard_failures = []
        trial_errors = []
        for gain in [1., .5, .25, .125, .0625]:
            correction.set(values + (u + gain * step) * scales)
            try:
                candidate = correction.measure()
                accepted, info = correction.is_accepted(candidate, snapshot, current_cost=cost,
                                                        trial_guard=trial_guard, return_info=True)
                guard_failures = info['guard_failures']
            except (ValueError, RuntimeError) as exc:
                trial_errors.append(dict(gain=gain, error=str(exc)))
                continue
            if accepted:
                u += gain * step
                snapshot, cost = candidate, info['objective']
                snapshot['residual'] = info['residual']
                metrics, reached = retain(snapshot)
                accepted_steps += 1
                break
        # Discard rejected trials, including their inner orbit/tune corrections.
        if not accepted:
            correction.restore(snapshot.acquisition)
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
