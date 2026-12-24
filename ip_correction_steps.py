"""IP trim reporting and the waist iteration loop."""


def trim_report(line, knobs, before):
    """Record the exact physical settings of the line saved at stage exit."""
    return {name: dict(before=float(start), after=float(end))
            for name, start, end in zip(knobs, before, line.get(knobs), strict=True)}


def fit_waist(correction, values, *, settings, report):
    """Stop on physical waist tolerances, even if preservation residuals remain."""
    if settings.max_iterations < 1:
        raise ValueError('IP max_iterations must be positive')
    optimizer = correction.optimizer

    correction.set(values)
    snapshot = correction.measure()
    cost, snapshot['residual'] = correction.objective(snapshot, return_residual=True)
    correction.retain(snapshot)
    attempts = accepted_steps = 0

    def finish_step(index, accepted, trials, solver):
        nonlocal cost, attempts, accepted_steps
        before = cost
        if accepted:
            accepted_steps += 1
            cost = trials[-1]['objective']
            correction.measured['residual'] = trials[-1]['residual']
        metrics = optimizer.compute_metrics(correction.measured)
        reached = optimizer.goal(correction.measured, metrics=metrics)
        report(dict(iteration=attempts, accepted=accepted, objective=cost, metrics=metrics,
                    target_met=bool(reached),
                    trial_errors=[row for row in trials if 'error' in row],
                    inner_feedback=correction.last_feedback))
        attempts += 1
        if reached:
            return 'targets_met'
        if accepted and before - cost < settings.minimum_relative_improvement * max(before, 1.):
            return 'small_improvement'

    stop_reason = correction.correct(max_iterations=settings.max_iterations, on_step=finish_step,
                                     prepare_scan=lambda dk: dict(current_cost=cost))
    return dict(metrics=optimizer.compute_metrics(correction.measured), objective=cost,
                stop_reason=stop_reason, target_met=stop_reason == 'targets_met',
                accepted_steps=accepted_steps, attempts=attempts)
