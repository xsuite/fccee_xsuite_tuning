"""IP trim reporting and the waist iteration loop."""


def trim_report(line, knobs, before):
    """Record the exact physical settings of the line saved at stage exit."""
    return {name: dict(before=float(start), after=float(end))
            for name, start, end in zip(knobs, before, line.get(knobs), strict=True)}


def fit_waist(correction, values, scales, *, settings, measured, fallback, report, trial_guard=None):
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
        guard_failures = next((row['guard_failures'] for row in reversed(trials)
                               if 'guard_failures' in row), [])
        report(dict(iteration=attempts, accepted=accepted, objective=cost, metrics=metrics,
                    target_met=bool(reached), guard_failures=guard_failures,
                    trial_errors=[row for row in trials if 'error' in row],
                    inner_feedback=correction.last_feedback))
        attempts += 1
        if reached:
            return 'targets_met'
        if accepted and before - cost < settings.minimum_relative_improvement * max(before, 1.):
            return 'small_improvement'

    def run():
        return correction.correct(max_iterations=settings.max_iterations, on_step=finish_step,
            prepare_scan=lambda dk: dict(current_cost=cost, trial_guard=trial_guard))

    stop_reason = run()
    if stop_reason == 'stalled' and not measured and settings.allow_measured_fallback:
        response = fallback(correction.retained_knobs.copy(),
                            'Nominal response stalled before physical targets were met')
        optimizer.set_response(response['matrix'])
        measured = True
        correction.restore()
        # The measured response gets its own full iteration budget.
        stop_reason = run()
    return dict(u=(correction.retained_knobs - values) / scales,
                metrics=optimizer.compute_metrics(correction.measured), objective=cost,
                stop_reason=stop_reason, target_met=stop_reason == 'targets_met',
                accepted_steps=accepted_steps, attempts=attempts, measured=measured)
