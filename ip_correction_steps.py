"""Bounded IP correction attempts, with at most one measured-response fallback."""
import numpy as np

import ip_response_cache as ip_response


def correct_stage(evaluation, response, values, scales, target, *, settings,
                  measured, fallback, target_met, report, trial_guard=None):
    """Give each response its own iteration budget; retain the best machine.

    ``target_met`` tests physical stage tolerances. The weighted least-squares
    objective also contains preservation terms, so its minimum need not be zero.
    """
    if settings.max_iterations < 1:
        raise ValueError('IP max_iterations must be positive')
    u = np.zeros(len(values))
    waist = getattr(evaluation, 'stage', None) == 'waist'
    ridge = .03
    if waist:
        optimizer = evaluation.optimizer
        evaluation = optimizer.correction
        ridge = evaluation.knob_regularization_weight

    def evaluate_trial():
        if waist:
            snapshot = evaluation.measure()
            snapshot['residual'] = optimizer.weighted_residual(
                snapshot, knob_values=snapshot.acquisition.knob_values)
            return snapshot, snapshot.residual
        return None, evaluation.evaluate() - target

    def retained_state():
        if waist:
            evaluation.restore(snapshot.acquisition)
            return snapshot, snapshot.residual
        evaluation.set(values + u * scales)
        return evaluate_trial()

    def retain_and_assess(snapshot):
        if waist:
            evaluation.retain(snapshot)
            metrics = optimizer.compute_metrics(snapshot)
            return metrics, optimizer.goal(snapshot, metrics=metrics)
        metrics = evaluation.model.metrics(evaluation.last_twiss)
        return metrics, target_met(metrics)

    evaluation.set(values)
    snapshot, residual = evaluate_trial()
    metrics, reached = retain_and_assess(snapshot)
    attempt = response_attempt = accepted_steps = 0
    stop_reason = 'iteration_limit'
    while response_attempt < settings.max_iterations:
        if reached:
            stop_reason = 'targets_met'
            break
        if waist:
            # Xdeps returns physical increments. The trial loop uses normalized trims.
            step = evaluation.correction_direction(snapshot) / scales
        else:
            step = ip_response.solve(response, residual, u, ridge=ridge)
        step *= min(1., 20 / max(1e-20, max(abs(step))))
        before = float(residual @ residual + ridge**2*(u @ u))
        accepted = False
        guard_failures = []
        trial_errors = []
        for gain in [1., .5, .25, .125, .0625]:
            evaluation.set(values + (u + gain * step) * scales)
            try:
                candidate, trial = evaluate_trial()
                trial_twiss = candidate.twiss if waist else evaluation.last_twiss
                guard_failures = trial_guard(trial_twiss) if trial_guard else []
                if guard_failures:
                    continue
            except (ValueError, RuntimeError) as exc:
                trial_errors.append(dict(gain=gain, error=str(exc)))
                continue
            if float(trial @ trial + ridge**2*np.sum((u+gain*step)**2)) < before:
                u += gain * step
                snapshot, residual = candidate, trial
                metrics, reached = retain_and_assess(snapshot)
                accepted = True
                accepted_steps += 1
                break
        # Discard rejected trials, including their inner orbit/tune corrections.
        if not accepted:
            snapshot, residual = retained_state()
            metrics, reached = retain_and_assess(snapshot)
        report(dict(iteration=attempt, accepted=accepted,
                    objective=float(residual @ residual + ridge**2*(u @ u)), metrics=metrics,
                    target_met=bool(reached),
                    guard_failures=guard_failures,
                    trial_errors=trial_errors,
                    inner_feedback=evaluation.last_feedback))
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
            if waist:
                optimizer.set_response(response['matrix'])
            measured = True
            # The replacement must get correction attempts, even if the nominal
            # response stalled on its last allowed iteration.
            response_attempt = 0
            snapshot, residual = retained_state()
            metrics, reached = retain_and_assess(snapshot)
            continue
        if before - float(residual @ residual + ridge**2*(u @ u)) < settings.minimum_relative_improvement * max(before, 1.):
            stop_reason = 'small_improvement'
            break
    return dict(u=u, metrics=metrics, objective=float(residual @ residual + ridge**2*(u @ u)),
                stop_reason=stop_reason, target_met=bool(reached),
                accepted_steps=accepted_steps, attempts=attempt, measured=measured)
