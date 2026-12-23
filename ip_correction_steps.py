"""Bounded IP correction attempts, with at most one measured-response fallback."""
import numpy as np

import ip_response_cache as ip_response
from corr_waist import build_waist_corr_optimizer, waist_fit_rows


def waist_response(response, blocks):
    """Return standalone factors for diagnostics. The optimizer factors its own response."""
    matrix = waist_fit_rows(response['matrix'], blocks)
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    return dict(matrix=matrix, U=u, s=s, Vh=vh)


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
        optimizer = build_waist_corr_optimizer(
            evaluation, response, scales, target, settings=settings, target_met=target_met)
        evaluation.optimizer = optimizer

    def evaluate_trial():
        if waist:
            snapshot = optimizer.measurement.run()
            return snapshot, snapshot.residual
        return None, evaluation.evaluate() - target

    def retained_state():
        evaluation.set(values + u * scales)
        return evaluate_trial()

    def assess(snapshot):
        if waist:
            metrics = optimizer.compute_metrics(snapshot)
            return metrics, optimizer.goal(snapshot, metrics=metrics)
        metrics = evaluation.model.metrics(evaluation.last_twiss)
        return metrics, target_met(metrics)

    snapshot, residual = retained_state()
    metrics, reached = assess(snapshot)
    attempt = response_attempt = accepted_steps = 0
    stop_reason = 'iteration_limit'
    while response_attempt < settings.max_iterations:
        if reached:
            stop_reason = 'targets_met'
            break
        if waist:
            # Xdeps returns physical increments. The trial loop uses normalized trims.
            direction = optimizer.correction_direction(snapshot,
                knob_regularization_weight=ridge, knob_regularization_target=values)
            step = direction / scales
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
                guard_failures = trial_guard(evaluation.last_twiss) if trial_guard else []
                if guard_failures:
                    continue
            except (ValueError, RuntimeError) as exc:
                trial_errors.append(dict(gain=gain, error=str(exc)))
                continue
            if float(trial @ trial + ridge**2*np.sum((u+gain*step)**2)) < before:
                u += gain * step
                snapshot, residual = candidate, trial
                metrics, reached = assess(snapshot)
                accepted = True
                accepted_steps += 1
                break
        # Discard rejected trials, including their inner orbit/tune corrections.
        if not accepted:
            snapshot, residual = retained_state()
            metrics, reached = assess(snapshot)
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
                optimizer.set_response(optimizer.measurement.physical_response(response, scales))
            measured = True
            # The replacement must get correction attempts, even if the nominal
            # response stalled on its last allowed iteration.
            response_attempt = 0
            snapshot, residual = retained_state()
            metrics, reached = assess(snapshot)
            continue
        if before - float(residual @ residual + ridge**2*(u @ u)) < settings.minimum_relative_improvement * max(before, 1.):
            stop_reason = 'small_improvement'
            break
    return dict(u=u, metrics=metrics, objective=float(residual @ residual + ridge**2*(u @ u)),
                stop_reason=stop_reason, target_met=bool(reached),
                accepted_steps=accepted_steps, attempts=attempt, measured=measured)
