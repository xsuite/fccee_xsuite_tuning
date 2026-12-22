"""Bounded IP correction attempts, with at most one measured-response fallback."""
import numpy as np

import ip_response_cache as ip_response


def waist_fit_rows(data, blocks):
    """Project normalized waist residuals or response columns onto the same fit rows."""
    rows = {}
    scales = {}
    start = 0
    for block in blocks:
        end = start + block['length']
        rows[block['name']] = data[start:end]
        scales[block['name']] = block['scale']
        start = end
    if start != len(data):
        raise ValueError('Waist response layout does not match the data')

    # Keep the original RMS phase weight. At the ring boundary the advance
    # is mu(first) + Q - mu(last), with Q normalized separately in the cache.
    for plane, key in enumerate(('bpm_mux', 'bpm_muy')):
        mu = rows[key]
        tune = rows['tunes'][plane] * (scales['tunes'] / scales[key])
        rows[key] = np.diff(mu, axis=0, append=mu[:1] + tune)
    del rows['bpm_log_betx'], rows['bpm_log_bety']
    return np.concatenate(list(rows.values()), axis=0)


def waist_response(response, blocks):
    """Factor the projected matrix without modifying the shared raw cache."""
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
    if waist:
        blocks = evaluation.spec['blocks']
        response = waist_response(response, blocks)

    def evaluate_residual():
        residual = evaluation.evaluate() - target
        return waist_fit_rows(residual, blocks) if waist else residual

    def current_metrics():
        tw = evaluation.last_twiss
        metrics = evaluation.model.metrics(tw)
        if waist:
            obs = evaluation.model.obs
            base = evaluation.feedback.base
            metrics['bpm_beta_change_rms'] = {
                k: float(np.sqrt(np.mean((tw[k][obs] / base[k][obs] - 1.)**2)))
                for k in ('betx', 'bety')}
        return metrics

    def retained_state():
        evaluation.set(values + u * scales)
        return evaluate_residual(), current_metrics()

    residual, metrics = retained_state()
    attempt = response_attempt = accepted_steps = 0
    stop_reason = 'iteration_limit'
    while response_attempt < settings.max_iterations:
        if target_met(metrics):
            stop_reason = 'targets_met'
            break
        step = ip_response.solve(response, residual, u)
        step *= min(1., 20 / max(1e-20, max(abs(step))))
        before = float(residual @ residual + .03**2*(u @ u))
        accepted = False
        guard_failures = []
        trial_errors = []
        for gain in [1., .5, .25, .125, .0625]:
            evaluation.set(values + (u + gain * step) * scales)
            try:
                trial = evaluate_residual()
                guard_failures = trial_guard(evaluation.last_twiss) if trial_guard else []
                if guard_failures:
                    continue
            except (ValueError, RuntimeError) as exc:
                trial_errors.append(dict(gain=gain, error=str(exc)))
                continue
            if float(trial @ trial + .03**2*np.sum((u+gain*step)**2)) < before:
                u += gain * step
                residual = trial
                metrics = current_metrics()
                accepted = True
                accepted_steps += 1
                break
        # Discard rejected trials, including their inner orbit/tune corrections.
        if not accepted:
            residual, metrics = retained_state()
        report(dict(iteration=attempt, accepted=accepted,
                    objective=float(residual @ residual + .03**2*(u @ u)), metrics=metrics,
                    target_met=bool(target_met(metrics)),
                    guard_failures=guard_failures,
                    trial_errors=trial_errors,
                    inner_feedback=evaluation.last_feedback))
        attempt += 1
        response_attempt += 1
        if target_met(metrics):
            stop_reason = 'targets_met'
            break
        if not accepted:
            if measured or not settings.allow_measured_fallback:
                stop_reason = 'stalled'
                break
            response = fallback(values + u * scales,
                                'Nominal response stalled before physical targets were met')
            if waist:
                response = waist_response(response, blocks)
            measured = True
            # The replacement must get correction attempts, even if the nominal
            # response stalled on its last allowed iteration.
            response_attempt = 0
            residual, metrics = retained_state()
            continue
        if before - float(residual @ residual + .03**2*(u @ u)) < settings.minimum_relative_improvement * max(before, 1.):
            stop_reason = 'small_improvement'
            break
    return dict(u=u, metrics=metrics, objective=float(residual @ residual + .03**2*(u @ u)),
                stop_reason=stop_reason, target_met=bool(target_met(metrics)),
                accepted_steps=accepted_steps, attempts=attempt, measured=measured)
