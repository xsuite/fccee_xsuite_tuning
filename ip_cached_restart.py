"""One bounded cached IP restart, with fixed guards and transactional acceptance."""
from dataclasses import replace
from copy import copy
from pathlib import Path

import numpy as np
import xtrack as xt

from ip_correction_steps import correct_stage


def preservation_failures(model, baseline, tw, settings):
    """Compare to the original on-momentum stage entrance, never the restart."""
    obs = model.obs
    rms = lambda value: float(np.sqrt(np.mean(np.asarray(value)**2)))
    checks = []
    for plane in 'xy':
        checks.extend([
            (f'{plane} orbit RMS change', rms(tw[plane][obs]-baseline[plane][obs]),
             settings.restart_orbit_change_rms_m),
            (f'beta {plane} RMS change', rms(tw['bet'+plane][obs]/baseline['bet'+plane][obs]-1),
             settings.restart_beta_change_rms),
            (f'{plane} phase-advance RMS change',
             rms(np.diff(tw['mu'+plane][obs])-np.diff(baseline['mu'+plane][obs])),
             settings.restart_phase_change_rms),
            (f'Q{plane} change', abs(getattr(tw,'q'+plane)-getattr(baseline,'q'+plane)),
             settings.restart_tune_change),
        ])
    checks.append(('Dx RMS change', rms(tw.dx[obs]-baseline.dx[obs]), settings.restart_dx_change_rms_m))
    # Do not sacrifice the waist or global coupling to improve the IP RDTs.
    metrics = model.metrics(tw)
    checks.extend((key, metrics[key], limit) for key, limit in [
        ('max_ip_alpha', settings.waist_alpha_tolerance),
        ('max_ip_beta_relative_error', settings.waist_beta_relative_tolerance),
        ('c_minus', settings.c_minus_tolerance)])
    return [f'{name}={value:.6g} exceeds {limit:.6g}' for name,value,limit in checks
            if not np.isfinite(value) or value > limit*(1+1e-7)]


def reload_twiss(path, model):
    line = xt.load(path, with_progress=False)
    line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    line.configure_radiation(model='mean')
    return line.twiss(**model.kw)


def restart_stage(evaluation, response, values, scales, previous, *, baseline,
                  settings, output, report):
    """Reset regularization/soft targets once; retain only a reloaded passing fit.

    Inner feedback restarts at the retained candidate. Hard acceptance guards
    still use the original baseline. Both successful and rejected recovery
    trials count towards the fixed additional budget.
    A failed recovery restores every skew, orbit and tune knob exactly.
    """
    if settings.restart_max_iterations < 1:
        raise ValueError('restart_max_iterations must be positive')
    model = evaluation.model
    knobs = evaluation.knobs
    names = list(dict.fromkeys(knobs + evaluation.feedback.names))
    saved = np.array(model.line.get(names), float)
    saved_twiss, saved_feedback = evaluation.last_twiss, evaluation.last_feedback
    original_feedback = evaluation.feedback
    # Reproduce a standalone restart, including its inner feedback. The hard
    # guard below remains tied to the original stage entrance throughout.
    evaluation.feedback = copy(original_feedback)
    evaluation.feedback.base = saved_twiss
    evaluation.feedback.original = np.array(model.line.get(original_feedback.names), float)
    current = np.array(model.line.get(knobs), float)
    target = model.target(saved_twiss, 'coupling_dispersion')
    guard = lambda tw: preservation_failures(model, baseline, tw, settings)
    recovery = dict(attempted=True, retained=False, baseline='original stage entrance',
                    max_iterations=settings.restart_max_iterations,
                    standard_stop_reason=previous['stop_reason'])
    attempt_offset = previous['attempts']
    def publish(item):
        report(dict(item, iteration=item['iteration']+attempt_offset,
                    fit_method='cached_restart'))
    def forbidden(*args):
        raise RuntimeError('Cached restart cannot measure a response')
    result = None
    try:
        result = correct_stage(evaluation, response, current, scales, target,
            settings=replace(settings, max_iterations=settings.restart_max_iterations,
                             allow_measured_fallback=False),
            measured=False, fallback=forbidden,
            target_met=lambda metrics: not settings.acceptance_failures(metrics),
            report=publish, trial_guard=guard)
        recovery.update(stop_reason=result['stop_reason'], attempts=result['attempts'],
                        accepted_steps=result['accepted_steps'])
        candidate = Path(output)/'cached_restart_candidate.json.gz'
        model.line.to_json(candidate)
        reloaded = reload_twiss(candidate, model)
        metrics = model.metrics(reloaded)
        failures = settings.acceptance_failures(metrics) + guard(reloaded)
        recovery.update(reload_checked=True, acceptance_failures=failures, metrics=metrics)
        if not failures:
            recovery['retained'] = True
            return dict(result, u=(current-values)/scales + result['u'], metrics=metrics,
                        target_met=True, stop_reason='targets_met_after_cached_restart',
                        attempts=attempt_offset+result['attempts'],
                        accepted_steps=previous['accepted_steps']+result['accepted_steps'],
                        fit_method='cached_restart', recovery=recovery)
    except (ValueError, RuntimeError) as exc:
        recovery.update(error=str(exc), stop_reason='restart_failed')
    finally:
        if not recovery['retained']:
            model.line.set(names, saved)
            evaluation.feedback = original_feedback
            evaluation.last_twiss, evaluation.last_feedback = saved_twiss, saved_feedback
    return dict(previous, attempts=attempt_offset+(result['attempts'] if result else 0),
                fit_method='cached_restart', recovery=recovery)
