"""Atomic coupling/orbit/readiness polishing at fixed optics."""

import numpy as np

from corr_orbit import cleanup_closed_orbit
from corr_phase import phase_dispersion_goal, phase_improvement_margin
from correction_from_threading import (
    coupling_solve_twiss, guarded_step)


def polishing_orbit_endpoint(correction, orbit, tw, event, penalty):
    """Use the regularized solver endpoint, with no 50-um state-selection gate."""
    policy = correction.commissioning_readiness
    tw, stages = cleanup_closed_orbit(correction.line, orbit, [penalty],
        initial_twiss=tw, max_iterations=15, max_bpm_rms=policy.orbit_rms,
        max_bpm_abs=policy.orbit_peak, log=correction.log)
    event['orbit_cleanup'] = stages
    tw = correction.twiss(co_guess=tw.particle_on_co, chrom=False)
    metrics = {o.plane: o.metrics(tw) for o in orbit}
    event['orbit_after_cleanup'] = metrics
    if any(not np.isfinite(m[k]) for m in metrics.values()
           for k in ('bpm_rms', 'bpm_max')) or any(
            m['bpm_rms'] > policy.orbit_rms or m['bpm_max'] > policy.orbit_peak
            for m in metrics.values()):
        event['rejection'] = 'orbit_endpoint_not_ready'
        return None
    return tw


def recover_polishing_trial(correction, orbit, tw, event, *, max_iterations=10,
                            orbit_penalty=100.):
    """Restore orbit/normal optics; allow transient coupling/Dy failures.

    Those two quantities are addressed by subsequent outer skew steps. A working
    state is not eligible for retention until every original criterion passes.
    """
    opts = correction.optimizers
    policy = correction.commissioning_readiness
    event['recovery'] = []

    def optics_recovery(trial, detail):
        trial = polishing_orbit_endpoint(correction, orbit, trial, detail, orbit_penalty)
        if trial is not None and not opts.tunes.goal(trial):
            trial, _ = guarded_step(correction, opts.tunes, trial)
        return trial

    for iteration in range(max_iterations):
        before = {k: float(correction.line[k]) for k in correction.correction_knobs}
        step = dict(iteration=iteration + 1)
        event['recovery'].append(step)
        tw = polishing_orbit_endpoint(correction, orbit, tw, step, orbit_penalty)
        if tw is None:
            event['rejection'] = 'orbit_recovery_not_ready'
            return None
        step['c_minus_after_orbit'] = abs(float(tw.c_minus))
        if not opts.optics.goal(tw):
            tw, _ = guarded_step(correction, opts.optics, tw,
                extra_knobs=correction.correction_knobs,
                recover_trial=optics_recovery, recover_before_objective=True,
                improvement_margin=lambda baseline, trial: phase_improvement_margin(
                    opts.optics, baseline, trial))
        if (not opts.tunes.goal(tw)
                and phase_dispersion_goal(opts.optics, tw, require_max=False)):
            tw, _ = guarded_step(correction, opts.tunes, tw)
        on_momentum = policy.goals(correction, tw, chrom=False)
        if all(on_momentum.values()):
            tw = correction.twiss(co_guess=tw.particle_on_co, chrom=True)
            if not opts.chromaticity.goal(tw):
                tw, _ = guarded_step(correction, opts.chromaticity, tw, chrom=True)
            step['goals'] = policy.goals(correction, tw)
        else:
            step['goals'] = on_momentum
        # Coupling/Dy may temporarily fail while the working sequence recovers.
        # Chromaticity is deferred until the original on-momentum gate passes.
        if all(v for k, v in step['goals'].items()
               if k not in ('coupling_c_minus', 'vertical_dispersion')):
            correction.last_accepted_twiss = tw
            return tw
        if all(correction.line[k] == v for k, v in before.items()):
            event['rejection'] = 'readiness_recovery_stalled'
            return None
    event['rejection'] = 'readiness_recovery_iteration_limit'
    return None


def polish_coupling_after_recovery(correction, orbit_corrections, *,
                                  max_iterations=40, log=print,
                                  recovery_iterations=10, min_step=1/256):
    """Judge whole recovered trials by |C-|, retaining the best usable machine.

    Reuse the existing RDT/Dy response and tune-denominator rescaling to propose
    skew steps. Every trial restores all controls, cleans orbit and remeasures,
    then restores orbit/optics/tunes before comparing |C-|. Coupling/Dy may
    temporarily fail readiness; only fully usable states are retained.
    Never rewind measurement noise, change errors, or rebuild a response here.
    """
    if max_iterations < 1 or recovery_iterations < 1 or not 0 < min_step <= 1:
        raise ValueError('Invalid polishing budgets')
    target = 3e-4
    metadata = correction.line.metadata
    orbit_penalty = metadata.get('orbit_recovery_penalty')
    if orbit_penalty is None:
        orbit_penalty = metadata.get('orbit_cleanup', {}).get('selected_state', {}).get('penalty')
    if orbit_penalty is None:
        orbit_penalty = 1e-3
    policy = correction.commissioning_readiness
    tw = correction.last_accepted_twiss
    if 'dqx' not in tw or 'dqy' not in tw:
        tw = correction.twiss(co_guess=tw.particle_on_co, chrom=True)
    if not all(policy.goals(correction, tw).values()):
        raise ValueError('Polishing input does not meet normal readiness')
    correction.last_accepted_twiss = tw
    best = correction.snapshot()
    before_c = best_c = abs(float(tw.c_minus))
    candidates, initial_cleanup = [], {}
    selected = iteration = 0
    reason = 'iteration_limit'
    interrupted = True

    def retain(candidate, index):
        nonlocal best, best_c, selected
        value = abs(float(candidate.c_minus))
        usable = ('dqx' in candidate and 'dqy' in candidate
                  and all(policy.goals(correction, candidate).values()))
        if usable and value < best_c:
            correction.last_accepted_twiss = candidate
            best, best_c, selected = correction.snapshot(), value, index

    try:
        if best_c < target:
            reason = 'target_met_on_entry'
        else:
            tw = recover_polishing_trial(correction, orbit_corrections, tw,
                initial_cleanup, max_iterations=recovery_iterations, orbit_penalty=orbit_penalty)
            if tw is None:
                reason = 'initial_cleanup_not_ready'
            else:
                initial_cleanup['c_minus'] = abs(float(tw.c_minus))
                retain(tw, 0)
                for iteration in range(1, max_iterations + 1):
                    if best_c < target:
                        reason = 'target_met'
                        break
                    correction.last_accepted_twiss = tw
                    baseline = correction.snapshot()
                    baseline_c = abs(float(tw.c_minus))
                    opt = correction.optimizers.coupling
                    event = dict(iteration=iteration, accepted=False,
                                 c_minus_before=baseline_c, trials=[])
                    candidates.append(event)
                    try:
                        solve = coupling_solve_twiss(correction.reference, tw,
                            response_reference=getattr(opt, 'response_reference', correction.reference))
                        opt.run_lstsq(action_results=[solve], step_scale=opt.step_scale)
                        direction = {v.name: float(v.get_value()) - baseline.knob_values[v.name]
                                     for v in opt.vary}
                        step = 1.
                        while step >= min_step:
                            correction.restore(baseline)
                            correction.line.set({k: baseline.knob_values[k] + step * value
                                                 for k, value in direction.items()})
                            trial_event = dict(scale=step * opt.step_scale, accepted=False)
                            event['trials'].append(trial_event)
                            try:
                                trial = correction.twiss(co_guess=tw.particle_on_co, chrom=False)
                                trial_event['c_minus_before_recovery'] = abs(float(trial.c_minus))
                                trial = recover_polishing_trial(correction, orbit_corrections,
                                    trial, trial_event, max_iterations=recovery_iterations,
                                    orbit_penalty=orbit_penalty)
                                if trial is not None:
                                    value = abs(float(trial.c_minus))
                                    trial_event['c_minus_after_recovery'] = value
                                    if np.isfinite(value) and value < baseline_c:
                                        event['accepted'] = trial_event['accepted'] = True
                                        tw = trial
                                        correction.last_accepted_twiss = tw
                                        retain(tw, iteration)
                                        log(f'Atomic polish {iteration}: scale {step * opt.step_scale:g}; '
                                            f'|C-| {baseline_c:.6g} -> {value:.6g}')
                                        break
                                    trial_event['rejection'] = 'c_minus_did_not_improve'
                            except correction.correction_errors as err:
                                trial_event['rejection'] = f'{type(err).__name__}: {err}'
                            log(f'Atomic polish {iteration}: rejected scale {step * opt.step_scale:g}; '
                                f'{trial_event.get("rejection")}')
                            step /= 2
                    finally:
                        if not event['accepted']:
                            correction.restore(baseline)
                    if not event['accepted']:
                        reason = 'no_improving_recovered_coupling_step'
                        break
                    if best_c < target:
                        reason = 'target_met'
                        break
        interrupted = False
    finally:
        correction.restore(best)
        correction.fixed_strength_iterations = iteration
        correction.polishing_report = dict(
            method='coupling_with_consistent_orbit_endpoint', orbit_penalty=orbit_penalty,
            status='interrupted' if interrupted else 'complete' if best_c < target else 'incomplete',
            target_met=best_c < target, c_minus_target=target,
            before_c_minus=before_c, after_c_minus=best_c,
            retained_readiness=policy.goals(correction, correction.last_accepted_twiss),
            selected_iteration=selected, iterations=iteration, max_iterations=max_iterations,
            recovery_iterations=recovery_iterations, min_step=min_step,
            stop_reason='interrupted' if interrupted else reason,
            initial_cleanup=initial_cleanup, candidates=candidates)
        log('Atomic polishing:', correction.polishing_report['status'],
            f'|C-| {before_c:.6g} -> {best_c:.6g}')
    return best_c < target
