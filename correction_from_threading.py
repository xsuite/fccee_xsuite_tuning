"""Experimental fixed-strength correction with the ingredients used by 002."""

import numpy as np

from corr_orbit import RegularizedOrbitCorrection, cleanup_closed_orbit, clean_initial_orbit


def guarded_step(correction, optimizer, tw, *, chrom=False, step_scale=1.,
                 min_step=1 / 256, allow_reverse=False, solve_twiss=None,
                 extra_knobs=(), recover_trial=None, trial_history=None,
                 improvement_margin=None, recover_before_objective=False):
    """Apply one cached-response step with stable Twiss and objective decrease.

    recover_trial(trial, event), if supplied, may adjust extra_knobs and return
    a recovered Twiss or None to reject. Acceptance rechecks the objective on
    that final state. Every trial starts from the complete baseline; rejected
    or interrupted trials restore the optimizer and extra knobs together.
    improvement_margin(before_twiss, trial_twiss) can require an objective
    decrease beyond measurement uncertainty, before and after recovery.
    With recover_before_objective=True, evaluate acceptance only after recovery;
    a temporary tune error must not veto an optics/orbit/tune composite trial.
    """
    line = correction.line
    baseline = {v.name: float(v.get_value()) for v in optimizer.vary}
    baseline.update({name: float(line[name]) for name in extra_knobs})
    before = optimizer.target_status(ret=True, action_results=[tw]).penalty**2
    accepted = False
    try:
        optimizer.run_lstsq(action_results=[tw if solve_twiss is None else solve_twiss],
                            step_scale=step_scale)
        direction = {name: float(line[name]) - value for name, value in baseline.items()}
        for sign in ([1., -1.] if allow_reverse else [1.]):
            step = 1.
            while step >= min_step:
                event = dict(scale=float(sign * step * step_scale), accepted=False)
                line.set({name: value + sign * step * direction[name]
                          for name, value in baseline.items()})
                try:
                    trial = correction.twiss(co_guess=tw.particle_on_co, chrom=chrom)
                    if recover_before_objective and recover_trial is not None:
                        trial = recover_trial(trial, event)
                    after = (optimizer.target_status(ret=True, action_results=[trial]).penalty**2
                             if trial is not None else np.inf)
                    event.update(objective_before=float(before), objective_after=float(after))
                    margin = (float(improvement_margin(tw, trial))
                              if improvement_margin is not None and trial is not None else 0.)
                    event['required_improvement'] = margin
                    if recover_before_objective:
                        event['objective_after_recovery'] = float(after) if np.isfinite(after) else None
                        event['required_improvement_after_recovery'] = margin
                    if (not recover_before_objective and np.isfinite(after) and np.isfinite(margin)
                            and before - after > margin and recover_trial is not None):
                        trial = recover_trial(trial, event)
                        after = (optimizer.target_status(ret=True, action_results=[trial]).penalty**2
                                 if trial is not None else np.inf)
                        event['objective_after_recovery'] = float(after) if np.isfinite(after) else None
                        if trial is not None and improvement_margin is not None:
                            margin = float(improvement_margin(tw, trial))
                            event['required_improvement_after_recovery'] = margin
                    if np.isfinite(after) and np.isfinite(margin) and before - after > margin:
                        accepted = True
                        event['accepted'] = True
                        correction.last_accepted_twiss = trial
                        correction.log(f'{optimizer.name}: accepted scale {sign * step * step_scale:g}')
                        return trial, True
                    event.setdefault('rejection', 'insignificant_objective_improvement'
                                     if improvement_margin is not None
                                     else 'objective_did_not_improve')
                except correction.correction_errors as err:
                    event['rejection'] = f'{type(err).__name__}: {err}'
                finally:
                    if trial_history is not None:
                        trial_history.append(event)
                step /= 2
    finally:
        if not accepted:
            line.set(baseline)
            correction.last_accepted_twiss = tw
    correction.log(f'{optimizer.name}: no improving stable step')
    return tw, False


def coupling_solve_twiss(reference, tw, *, response_reference=None):
    """Rescale coupling residuals for the current resonance denominators.

    The nominal RDT response contains 1/(1-exp(2*pi*i*(Qx +/- Qy))).
    Account for tune shifts by transforming the residual supplied to its fixed
    SVD. This remains an approximation: acceptance uses the unmodified Twiss.
    """
    out = tw._copy()
    response_reference = reference if response_reference is None else response_reference
    for field, sign in [('f1001', -1), ('f1010', 1)]:
        nominal = 1 - np.exp(2j * np.pi * (response_reference.qx + sign * response_reference.qy))
        current = 1 - np.exp(2j * np.pi * (tw.qx + sign * tw.qy))
        # _copy shares column arrays; replace the column rather than assigning
        # through Table.__setitem__, which would mutate the measured Twiss.
        out._data[field] = reference[field] + (tw[field] - reference[field]) * current / nominal
    return out


def recover_trial_orbit(correction, orbit_corrections, trial, event):
    """Shared BPM-triggered recovery, with no separate tune guard."""
    metrics = {c.plane: c.metrics(trial) for c in orbit_corrections}
    event['orbit_before_recovery'] = metrics
    finite = all(np.isfinite(m[k]) for m in metrics.values()
                 for k in ('bpm_rms', 'bpm_max'))
    if not finite:
        event['rejection'] = 'nonfinite_bpm_readings'
        return None
    triggered = any(m['bpm_rms'] > 50e-6 or m['bpm_max'] > 2e-3
                    for m in metrics.values())
    event['orbit_cleanup_triggered'] = triggered
    if not triggered:
        return trial
    metadata = correction.line.metadata
    preferred = metadata.get('orbit_recovery_penalty')
    if preferred is None:
        previous = metadata.get('orbit_cleanup', {})
        if previous.get('target_met'):
            preferred = previous.get('selected_state', {}).get('penalty')
    recovered, report = clean_initial_orbit(
        correction.line, orbit_corrections, initial_twiss=trial,
        preferred_penalty=preferred,
        log=correction.log)
    event['orbit_cleanup'] = report
    if report['target_met']:
        selected = report['selected_state']['penalty']
        if selected is not None:
            # A search hint only: subsequent trials must remeasure their BPMs.
            # Keep it across response rebuilds and checkpoint reloads.
            metadata['orbit_recovery_penalty'] = selected
    if not report['ready_for_optics']:
        event['rejection'] = 'orbit_recovery_not_ready'
        return None
    return recovered


def guarded_coupling_step(correction, tw, orbit_corrections):
    """Accept coupling plus any required orbit recovery as one operation.

    Readings above 50 um RMS/plane or 2 mm peak trigger the reviewed adaptive
    cleanup. Recovery may miss 50 um but must meet 100 um RMS/plane and 2 mm
    peak. No tune guard is imposed here. All responses/SVDs are reused.
    """
    optimizer = correction.optimizers.coupling
    history = []

    solve = coupling_solve_twiss(correction.reference, tw,
        response_reference=getattr(optimizer, 'response_reference', correction.reference))
    result, changed = guarded_step(
        correction, optimizer, tw, chrom=False, step_scale=optimizer.step_scale,
        solve_twiss=solve, extra_knobs=[k for c in orbit_corrections for k in c.knobs],
        recover_trial=lambda trial, event: recover_trial_orbit(
            correction, orbit_corrections, trial, event), trial_history=history)
    if not hasattr(correction, 'coupling_step_history'):
        correction.coupling_step_history = []
    correction.coupling_step_history.append(dict(accepted=changed, trials=history))
    return result, changed


def guarded_optics_step(correction, tw, orbit_corrections):
    """Accept phase fit, conditional orbit cleanup and tune restoration together.

    The provisional tune step uses the existing clean-model response without
    the standalone phase/Dx gate. Only the final combined objective is tested;
    all quadrupole, orbit and tune trims roll back on rejection/interruption.
    """
    from corr_phase import phase_improvement_margin

    optimizer = correction.optimizers.optics
    if optimizer.goal(tw):
        return tw, False
    history = []
    result, changed = guarded_step(
        correction, optimizer, tw, chrom=False,
        extra_knobs=([k for c in orbit_corrections for k in c.knobs]
                     + [v.name for v in correction.optimizers.tunes.vary]),
        recover_trial=lambda trial, event: recover_optics_trial(
            correction, orbit_corrections, trial, event),
        recover_before_objective=True,
        improvement_margin=lambda baseline, trial: phase_improvement_margin(
            optimizer, baseline, trial), trial_history=history)
    if not hasattr(correction, 'optics_step_history'):
        correction.optics_step_history = []
    correction.optics_step_history.append(dict(accepted=changed, trials=history))
    return result, changed


def recover_optics_trial(correction, orbit_corrections, trial, event):
    """Recover orbit, restore tunes once, then check the final BPM bounds."""
    trial = recover_trial_orbit(correction, orbit_corrections, trial, event)
    if trial is None:
        return None
    tunes = correction.optimizers.tunes
    event['tune_correction_attempted'] = not tunes.goal(trial)
    if event['tune_correction_attempted']:
        history = []
        trial, changed = guarded_step(correction, tunes, trial, chrom=False,
                                      trial_history=history)
        event.update(tune_correction_accepted=changed, tune_trials=history)
    metrics = {c.plane: c.metrics(trial) for c in orbit_corrections}
    event['orbit_after_tunes'] = metrics
    if any(not np.isfinite(m[k]) for m in metrics.values() for k in ('bpm_rms', 'bpm_max')):
        event['rejection'] = 'nonfinite_bpm_readings_after_tunes'
        return None
    if any(m['bpm_rms'] > 100e-6 or m['bpm_max'] > 2e-3 for m in metrics.values()):
        event['rejection'] = 'orbit_bounds_after_tunes'
        return None
    return trial


def correct_phase_optics(correction, orbit_corrections, *, max_iterations=40):
    """Run only the nominal-response phase/Dx/tune fit, stopping on goal or stall.

    This stage entry point allows validation before later interleaved correction,
    separate tune fitting, chromaticity correction or beta squeezing.
    """
    optimizer = correction.optimizers.optics
    tw = correction.last_accepted_twiss
    before = optimizer.compute_metrics(tw)
    history = []
    reason = 'iteration_limit'
    for iteration in range(max_iterations):
        if optimizer.goal(tw):
            reason = 'optics_target_met'
            break
        tw, changed = guarded_optics_step(correction, tw, orbit_corrections)
        metrics = optimizer.compute_metrics(tw)
        history.append(dict(iteration=iteration+1, accepted=changed, metrics=metrics))
        correction.log(f'Normal optics {iteration+1}: accepted={changed}; '
                       f'phase RMS={metrics["phase_err_rms"]}; '
                       f'Dx RMS={metrics["dx_err_rms"]}')
        if optimizer.goal(tw):
            reason = 'optics_target_met'
            break
        if not changed:
            reason = 'stalled'
            break
    correction.optics_stage_report = dict(
        stop_reason=reason, target_met=bool(optimizer.goal(tw)),
        before=before, after=optimizer.compute_metrics(tw), history=history,
        settings=dict(max_iterations=max_iterations,
                      acceptance_nsigma=optimizer.settings.acceptance_nsigma,
                      orbit_trigger_rms=50e-6, orbit_outer_rms=100e-6,
                      orbit_peak_limit=2e-3))
    return tw


def correct_coupling_startup(correction, orbit_corrections, *, max_iterations=10):
    """Run the reviewed coupling startup, without an unconditional orbit cleanup.

    Preserve the existing startup stopping rule: check |C-| < .003 after each
    attempted step; otherwise stop on stall or the iteration budget. Full
    correction criteria are checked later by the enclosing workflow.
    """
    tw = correction.last_accepted_twiss
    optimizer = correction.optimizers.coupling
    before = optimizer.compute_metrics(tw)
    history = []
    reason = 'iteration_limit'
    for iteration in range(max_iterations):
        tw, changed = guarded_coupling_step(correction, tw, orbit_corrections)
        metrics = optimizer.compute_metrics(tw)
        history.append(dict(iteration=iteration+1, accepted=changed, metrics=metrics))
        correction.log(f'Coupling startup {iteration+1}: |C-|={abs(tw.c_minus):.6g}')
        if abs(tw.c_minus) < .003:
            reason = 'startup_target_met'
            break
        if not changed:
            reason = 'stalled'
            break
    correction.coupling_startup_report = dict(
        stop_reason=reason, startup_target_met=bool(abs(tw.c_minus) < .003),
        before=before, after=optimizer.compute_metrics(tw), history=history,
        settings=dict(max_iterations=max_iterations, c_minus_target=.003,
                      orbit_trigger_rms=50e-6, orbit_outer_rms=100e-6,
                      orbit_peak_limit=2e-3))
    return tw


def correct_from_threading(correction, *, max_iterations=60, orbit_penalty=10.,
                           orbit_corrections=None, startup_iterations=10,
                           force_initial_orbit=False, on_iteration=None):
    """Correct at full strength with nominal responses and regularized orbit.

    Correct coupling before normal optics/tunes when far from the working point.
    Enable chromatic correction once the on-momentum goals have been reached.
    An optional initial orbit cleanup also runs when BPM RMS is within its goal;
    this can reduce feed-down that prevents the other corrections converging.
    No error or nonlinear-strength ramp is performed. The caller saves the last
    accepted state even if the overall goals have not all been achieved.
    on_iteration, when supplied, may evaluate and return a fresh Twiss at the
    same controls after each outer iteration (used to retain usable polishing states).
    """
    line = correction.line
    assert line['on_errors'] == line['on_nonlinear'] == 1.
    if orbit_corrections is None:
        orbit_corrections = [RegularizedOrbitCorrection(
            line, correction.reference, plane=p) for p in 'xy']
    correction.regularized_orbit = orbit_corrections
    correction.failure_reason = None
    correction.fixed_strength_iterations = 0
    opts = correction.optimizers
    phase_mode = hasattr(opts.optics, 'phase_measurements')
    readiness = getattr(correction, 'commissioning_readiness', None)
    opts.optics.dx_err_rms_tol = opts.optics.settings.horizontal_dispersion_rms_tol
    opts.optics.dx_err_ip_tol = opts.optics.settings.horizontal_dispersion_ip_tol
    opts.coupling.rdt_rms_tol = opts.coupling.settings.coupling_rms_tol
    opts.coupling.rdt_ip_tol = opts.coupling.settings.coupling_ip_tol
    opts.coupling.c_minus_tol = opts.coupling.settings.c_minus_tol
    opts.coupling.dy_rms_tol = opts.coupling.settings.dispersion_rms_tol
    opts.coupling.dy_ip_tol = opts.coupling.settings.dispersion_ip_tol
    tw = correction.last_accepted_twiss

    def correct_orbit(twiss, force=False):
        if not force and opts.orbit_x.goal(twiss) and opts.orbit_y.goal(twiss):
            return twiss
        initial_tunes = np.array([twiss.qx, twiss.qy])
        twiss, _ = cleanup_closed_orbit(
            line, orbit_corrections, [orbit_penalty], initial_twiss=twiss,
            max_iterations=6, max_bpm_rms=1e-3, max_bpm_abs=5e-3,
            accept_trial=lambda before, after: np.max(np.abs(
                np.array([after.qx, after.qy]) - initial_tunes)) < .02,
            log=lambda _: None)
        correction.last_accepted_twiss = twiss
        return twiss

    correction.log_iteration(0, tw)
    if force_initial_orbit:
        tw = correct_orbit(tw, force=True)
    # Reduce strong coupling before attempting normal-optics/tune correction.
    # The initial tune ordering can differ from the nominal reference, hence
    # the resonance-denominator rescaling of the cached coupling response.
    if startup_iterations:
        tw = correct_coupling_startup(correction, orbit_corrections,
                                      max_iterations=startup_iterations)
    for iteration in range(1, max_iterations + 1):
        correction.fixed_strength_iterations = iteration
        before_controls = {name: float(line[name]) for name in correction.correction_knobs}
        if not phase_mode:
            tw = correct_orbit(tw)
        coupling_ready = (opts.coupling.goal(tw) if readiness is None else
                          readiness.coupling_goal(opts.coupling, tw))
        if not coupling_ready:
            tw, _ = guarded_coupling_step(correction, tw, orbit_corrections)
        if not opts.optics.goal(tw):
            if phase_mode:
                tw, _ = guarded_optics_step(correction, tw, orbit_corrections)
            else:
                tw, _ = guarded_step(correction, opts.optics, tw)
                tw = correct_orbit(tw)
        if not opts.tunes.goal(tw):
            # With shared commissioning/squeeze readiness, polish tunes after the
            # measured phase/Dx RMS fit. Re-evaluate after each optics attempt;
            # tunes remain in the normal-optics objective throughout.
            from corr_phase import phase_dispersion_goal
            if readiness is None or phase_dispersion_goal(opts.optics, tw, require_max=False):
                tw, _ = guarded_step(correction, opts.tunes, tw)
            else:
                correction.log('Tunes: deferred until measured phase/Dx RMS goals pass')
        if correction.goals_met(tw, chrom=False):
            try:
                tw_chrom = correction.twiss(co_guess=tw.particle_on_co, chrom=True)
            except correction.correction_errors as err:
                correction.failure_reason = f'Chromatic Twiss failed: {type(err).__name__}: {err}'
                return False
            tw = tw_chrom
            if not opts.chromaticity.goal(tw):
                tw, _ = guarded_step(correction, opts.chromaticity, tw, chrom=True)
        if on_iteration is not None:
            tw = on_iteration(tw)
        correction.last_accepted_twiss = tw
        correction.log_iteration(iteration, tw)
        if correction.goals_met(tw, chrom=True):
            return True
        if all(line[name] == value for name, value in before_controls.items()):
            correction.failure_reason = 'All correction stages stalled at fixed strengths'
            return False
    correction.failure_reason = f'Correction goals not met after {max_iterations} iterations'
    return False
