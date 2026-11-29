"""Thread, clean up orbit kicks, and correct large-beta optics using BPM phases.

Stage checkpoints retain full errors and nonlinear strengths. Responses are
built on clean reference optics; each stage keeps its original cached SVDs.
"""
from copy import copy, deepcopy
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt

import corr_optics
from corr_orbit import (DEFAULT_ORBIT_CORR_SETTINGS,
    build_single_pass_corr_optimizer, correct_single_pass, orbit_error,
    RegularizedOrbitCorrection, clean_initial_orbit)
from correction_workflow import (FCCeeCorrection, prepare_reference,
    DEFAULT_STEPS_R_MATRIX, disable_arc_octupole_correction)
from correction_from_threading import correct_from_threading
from commissioning_readiness import CommissioningReadiness
from corr_phase import DEFAULT_PHASE_CORR_SETTINGS
from corr_second_turn import SecondTurnOrbitCorrection


def make_commissioning_line(line):
    """Make a septum-first view for a fresh run, sharing magnets and variables.

    Metadata and Twiss defaults belong to this run. An entrance orbit guess
    from the input ordering is not applicable to the new injection point.
    """
    out = line.copy(shallow=True)
    out.metadata = deepcopy(line.metadata)
    out._extra_config['twiss_default'] = deepcopy(line.twiss_default)
    out.twiss_default.pop('co_guess', None)
    out.cycle('septum')
    return out


def save_orbit_guess(line, tw):
    """Persist the accepted closed-orbit branch for reloading and cycling."""
    line.metadata['orbit_guesses'] = {
        name: {key: float(tw[key, name]) for key in ('x', 'px', 'y', 'py', 'zeta', 'delta')}
        for name in dict.fromkeys([line.element_names[0], 'ipd', 'septum'])}
    line.twiss_default['co_guess'] = line.metadata['orbit_guesses'][line.element_names[0]].copy()


def commission(line, output_dir, *, start_from='threading', max_iterations=40):
    """Commission an uncorrected line, or resume at a named stage's input.

    orbit_cleanup expects the closed-trajectory checkpoint; phase expects the
    orbit-cleaned checkpoint. A cleanup result that is not ready saves its
    checkpoint and returns None, without starting optics correction.
    """
    if start_from not in ('threading', 'orbit_cleanup', 'phase'):
        raise ValueError('Unknown commissioning start stage')
    if line['on_errors'] != 1. or line['on_nonlinear'] != 1.:
        raise ValueError('Commissioning requires full errors and nonlinear strengths')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    disable_arc_octupole_correction(line)
    if start_from == 'threading':
        print('STAGE: threading and trajectory closure', flush=True)
        thread_machine(line, output_dir)
    if start_from in ('threading', 'orbit_cleanup'):
        print('STAGE: regularized closed-orbit cleanup', flush=True)
        cleanup = clean_orbit(line, output_dir)
        if not cleanup['ready_for_optics']:
            print('Orbit cleanup is not ready for optics; checkpoint saved. '
                  'Stopping commissioning without optics correction.', flush=True)
            return None
    print('STAGE: BPM phase, dispersion, coupling, tune and chromaticity correction', flush=True)
    return correct_phase(line, output_dir, max_iterations=max_iterations)


def thread_machine(line, output_dir):
    OUTPUT = output_dir / 'fccee_z_lcc_closed_trajectory.json'
    THREADED_OUTPUT = output_dir / 'fccee_z_lcc_threaded.json'
    SECTION_LENGTH = 500.  # m
    MAX_ITERATIONS = 12
    CLOSURE_SECTION_LENGTH = 2000.  # m upstream of the ring end
    SECOND_TURN_LENGTH = 500.  # m from injection, observed on the second turn
    CLOSURE_MAX_ITERATIONS = 30
    LAUNCH = dict(x=0., px=0., y=0., py=0., zeta=0., delta=0.)
    settings = copy(DEFAULT_ORBIT_CORR_SETTINGS)
    settings.orbit_tol = 5e-5  # m, commissioning target
    settings.rcond = 1e-4

    line.configure_radiation(model=None)
    # The reference has the same BPMs/correctors and no errors; it is not a ramp.
    line['on_errors'] = 0.
    try:
        tw_ref = line.twiss4d(chrom=False)
    finally:
        line['on_errors'] = 1.
    line['on_nonlinear'] = 1.

    entrance = line.element_names[0]
    launch_init = xt.TwissInit(element_name=entrance, betx=1., bety=1., **LAUNCH)
    start_index = 0
    n_svd = 0
    history = []
    t0 = perf_counter()
    threading_complete = False
    try:
        while start_index < len(line.element_names) - 1:
            end_index = min(int(np.searchsorted(
                tw_ref.s, tw_ref.s[start_index] + SECTION_LENGTH)),
                len(line.element_names) - 1)
            start, end = tw_ref.name[[start_index, end_index]]
            optimizers = [build_single_pass_corr_optimizer(
                line, tw_ref, plane=plane, start=start, end=end,
                launch_start=entrance, init=launch_init,
                settings=settings) for plane in 'xy']
            tw_section, converged = correct_single_pass(
                line, optimizers, start=entrance, end=end, init=launch_init,
                max_iterations=MAX_ITERATIONS)
            n_svd += sum(opt.response._svd is not None for opt in optimizers)
            rms = [float(np.sqrt(np.mean(orbit_error(opt, tw_section)**2)))
                   for opt in optimizers]
            history.append(dict(s=float(tw_ref.s[end_index]), rms=rms, converged=converged))
            print(f's = {tw_ref.s[end_index]:.1f} m: BPM RMS = '
                  f'{1e6*rms[0]:.1f}, {1e6*rms[1]:.1f} um; '
                  f'goal met = {converged}; SVDs = {n_svd}', flush=True)
            start_index = end_index

        # Remove section-boundary residuals with just two full-ring decompositions,
        # cached across every iteration and backtracking attempt.
        print('Refining the full single-pass trajectory (two cached SVDs)', flush=True)
        start, end = line.element_names[0], line.element_names[-1]
        full_settings = copy(settings)
        full_settings.rcond = 1e-6
        optimizers_full = [build_single_pass_corr_optimizer(
            line, tw_ref, plane=plane, start=start, end=end, init=launch_init,
            settings=full_settings) for plane in 'xy']
        tw_pass, full_converged = correct_single_pass(
            line, optimizers_full, start=entrance, end=end, init=launch_init,
            max_iterations=MAX_ITERATIONS)
        n_svd += sum(opt.response._svd is not None for opt in optimizers_full)
        rms_full = [float(np.sqrt(np.mean(orbit_error(opt, tw_pass)**2)))
                    for opt in optimizers_full]
        print('Full-pass BPM RMS [um]:', np.array(rms_full) * 1e6, flush=True)
        print('Endpoint x, px, y, py:',
              [float(tw_pass[key, end]) for key in ('x', 'px', 'y', 'py')], flush=True)
        threading_complete = True
    finally:
        line.metadata['single_pass_threading'] = dict(
            complete=threading_complete, last_s=float(tw_ref.s[start_index]),
            history=history, svd_count=n_svd,
            launch_start=entrance, launch_coordinates=LAUNCH.copy(),
            measurement_propagation='from_injection_each_trial')
        output = (THREADED_OUTPUT if threading_complete
                  else THREADED_OUTPUT.with_name('threading_partial.json'))
        line.to_json(output, indent=None)
        print(f'Saved {output}; elapsed {perf_counter() - t0:.1f} s', flush=True)

    # Use BPM readings across the turn boundary, with no true endpoint targets.
    closure_start_index = int(np.searchsorted(
        tw_ref.s, tw_ref.s[-1] - CLOSURE_SECTION_LENGTH))
    start = tw_ref.name[closure_start_index]
    second_end_index = int(np.searchsorted(tw_ref.s, tw_ref.s[0]+SECOND_TURN_LENGTH))
    second_end = tw_ref.name[second_end_index]
    closure = SecondTurnOrbitCorrection(line, tw_ref, correction_start=start,
        second_turn_end=second_end, launch=LAUNCH, orbit_tol=settings.orbit_tol, rcond=1e-10)
    print('Correcting final section:', start, 'to', line.element_names[-1], flush=True)
    print('Second-turn BPM window:', entrance, 'to', second_end, flush=True)
    closure_t0 = perf_counter()
    closure_report = closure.correct(max_iterations=CLOSURE_MAX_ITERATIONS, min_step=1/1024)
    closure_report.update(correction_start=start, second_turn_end=second_end,
                          seconds=perf_counter()-closure_t0, method='second_turn_bpm')
    print('All first-/second-turn BPM goals met:', closure_report['goals_met'],
          'elapsed [s]:', perf_counter() - closure_t0, flush=True)
    (output_dir/'second_turn_report.json').write_text(json.dumps(closure_report, indent=2)+'\n')

    tw = None
    twiss_error = None
    try:
        tw = line.twiss4d(chrom=False, co_guess=LAUNCH)
    except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
        twiss_error = f'{type(err).__name__}: {err}'
        print('Periodic Twiss failed:', twiss_error, flush=True)
    else:
        print('Periodic 4D Twiss converged (chrom=False). Tunes:', tw.qx, tw.qy)
        print(tw.rows[['ipa', 'ipd', 'ipg', 'ipj']].cols['betx bety x y'])

    line.metadata['trajectory_closure'] = dict(closure_report,
        periodic_twiss_succeeded=tw is not None, twiss_error=twiss_error)
    if tw is not None:
        save_orbit_guess(line, tw)
    line.to_json(OUTPUT, indent=None)
    print(f'Saved {OUTPUT}; total elapsed {perf_counter() - t0:.1f} s')

    if tw is None:
        raise RuntimeError(f'Threading did not produce periodic Twiss: {twiss_error}')
    return tw


def clean_orbit(line, output_dir):
    """Save the selected cleanup state and return its readiness/report dict."""
    OUTPUT = output_dir / 'fccee_z_lcc_orbit_cleaned.json'
    BPM_SCALE = 50e-6  # m
    KICK_SCALE = 100e-6  # rad
    TARGET_BPM_RMS = 50e-6  # m, best-effort goal per plane
    MAX_BPM_RMS = 100e-6  # m, per plane
    MAX_BPM_ABS = 2e-3  # m, maximum absolute BPM reading in either plane
    MAX_ITERATIONS = 15

    line.configure_radiation(model=None)
    assert line['on_errors'] == line['on_nonlinear'] == line['on_orbit_corr'] == 1.
    try:
        tw_before = line.twiss4d(chrom=False)
    except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
        report = dict(status='not_ready', ready_for_optics=False, target_met=False,
                      stop_reason='initial_periodic_twiss_failed',
                      twiss_error=f'{type(err).__name__}: {err}', history=[], svd_count=0)
        line.metadata['orbit_cleanup'] = report
        line.to_json(OUTPUT, indent=None)
        (output_dir / 'orbit_cleanup_report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(f'Initial cleanup unavailable: {report["twiss_error"]}; saved {OUTPUT}', flush=True)
        return report

    # Compute the clean desqueezed reference once, without threading kicks.
    line['on_errors'] = line['on_orbit_corr'] = 0.
    try:
        tw_ref = line.twiss4d(chrom=False)
    finally:
        line['on_errors'] = line['on_orbit_corr'] = 1.

    t0 = perf_counter()
    corrections = []
    for plane in 'xy':
        print(f'Building nominal {plane} response and its SVD', flush=True)
        corrections.append(RegularizedOrbitCorrection(
            line, tw_ref, plane=plane, bpm_scale=BPM_SCALE, kick_scale=KICK_SCALE))
    print(f'Responses ready in {perf_counter() - t0:.1f} s', flush=True)
    strengths_before = {c.plane: c.strengths() for c in corrections}
    metrics_before = {c.plane: c.metrics(tw_before) for c in corrections}
    print('Before cleanup:', metrics_before, flush=True)

    tw, outcome = clean_initial_orbit(
        line, corrections, initial_twiss=tw_before, target_bpm_rms=TARGET_BPM_RMS,
        max_iterations=MAX_ITERATIONS, max_bpm_rms=MAX_BPM_RMS, max_bpm_abs=MAX_BPM_ABS,
        log=lambda message: print(message, flush=True))
    metrics_after = {c.plane: c.metrics(tw) for c in corrections}
    print('After cleanup:', metrics_after, flush=True)
    print('Tunes before / after:', (tw_before.qx, tw_before.qy), (tw.qx, tw.qy), flush=True)

    report = dict(outcome, bpm_scale=BPM_SCALE, kick_scale=KICK_SCALE,
                  max_bpm_rms=MAX_BPM_RMS, max_bpm_abs=MAX_BPM_ABS,
                  measurement_model='periodic 4D Twiss with BPM offsets/rolls; no added readout noise',
                  before=metrics_before, after=metrics_after,
                  svd_count=sum(c.svd_count for c in corrections),
                  tunes_before=[float(tw_before.qx), float(tw_before.qy)],
                  tunes_after=[float(tw.qx), float(tw.qy)],
                  elapsed_s=perf_counter() - t0)
    line.metadata['orbit_cleanup'] = report
    save_orbit_guess(line, tw)
    line.to_json(OUTPUT, indent=None)
    (output_dir / 'orbit_cleanup_report.json').write_text(json.dumps(report, indent=2) + '\n')

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for col, correction in enumerate(corrections):
        plane = correction.plane
        names = line.metadata['correction_knobs']['orbit'][plane]['correctors']
        s = tw.rows[names].s / 1e3
        axes[0, col].plot(s, strengths_before[plane] * 1e6, '.', ms=2,
                          color='0.65', label='After threading and closure')
        axes[0, col].plot(s, correction.strengths() * 1e6, '.', ms=2,
                          label='After cleanup')
        axes[0, col].set_title(f'{plane}: corrector kicks')
        axes[0, col].set_ylabel('Kick [µrad]')
        s_bpm = tw.s[correction.monitor_indices] / 1e3
        axes[1, col].plot(s_bpm, orbit_error(correction, tw_before) * 1e6,
                          '.', ms=2, color='0.65')
        axes[1, col].plot(s_bpm, orbit_error(correction, tw) * 1e6, '.', ms=2)
        axes[1, col].set_ylabel('BPM residual [µm]')
        axes[1, col].set_xlabel('s [km]')
        axes[0, col].legend()
        for ax in axes[:, col]:
            ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output_dir / 'orbit_cleanup.png', dpi=160)
    print(f'Saved {OUTPUT}; {report["svd_count"]} SVDs; elapsed {report["elapsed_s"]:.1f} s')

    plt.close(fig)
    return report


def correct_phase(line, output_dir, *, max_iterations=40, log=print):
    """Return a ready correction, or save a not-ready checkpoint and return None."""
    readiness = CommissioningReadiness()
    phase_settings = copy(DEFAULT_PHASE_CORR_SETTINGS)
    phase_settings.phase_max_tol = readiness.phase_max
    line.configure_radiation(model=None)
    line.twiss_default['steps_R_matrix']=DEFAULT_STEPS_R_MATRIX.copy()
    circuits=line.metadata['correction_knobs']
    knobs=circuits['orbit']['x']['knobs']+circuits['orbit']['y']['knobs']
    for name in ('optics','coupling','tunes','chromaticity'):
        knobs+=circuits[name]['knobs']
    saved={name:float(line[name]) for name in knobs+['on_errors','on_nonlinear']}
    try:
        reference=prepare_reference(line)
        correction=FCCeeCorrection(line,reference_twiss=reference,optics_observables='phase',
            optimizer_settings={'optics': phase_settings}, precompute_orbit_svd=False,log=log)
    finally:
        line.set(saved)
    correction.commissioning_readiness = readiness
    log('Large-beta readiness settings:', correction.commissioning_readiness.settings())
    correction.last_accepted_twiss=correction.twiss(
        co_guess=line.metadata['orbit_guesses'][line.element_names[0]],chrom=False)
    before=correction.compute_metrics(correction.last_accepted_twiss)
    success=correct_from_threading(correction,max_iterations=max_iterations,orbit_penalty=10.)
    report=save_phase_result(line,correction,output_dir,before,success)
    log('Phase-based correction goals met:',success,'Original optics goal (diagnostic):',report['original_optics_goal_diagnostic'])
    if not success:
        log('Not ready for squeeze; partial checkpoint saved. Failed criteria:',
            report['failed_criteria'], 'Reason:', correction.failure_reason)
        return None
    return correction


def save_phase_result(line,correction,output_dir,before,success):
    tw=correction.last_accepted_twiss
    goals = correction.goal_status(tw, chrom=True)
    report=dict(success=success,failure_reason=correction.failure_reason,
        ready_for_squeeze=bool(success and all(goals.values())),
        readiness_settings=correction.commissioning_readiness.settings(),
        failed_criteria=[name for name, passed in goals.items() if not passed],
        optics_observables='phase',on_errors=float(line['on_errors']),on_nonlinear=float(line['on_nonlinear']),
        before=before,after=correction.compute_metrics(tw),
        goals=goals,
        original_optics_goal_diagnostic=bool(corr_optics.goal(correction.optimizers.optics,tw)),
        phase_settings=vars(correction.optimizers.optics.settings),
        coupling_startup=getattr(correction, 'coupling_startup_report', None),
        coupling_steps=getattr(correction, 'coupling_step_history', []),
        optics_steps=getattr(correction, 'optics_step_history', []),
        iterations=correction.fixed_strength_iterations)
    line.metadata['phase_correction']=report
    save_orbit_guess(line, tw)
    line.to_json(output_dir/('machine.json' if success else 'partial.json'),indent=None)
    (output_dir/'report.json').write_text(json.dumps(report,indent=2,default=lambda x:x.tolist())+'\n')
    return report

