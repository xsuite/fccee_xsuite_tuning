"""Thread, clean up orbit kicks, and correct large-beta optics using BPM phases.

Stage checkpoints retain full errors and nonlinear strengths. Responses are
built on clean reference optics; each stage keeps its original cached SVDs.
"""
from copy import copy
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
    RegularizedOrbitCorrection, cleanup_closed_orbit)
from correction_workflow import (FCCeeCorrection, prepare_reference,
    DEFAULT_STEPS_R_MATRIX, disable_arc_octupole_correction)
from correction_from_threading import correct_from_threading


def save_orbit_guess(line, tw):
    """Persist the accepted closed-orbit branch for reloading and cycling."""
    line.metadata['orbit_guesses'] = {
        name: {key: float(tw[key, name]) for key in ('x', 'px', 'y', 'py', 'zeta', 'delta')}
        for name in dict.fromkeys([line.element_names[0], 'ipd', 'septum'])}
    line.twiss_default['co_guess'] = line.metadata['orbit_guesses'][line.element_names[0]].copy()


def commission(line, output_dir, *, start_from='threading', max_iterations=40):
    """Commission an uncorrected line, or resume at a named stage's input.

    orbit_cleanup expects the closed-trajectory checkpoint; phase expects the
    orbit-cleaned checkpoint. Failed stages stop the pipeline immediately.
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
        clean_orbit(line, output_dir)
    print('STAGE: BPM phase, dispersion, coupling, tune and chromaticity correction', flush=True)
    return correct_phase(line, output_dir, max_iterations=max_iterations)


def thread_machine(line, output_dir):
    OUTPUT = output_dir / 'fccee_z_lcc_closed_trajectory.json'
    THREADED_OUTPUT = output_dir / 'fccee_z_lcc_threaded.json'
    SECTION_LENGTH = 500.  # m
    MAX_ITERATIONS = 12
    CLOSURE_SECTION_LENGTH = 2000.  # m upstream of the ring end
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

    coordinates = LAUNCH.copy()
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
            init = xt.TwissInit(element_name=start, betx=1., bety=1., **coordinates)
            optimizers = [build_single_pass_corr_optimizer(
                line, tw_ref, plane=plane, start=start, end=end, init=init,
                settings=settings) for plane in 'xy']
            tw_section, converged = correct_single_pass(
                line, optimizers, start=start, end=end, init=init,
                max_iterations=MAX_ITERATIONS)
            n_svd += sum(opt.response._svd is not None for opt in optimizers)
            rms = [float(np.sqrt(np.mean(orbit_error(opt, tw_section)**2)))
                   for opt in optimizers]
            history.append(dict(s=float(tw_ref.s[end_index]), rms=rms, converged=converged))
            print(f's = {tw_ref.s[end_index]:.1f} m: BPM RMS = '
                  f'{1e6*rms[0]:.1f}, {1e6*rms[1]:.1f} um; '
                  f'goal met = {converged}; SVDs = {n_svd}', flush=True)
            coordinates = {key: float(tw_section[key, end]) for key in coordinates}
            start_index = end_index

        # Remove section-boundary residuals with just two full-ring decompositions,
        # cached across every iteration and backtracking attempt.
        print('Refining the full single-pass trajectory (two cached SVDs)', flush=True)
        start, end = line.element_names[0], line.element_names[-1]
        launch_init = xt.TwissInit(element_name=start, betx=1., bety=1., **LAUNCH)
        init = launch_init
        full_settings = copy(settings)
        full_settings.rcond = 1e-6
        optimizers_full = [build_single_pass_corr_optimizer(
            line, tw_ref, plane=plane, start=start, end=end, init=init,
            settings=full_settings) for plane in 'xy']
        tw_pass, full_converged = correct_single_pass(
            line, optimizers_full, start=start, end=end, init=init,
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
            history=history, svd_count=n_svd)
        output = (THREADED_OUTPUT if threading_complete
                  else THREADED_OUTPUT.with_name('threading_partial.json'))
        line.to_json(output, indent=None)
        print(f'Saved {output}; elapsed {perf_counter() - t0:.1f} s', flush=True)

    # Close the endpoint using only the final section; keep upstream threading fixed.
    entrance, end = line.element_names[0], line.element_names[-1]
    tw_before = tw_pass
    closure_start_index = int(np.searchsorted(
        tw_ref.s, tw_ref.s[-1] - CLOSURE_SECTION_LENGTH))
    start = tw_ref.name[closure_start_index]
    incoming = {key: float(tw_before[key, start]) for key in LAUNCH}
    init = xt.TwissInit(element_name=start, betx=1., bety=1., **incoming)
    closure_settings = copy(settings)
    closure_settings.rcond = 1e-10
    optimizers_closure = [build_single_pass_corr_optimizer(
        line, tw_ref, plane=plane, start=start, end=end, init=init,
        settings=closure_settings, endpoint_targets=LAUNCH,
        endpoint_weights=(1000., 1000.)) for plane in 'xy']

    print('Correcting final section:', start, 'to', end, flush=True)
    print('Initial endpoint x, px, y, py:',
          [float(tw_before[key, end]) for key in ('x', 'px', 'y', 'py')], flush=True)
    closure_t0 = perf_counter()
    tw_section, closure_converged = correct_single_pass(
        line, optimizers_closure, start=start, end=end, init=init,
        max_iterations=CLOSURE_MAX_ITERATIONS, min_step=1 / 1024)
    tw_pass = line.twiss4d(start=entrance, end=end, init=launch_init,
                           only_orbit=True, chrom=False)
    endpoint_error = {key: float(tw_pass[key, end] - LAUNCH[key])
                      for key in ('x', 'px', 'y', 'py')}
    print('Final endpoint mismatch:', endpoint_error, flush=True)
    print('Final-section BPM RMS [um]:', [
        1e6 * np.sqrt(np.mean(orbit_error(opt, tw_section)**2))
        for opt in optimizers_closure], flush=True)
    print('All closure goals met:', closure_converged,
          'elapsed [s]:', perf_counter() - closure_t0, flush=True)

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

    line.metadata['trajectory_closure'] = dict(
        goals_met=bool(closure_converged), endpoint_error=endpoint_error,
        periodic_twiss_succeeded=tw is not None, twiss_error=twiss_error,
        svd_count=sum(opt.response._svd is not None for opt in optimizers_closure))
    if tw is not None:
        save_orbit_guess(line, tw)
    line.to_json(OUTPUT, indent=None)
    print(f'Saved {OUTPUT}; total elapsed {perf_counter() - t0:.1f} s')

    if tw is None:
        raise RuntimeError(f'Threading did not produce periodic Twiss: {twiss_error}')
    return tw


def clean_orbit(line, output_dir):
    OUTPUT = output_dir / 'fccee_z_lcc_orbit_cleaned.json'
    PENALTIES = [1e-3, 1e-2, 1e-1, 1., 10., 100.]
    BPM_SCALE = 50e-6  # m
    KICK_SCALE = 100e-6  # rad
    MAX_BPM_RMS = 100e-6  # m, per plane
    MAX_ORBIT = 2e-3  # m, anywhere in either plane
    MAX_ITERATIONS = 15

    line.configure_radiation(model=None)
    assert line['on_errors'] == line['on_nonlinear'] == line['on_orbit_corr'] == 1.
    tw_before = line.twiss4d(chrom=False)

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

    tw, history = cleanup_closed_orbit(
        line, corrections, PENALTIES, initial_twiss=tw_before,
        max_iterations=MAX_ITERATIONS, max_bpm_rms=MAX_BPM_RMS, max_orbit=MAX_ORBIT,
        log=lambda message: print(message, flush=True))
    metrics_after = {c.plane: c.metrics(tw) for c in corrections}
    print('After cleanup:', metrics_after, flush=True)
    print('Tunes before / after:', (tw_before.qx, tw_before.qy), (tw.qx, tw.qy), flush=True)

    report = dict(bpm_scale=BPM_SCALE, kick_scale=KICK_SCALE,
                  max_bpm_rms=MAX_BPM_RMS, max_orbit=MAX_ORBIT,
                  before=metrics_before, after=metrics_after, history=history,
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
    return tw


def correct_phase(line, output_dir, *, max_iterations=40, log=print):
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
            precompute_orbit_svd=False,log=log)
    finally:
        line.set(saved)
    correction.last_accepted_twiss=correction.twiss(
        co_guess=line.metadata['orbit_guesses'][line.element_names[0]],chrom=True)
    before=correction.compute_metrics(correction.last_accepted_twiss)
    success=correct_from_threading(correction,max_iterations=max_iterations,orbit_penalty=10.)
    report=save_phase_result(line,correction,output_dir,before,success)
    log('Phase-based correction goals met:',success,'Original optics goal (diagnostic):',report['original_optics_goal_diagnostic'])
    if not success:
        raise RuntimeError(correction.failure_reason)
    return correction


def save_phase_result(line,correction,output_dir,before,success):
    tw=correction.last_accepted_twiss
    report=dict(success=success,failure_reason=correction.failure_reason,
        optics_observables='phase',on_errors=float(line['on_errors']),on_nonlinear=float(line['on_nonlinear']),
        before=before,after=correction.compute_metrics(tw),
        goals={name:bool(opt.goal(tw)) for name,opt in vars(correction.optimizers).items()},
        original_optics_goal_diagnostic=bool(corr_optics.goal(correction.optimizers.optics,tw)),
        phase_settings=vars(correction.optimizers.optics.settings),
        iterations=correction.fixed_strength_iterations)
    line.metadata['phase_correction']=report
    save_orbit_guess(line, tw)
    line.to_json(output_dir/('machine.json' if success else 'partial.json'),indent=None)
    (output_dir/'report.json').write_text(json.dumps(report,indent=2,default=lambda x:x.tolist())+'\n')
    return report

