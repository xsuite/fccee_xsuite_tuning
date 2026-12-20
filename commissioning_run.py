"""Reusable entry point for the constants-configured commissioning script."""
from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from machine_preparation import prepare_machine
from corr_threading import thread_trajectory, close_trajectory
from commissioning_settings import make_commissioning_settings
from response_cache import OpticsResponseCache
from commissioning_workflow import CommissioningWorkflow
from optics_scan import OpticsScan
from progress_log import start_progress_log
from corr_ip import IPSettings, plan_ip_correction, run_ip_correction
from corr_off_momentum_optics import (NormalOpticsSettings, plan_normal_optics,
    prepare_normal_responses, run_normal_optics)
from post_correction_checks import CheckSettings, plan_checks, run_checks


logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class CommissioningRunConfig:
    seed: int
    reference_dir: Path
    output_dir: Path
    start: str = 'septum.p'
    input_file: Path | None = None
    optics_dir: Path | None = None
    response_dir: Path | None = None
    run_ip_correction: bool = True
    run_checks: bool = False
    run_off_momentum_optics: bool = False
    section_length: float = 2000.
    bpm_tol: float = 50e-6
    threading_max_iterations: int = 5
    threading_max_backtracks: int = 4
    boundary_window: float = 2000.
    boundary_max_iterations: int = 30
    boundary_max_backtracks: int = 10
    boundary_rcond: float = 1e-10


def run_commissioning(config, *, settings=None, ip_settings=None, check_settings=None, normal_optics_settings=None):
    """Run the same correction as 101, exposing retained intermediate objects."""
    if config.run_off_momentum_optics and not config.run_ip_correction:
        raise ValueError('Normal off-momentum optics requires IP correction')
    settings = settings or make_commissioning_settings()
    ip_settings = ip_settings or IPSettings()
    check_settings = check_settings or CheckSettings()
    normal_optics_settings = normal_optics_settings or NormalOpticsSettings()
    REFERENCE_DIR = Path(config.reference_dir)
    INPUT = Path(config.input_file) if config.input_file is not None else REFERENCE_DIR / 'optics/fccee_z_lcc_nominal.json'
    OPTICS_DIR = Path(config.optics_dir) if config.optics_dir is not None else REFERENCE_DIR / 'optics'
    RESPONSE_DIR = Path(config.response_dir) if config.response_dir is not None else REFERENCE_DIR / 'global_responses'
    SEED, START, OUTPUT_DIR = config.seed, config.start, Path(config.output_dir)
    RUN_IP_CORRECTION, RUN_CHECKS = config.run_ip_correction, config.run_checks
    SECTION_LENGTH, BPM_TOL = config.section_length, config.bpm_tol
    THREADING_MAX_ITERATIONS = config.threading_max_iterations
    THREADING_MAX_BACKTRACKS = config.threading_max_backtracks
    BOUNDARY_WINDOW = config.boundary_window
    BOUNDARY_MAX_ITERATIONS = config.boundary_max_iterations
    BOUNDARY_MAX_BACKTRACKS = config.boundary_max_backtracks
    BOUNDARY_RCOND = config.boundary_rcond

    # Keep independent measurement streams across threading and all optics points.
    measurement_rngs = SimpleNamespace(
        orbit=np.random.default_rng(settings.orbit.noise_seed),
        coupling=np.random.default_rng(settings.coupling.rdt_noise_seed),
        phase=np.random.default_rng(settings.optics.phase_noise_seed))

    # Publish progress for the local viewer, without retaining extra machine snapshots.
    print(f'Output folder (paste into the viewer):\n{OUTPUT_DIR.resolve()}\n', flush=True)
    progress_log = start_progress_log(OUTPUT_DIR / 'progress.jsonl',
        workflow='squeeze', settings=settings, input_file=INPUT)
    if RUN_IP_CORRECTION:
        plan_ip_correction(ip_settings)
    if config.run_off_momentum_optics:
        plan_normal_optics()
        # Fail early on missing/incompatible caches, before the global correction.
        try:
            normal_prepared = prepare_normal_responses(REFERENCE_DIR,settings=normal_optics_settings,
                ip_settings=ip_settings,allow_build=False)
        except Exception as error:
            logger.exception('Normal optics preparation check failed',extra={
                'event':'normal_optics_finished','progress':dict(status='failed',
                    message='Required normal optics preparation is unavailable',error=repr(error))})
            raise
    if RUN_CHECKS:
        check_settings.validate()
        plan_checks()

    # Prepare the machine and start at the largest beta in the optics scan.
    started = perf_counter()
    line = prepare_machine(INPUT, seed=SEED, start=START)
    optics_scan = OpticsScan(OPTICS_DIR)
    response_cache = OpticsResponseCache(RESPONSE_DIR)
    beta_star_scale = float(optics_scan.beta_star_scales.max())
    line.set(optics_scan.strengths(beta_star_scale))

    # Compute clean reference optics, then restore the machine.
    line.set(['on_errors', 'on_orbit_corr'], 0.)
    reference_twiss = line.twiss4d(chrom=False)
    line.set(['on_errors', 'on_orbit_corr'], 1.)

    # Thread the ring in local sections.
    threading_result = thread_trajectory(
        line, reference_twiss, section_length=SECTION_LENGTH, bpm_tol=BPM_TOL,
        max_iterations=THREADING_MAX_ITERATIONS, max_backtracks=THREADING_MAX_BACKTRACKS,
        noise_std=settings.orbit.noise_std, rng=measurement_rngs.orbit)

    # Correct the turn boundary.
    closure_result = close_trajectory(
        line, reference_twiss, window_length=BOUNDARY_WINDOW, bpm_tol=BPM_TOL,
        max_iterations=BOUNDARY_MAX_ITERATIONS, max_backtracks=BOUNDARY_MAX_BACKTRACKS,
        rcond=BOUNDARY_RCOND, enable_apertures=True,
        noise_std=settings.orbit.noise_std, rng=measurement_rngs.orbit)

    # Adapt the beta steps, snapping to nearby cached points when available.
    workflow = CommissioningWorkflow(line, optics_scan=optics_scan,
        measurement_rngs=measurement_rngs, settings=settings, response_cache=response_cache)

    # Clean the orbit, squeeze to nominal, then polish coupling while correcting Q'.
    result = workflow.run(beta_star_scale=beta_star_scale, co_guess=None)
    twiss, report = result.twiss, result.report
    combined_correction = workflow.combined_correction
    logger.info('101 total: %.1f s', perf_counter()-started)

    # Save the retained machine for independent diagnostics and transmission.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / ('global_machine.json.gz' if report['status'] == 'completed' else 'partial_machine.json.gz')
    line.to_json(output)
    logger.info('Saved %s (%s)', output, report['status'])

    # Local IP stages restore orbit/tunes; the global correction stays on momentum.
    if RUN_IP_CORRECTION and report['status'] == 'completed':
        ip_output, ip_report = run_ip_correction(output, OUTPUT_DIR / 'ip_correction',
                                                REFERENCE_DIR, settings=ip_settings)
        import shutil
        if ip_report['status'] == 'completed':
            output = OUTPUT_DIR / 'final_machine.json.gz'
            shutil.copy2(ip_output, output)
        else:
            logger.warning('IP acceptance failed; candidate saved in %s, global input retained', ip_output)
            (OUTPUT_DIR / 'final_machine.json.gz').unlink(missing_ok=True)
    elif report['status'] == 'completed':
        import shutil
        final_output = OUTPUT_DIR / 'final_machine.json.gz'
        shutil.copy2(output, final_output)
        output = final_output

    if config.run_off_momentum_optics:
        if report['status'] == 'completed' and ip_report['status'] == 'completed':
            improved, normal_report = run_normal_optics(ip_output,OUTPUT_DIR/'normal_optics',
                REFERENCE_DIR,settings=normal_optics_settings,ip_settings=ip_settings,prepared=normal_prepared)
            if not normal_report['retained_input']:
                shutil.copy2(improved,output)
        else:
            logger.info('Normal optics skipped: earlier correction incomplete',extra={
                'event':'normal_optics_finished','progress':dict(status='not_run',
                    message='Skipped: preceding correction incomplete',retained_input=True)})

    # Analyze independent reloads; retain correction status even if a check fails.
    if RUN_CHECKS:
        check_report = run_checks(output, OUTPUT_DIR / 'checks', settings=check_settings,
                                  correction_status=report['status'], seed=SEED)
        logger.info('101 including checks: %.1f s', perf_counter()-started)

    return SimpleNamespace(line=line, twiss=twiss, report=report, workflow=workflow,
        result=result, combined_correction=combined_correction, output=output,
        reference_twiss=reference_twiss, threading_result=threading_result,
        closure_result=closure_result, measurement_rngs=measurement_rngs,
        ip_report=locals().get('ip_report'), normal_optics_report=locals().get('normal_report'), check_report=locals().get('check_report'))
