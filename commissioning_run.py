"""Reusable entry point for the constants-configured commissioning script."""
from dataclasses import dataclass
import logging
import shutil
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from machine_preparation import prepare_machine
from corr_threading import thread_trajectory, close_trajectory
from commissioning_settings import make_commissioning_settings
from response_cache import OpticsResponseCache
from commissioning_workflow import CommissioningWorkflow, SqueezeIncomplete
from radiation_tools import save_json, report_json
from correction_quality import require_finite, warning_issues
from optics_scan import OpticsScan
from progress_log import start_progress_log
from corr_ip import IPSettings, plan_ip_correction, run_ip_correction
from corr_joint_ip import commissioning_ip_settings, commissioning_joint_fit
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
    use_joint_ip: bool = False  # Preserve existing callers. 101 opts in explicitly.


def run_commissioning(config, *, settings=None, ip_settings=None, check_settings=None, normal_optics_settings=None):
    """Run the same correction as 101, exposing retained intermediate objects."""
    if config.run_off_momentum_optics and not config.run_ip_correction:
        raise ValueError('Normal off-momentum optics requires IP correction')
    settings = settings or make_commissioning_settings()
    joint = config.run_ip_correction and config.use_joint_ip
    ip_settings = ip_settings or (commissioning_ip_settings() if joint else IPSettings())
    joint_fit = commissioning_joint_fit(settings) if joint else None
    check_settings = check_settings or CheckSettings()
    normal_optics_settings = normal_optics_settings or NormalOpticsSettings()
    if joint:
        offsets = ip_settings.momentum_offsets
        bounds = {d for d, _, _ in joint_fit.bpm_rdt_limits}
        if not offsets or any(abs(d) not in bounds or d == 0 for d in offsets):
            raise ValueError('Joint IP requires nonzero offsets covered by the BPM RDT limits')
        if config.run_off_momentum_optics and tuple(offsets) != tuple(normal_optics_settings.momentum_offsets):
            raise ValueError('Joint IP and normal optics must use matching momentum offsets')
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
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # A previous invocation must never confer tracking eligibility on this run.
    (OUTPUT_DIR/'final_machine.json.gz').unlink(missing_ok=True)
    save_json(OUTPUT_DIR/'correction_quality.json', dict(status='running', tracking_ready=False))
    try:
        if RUN_IP_CORRECTION:
            plan_ip_correction(ip_settings, joint=joint)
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
        # Chromaticity can be unmeasured when the preceding goals were missed.
        for key in ('orbit', 'coupling', 'phase_optics', 'chromaticity'):
            values = report.get('metrics', {}).get(key)
            if values is not None:
                require_finite(values, f'global.{key}')
        logger.info('101 total: %.1f s', perf_counter()-started)

        # Save the retained machine for independent diagnostics and transmission.
        output = OUTPUT_DIR / ('global_machine.json.gz' if global_ready(report, joint) else 'partial_machine.json.gz')
        line.to_json(output)
        logger.info('Saved %s (%s)', output, report['status'])

        output, ip_report, normal_report = finish_correction(
            output, report, config, ip_settings=ip_settings, joint_fit=joint_fit,
            normal_optics_settings=normal_optics_settings,
            normal_prepared=normal_prepared if config.run_off_momentum_optics else None)

        quality = publish_quality(OUTPUT_DIR, report, ip_report, normal_report, output)
    except Exception as error:
        publish_failure(OUTPUT_DIR, error)
        raise

    # Analyze independent reloads; retain correction status even if a check fails.
    if RUN_CHECKS and quality['tracking_ready']:
        check_report = run_checks(output, OUTPUT_DIR / 'checks', settings=check_settings,
                                  correction_status=report['status'], seed=SEED)
        logger.info('101 including checks: %.1f s', perf_counter()-started)

    return SimpleNamespace(line=line, twiss=twiss, report=report, workflow=workflow,
        result=result, combined_correction=combined_correction, output=output,
        optics_scan=optics_scan, response_cache=response_cache,
        reference_twiss=reference_twiss, threading_result=threading_result,
        closure_result=closure_result, measurement_rngs=measurement_rngs,
        quality=quality, ip_report=ip_report, normal_optics_report=normal_report, check_report=locals().get('check_report'))


def finish_correction(global_output, report, config, *, ip_settings, joint_fit,
                      normal_optics_settings, normal_prepared):
    """Export a usable checkpoint even if one or more quality targets were missed."""
    output = Path(global_output)
    directory = Path(config.output_dir)
    final = directory/'final_machine.json.gz'
    ip_report = normal_report = None
    accepted = global_ready(report, joint_fit is not None)
    if accepted and config.run_ip_correction:
        candidate, ip_report = run_ip_correction(
            output, directory/'ip_correction', config.reference_dir,
            settings=ip_settings, joint_fit=joint_fit)
        accepted = ip_report['status'] == 'completed'
        if accepted:
            output = candidate
        else:
            logger.warning('IP acceptance failed; candidate saved in %s, global input retained', candidate)

    if config.run_off_momentum_optics:
        if accepted:
            improved, normal_report = run_normal_optics(
                output, directory/'normal_optics', config.reference_dir,
                settings=normal_optics_settings, ip_settings=ip_settings, prepared=normal_prepared,
                joint_fit=joint_fit, waist_metrics=ip_report['history'][-1]['before'] if joint_fit else None)
            if normal_report.get('status') == 'failed':
                raise RuntimeError('Normal optics failed')
            if not normal_report['retained_input']:
                output = improved
        else:
            logger.info('Normal optics skipped: earlier correction incomplete',extra={
                'event':'normal_optics_finished','progress':dict(status='not_run',
                    message='Skipped: preceding correction incomplete',retained_input=True)})

    if accepted:
        shutil.copy2(output, final)
        output = final
    else:
        final.unlink(missing_ok=True)
    return output, ip_report, normal_report


def global_ready(report, joint):
    if report.get('polishing', {}).get('status') in ('failed', 'not_ready'):
        return False
    if report['status'] == 'completed':
        return report.get('nominal_reached', True)
    return (joint and report['status'] == 'polishing_incomplete'
            and report.get('nominal_reached', False)
            and report['polishing']['status'] in ('iteration_limit', 'stalled'))


def publish_failure(directory, error):
    status = 'squeeze_incomplete' if isinstance(error, SqueezeIncomplete) else 'failed'
    (directory/'final_machine.json.gz').unlink(missing_ok=True)
    return write_quality(directory, dict(status=status, tracking_ready=False,
        targets_met=False, error=str(error), issues=[]))


def publish_quality(directory, report, ip_report, normal_report, output):
    issues = list((ip_report or {}).get('issues', []))
    if report['status'] == 'polishing_incomplete':
        metrics = report.get('metrics', {})
        missed = [key for key in ('orbit_ready', 'coupling_target_met', 'optics_target_met',
                  'tune_target_met', 'chromaticity_target_met') if metrics.get(key) is not None and not metrics[key]]
        issues.insert(0, dict(stage='polishing', message=report['polishing']['status'],
                              missed=missed, metrics=metrics))
    ready = output == directory/'final_machine.json.gz' and output.is_file()
    status = 'completed' if ready else 'incomplete'
    if (report.get('polishing', {}).get('status') in ('failed', 'not_ready')
            or any(stage and stage.get('status') == 'failed'
                   for stage in (report, ip_report, normal_report))):
        return publish_failure(directory, RuntimeError('Correction failed on the retained machine'))
    return write_quality(directory, dict(status=status, tracking_ready=ready,
        targets_met=ready and not issues, issues=issues,
        final_issues=(normal_report or {}).get('issues',
            ((ip_report or {}).get('history') or [{}])[-1].get('issues', [])),
        output=str(output) if ready else None))


def write_quality(directory, quality):
    quality['warnings'] = warning_issues(quality['issues'])
    quality['final_warnings'] = warning_issues(quality.get('final_issues', []))
    quality = report_json(quality)
    save_json(directory/'correction_quality.json', quality)
    logger.info('Correction %s, tracking ready=%s, %d issues, %d warnings', quality['status'],
        quality['tracking_ready'], len(quality['issues']), len(quality['warnings']),
        extra={'event':'correction_quality','progress':quality})
    return quality
