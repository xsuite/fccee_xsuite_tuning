"""Reusable entry point for the constants-configured commissioning script."""
from dataclasses import InitVar, dataclass
import logging
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from machine_preparation import prepare_machine
from commissioning_radiation import GLOBAL_RESPONSES, apply_fixed_taper
from reference_optics import lattice_digest
from commissioning_settings import make_commissioning_settings
from response_cache import OpticsResponseCache
from commissioning_workflow import CommissioningWorkflow, SqueezeIncomplete, global_ready
from radiation_tools import save_json, report_json
from correction_quality import final_issues, warning_issues
from optics_scan import OpticsScan
from progress_log import start_progress_log
from corr_ip import IPSettings, plan_ip_correction
from corr_joint_ip import commissioning_ip_settings, commissioning_joint_fit
from corr_chromatic_optics import ChromaticOpticsSettings, plan_chromatic_optics
from ip_references import load_ip_references, load_chromatic_optics_references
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
    run_chromatic_optics: bool = False
    section_length: float = 2000.
    bpm_tol: float = 50e-6
    threading_max_iterations: int = 5
    threading_max_backtracks: int = 4
    boundary_window: float = 2000.
    boundary_max_iterations: int = 30
    boundary_max_backtracks: int = 10
    boundary_rcond: float = 1e-10
    use_joint_ip: bool = False  # Preserve existing callers. 101 opts in explicitly.
    run_off_momentum_optics: InitVar[bool | None] = None  # Older campaign configurations.

    def __post_init__(self, run_off_momentum_optics):
        if run_off_momentum_optics is not None:
            if self.run_chromatic_optics and not run_off_momentum_optics:
                raise ValueError('Conflicting chromatic optics switches')
            object.__setattr__(self, 'run_chromatic_optics', run_off_momentum_optics)


def run_commissioning(config, *, settings=None, ip_settings=None, check_settings=None,
                      chromatic_optics_settings=None, normal_optics_settings=None):
    """Run the same correction as 101, exposing retained intermediate objects."""
    if config.run_chromatic_optics and not config.run_ip_correction:
        raise ValueError('Chromatic optics requires IP correction')
    settings = settings or make_commissioning_settings()
    joint = config.run_ip_correction and config.use_joint_ip
    ip_settings = ip_settings or (commissioning_ip_settings() if joint else IPSettings())
    joint_fit = commissioning_joint_fit(settings) if joint else None
    check_settings = check_settings or CheckSettings()
    if normal_optics_settings is not None and chromatic_optics_settings is not None:
        raise ValueError('Supply only chromatic_optics_settings')
    chromatic_optics_settings = chromatic_optics_settings or normal_optics_settings or ChromaticOpticsSettings()
    if joint:
        offsets = ip_settings.momentum_offsets
        bounds = {d for d, _, _ in joint_fit.bpm_rdt_limits}
        if not offsets or any(abs(d) not in bounds or d == 0 for d in offsets):
            raise ValueError('Joint IP requires nonzero offsets covered by the BPM RDT limits')
        if config.run_chromatic_optics and tuple(offsets) != tuple(chromatic_optics_settings.momentum_offsets):
            raise ValueError('Joint IP and chromatic optics must use matching momentum offsets')
    REFERENCE_DIR = Path(config.reference_dir)
    INPUT = Path(config.input_file) if config.input_file is not None else REFERENCE_DIR / 'optics/fccee_z_lcc_nominal.json'
    OPTICS_DIR = Path(config.optics_dir) if config.optics_dir is not None else REFERENCE_DIR / 'optics'
    RESPONSE_DIR = Path(config.response_dir) if config.response_dir is not None else REFERENCE_DIR / GLOBAL_RESPONSES
    SEED, START, OUTPUT_DIR = config.seed, config.start, Path(config.output_dir)
    RUN_IP_CORRECTION, RUN_CHECKS = config.run_ip_correction, config.run_checks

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
    started = perf_counter()
    ip_prepared = chromatic_optics_prepared = None
    try:
        if RUN_IP_CORRECTION:
            ip_grid = REFERENCE_DIR / GLOBAL_RESPONSES
            if (RESPONSE_DIR.resolve() != ip_grid.resolve()
                    and lattice_digest(RESPONSE_DIR/'taper.json') != lattice_digest(ip_grid/'taper.json')):
                raise ValueError('Global and IP references need the same fixed taper')
            plan_ip_correction(ip_settings, joint=joint)
            ip_prepared = load_ip_references(REFERENCE_DIR, ip_settings, joint=joint)
        if config.run_chromatic_optics:
            plan_chromatic_optics()
            # Fail early on missing/incompatible caches, before the global correction.
            try:
                chromatic_optics_prepared = load_chromatic_optics_references(
                    REFERENCE_DIR, chromatic_optics_settings, ip_settings, ip_prepared[0])
            except Exception as error:
                logger.exception('Chromatic optics preparation check failed',extra={
                    'event':'chromatic_optics_finished','progress':dict(status='failed',
                        message='Required chromatic optics preparation is unavailable',error=repr(error))})
                raise
        if RUN_CHECKS:
            check_settings.validate()
            plan_checks()

        optics_scan = OpticsScan(OPTICS_DIR)
        response_cache = OpticsResponseCache(RESPONSE_DIR)
        response_cache.load_references(INPUT, START, optics_scan, settings)
        beta_star_scale = float(optics_scan.beta_star_scales.max())
        if beta_star_scale not in response_cache.references:
            raise ValueError('Missing initial optics in the prepared response grid')

        line = prepare_machine(INPUT, seed=SEED, start=START)
        if not np.array_equal(line.get_table().name, response_cache.references[beta_star_scale].name):
            raise ValueError('Machine and prepared BPM/element order differ')
        apply_fixed_taper(line, RESPONSE_DIR, response_cache.lattice_digest)
        workflow = CommissioningWorkflow(line, optics_scan=optics_scan,
            measurement_rngs=measurement_rngs, settings=settings, response_cache=response_cache,
            config=config, ip_settings=ip_settings, joint_fit=joint_fit,
            chromatic_optics_settings=chromatic_optics_settings,
            ip_prepared=ip_prepared, chromatic_optics_prepared=chromatic_optics_prepared)
        result = workflow.run(beta_star_scale=beta_star_scale, co_guess=None)
        report, output = result.report, result.output
        ip_report, chromatic_optics_report = result.ip_report, result.chromatic_optics_report
        quality = publish_quality(OUTPUT_DIR, report, ip_report, chromatic_optics_report, output)
    except Exception as error:
        publish_failure(OUTPUT_DIR, error)
        raise

    logger.info('101 total: %.1f s', perf_counter()-started)
    # Analyze independent reloads; retain correction status even if a check fails.
    if RUN_CHECKS and quality['tracking_ready']:
        check_report = run_checks(output, OUTPUT_DIR / 'checks', settings=check_settings,
                                  correction_status=report['status'], seed=SEED)
        logger.info('101 including checks: %.1f s', perf_counter()-started)

    return SimpleNamespace(line=workflow.line, twiss=result.twiss, report=report, workflow=workflow,
        global_twiss=workflow.global_twiss, waist_correction=workflow.waist_correction,
        chromatic_dy_and_coupling_correction=workflow.chromatic_dy_and_coupling_correction,
        chromatic_optics_correction=workflow.chromatic_optics_correction,
        result=result, combined_correction=workflow.combined_correction, output=output,
        optics_scan=optics_scan, response_cache=response_cache,
        reference_twiss=workflow.reference_twiss, threading_result=workflow.threading_result,
        closure_result=workflow.closure_result, measurement_rngs=measurement_rngs,
        quality=quality, ip_report=ip_report, chromatic_optics_report=chromatic_optics_report,
        normal_optics_report=chromatic_optics_report,  # Older campaign scripts.
        check_report=locals().get('check_report'))


def publish_failure(directory, error):
    status = 'squeeze_incomplete' if isinstance(error, SqueezeIncomplete) else 'failed'
    (directory/'final_machine.json.gz').unlink(missing_ok=True)
    return write_quality(directory, dict(status=status, tracking_ready=False,
        targets_met=False, error=str(error), issues=[]))


def publish_quality(directory, report, ip_report, chromatic_optics_report, output):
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
                   for stage in (report, ip_report, chromatic_optics_report))):
        return publish_failure(directory, RuntimeError('Correction failed on the retained machine'))
    return write_quality(directory, dict(status=status, tracking_ready=ready,
        targets_met=ready and not issues, issues=issues,
        final_issues=final_issues(ip_report, chromatic_optics_report),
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
