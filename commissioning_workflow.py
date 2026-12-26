"""Commission the prepared machine from injection through radiating IP optics."""

import logging
import gc
import shutil
from copy import copy
from dataclasses import asdict, replace
from functools import wraps
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from commissioning_correction import CommissioningCorrection
from correction_knobs import correction_knob_names
from corr_tune import find_stable_twiss
from corr_threading import thread_trajectory, close_trajectory
from orbit_tune_feedback import IPOrbitTuneFeedback
from ip_references import orbit_response_data
from corr_waist import build_waist_correction
from corr_chromatic_dy_and_coupling import (build_chromatic_dy_and_coupling_correction,
                                           skew_preservation_settings, validate_skew_checkpoint)
from corr_chromatic_optics import (build_chromatic_optics_correction,
                                   validate_chromatic_optics_input, validate_chromatic_optics_checkpoint)
from correction_progress import CorrectionProgress, ip_progress, chromatic_optics_progress
from response_cache import fingerprint
from correction_quality import (ip_metrics, record_joint_quality, reloaded_feedback_issues,
                                final_issues, needs_coupling_recovery, recovery_improves,
                                require_finite, warning_issues)
from progress_log import report_json, save_json
from machine_preparation import enable_mean_radiation, load_correction_line, nominal_reference
from optics import correction_twiss, ip_twiss


logger = logging.getLogger(__name__)


class SqueezeIncomplete(RuntimeError):
    """The minimum squeeze step was reached before nominal beta star."""


def _timed(stage):
    """Record the elapsed time even if a stage fails or is interrupted."""
    @wraps(stage)
    def timed_stage(self, *args, **kwargs):
        started = perf_counter()
        try:
            return stage(self, *args, **kwargs)
        finally:
            self.stage_seconds[stage.__name__] = perf_counter() - started

    return timed_stage


class CommissioningWorkflow:
    """Commission a prepared line from first turn through the final IP corrections."""

    def __init__(self, line, *, config, optics_scan, measurement_rngs, settings, response_cache=None,
                 ip_settings=None, joint_fit=None, chromatic_optics_settings=None,
                 ip_prepared=None, chromatic_optics_prepared=None):
        self.line = line
        self.settings = settings
        self.measurement_rngs = measurement_rngs
        self.config = config
        self.ip_settings = ip_settings
        self.joint_fit = joint_fit
        self.chromatic_optics_settings = chromatic_optics_settings
        self.ip_prepared = ip_prepared
        self.chromatic_optics_prepared = chromatic_optics_prepared

        # Express relative reductions as steps in log(beta*) for the adaptive squeeze.
        self.optics_scan = optics_scan
        self.response_cache = response_cache
        self.initial_log_beta_step, self.max_log_beta_step, self.min_log_beta_step = -np.log1p(-np.array(
            [settings.initial_reduction, settings.max_reduction, settings.min_reduction]))
        self.stage_seconds = {}
        self.combined_correction = None
        self.orbit_corrector_strength_weight = settings.orbit.corrector_strength_weight

        # A rejected squeeze step must restore both nominal strengths and correction trims.
        self.correction_knob_names = correction_knob_names(line)
        self.machine_knob_names = optics_scan.knob_names + self.correction_knob_names

    def run(self, *, beta_star_scale, co_guess):
        """Run commissioning from threading through final machine selection.

        Startup failures propagate. Squeeze attempts restore the accepted
        machine before retrying expected failures or propagating other errors.
        """
        self._initialize_run(beta_star_scale)

        # Establish a circulating beam at the starting optics.
        self.thread_trajectory()
        self.close_trajectory()

        # Correct the starting point, squeeze to nominal beta* and tighten coupling.
        self.initial_correction(co_guess)
        self.squeeze()
        self.polish()
        self.global_twiss = self.accepted_twiss
        self.global_metrics = self.accepted_metrics

        # Keep the global machine as a fallback while fitting the IPs.
        self.save_global_checkpoint()
        if self.ready:
            with ip_progress(self.output, self.ip_dir, self.ip_settings, self.joint_fit) as self.ip_report:
                self.prepare_ip()
                self.correct_waist()
                self.correct_chromatic_dy_and_coupling()
            if self.ip_report['status'] != 'completed':
                self._restore_global_checkpoint()

        # Chromatic optics also reports a skipped stage if the input is incomplete.
        self.correct_chromatic_optics()

        # Retry coupling only for warnings on the final retained machine.
        if self.ready:
            warnings = warning_issues(final_issues(self.ip_report, self.chromatic_optics_report))
            if needs_coupling_recovery(warnings):
                self.recover_coupling(warnings)

        self.export_machine()
        return self._finish_run()

    def _initialize_run(self, beta_star_scale):
        """Install the starting optics and reset the results of the previous run."""
        self.run_started = perf_counter()
        self.stage_seconds = {}
        self.status = 'running'
        self.ready = False
        self.output = None

        # Set the initial squeeze step and start a fresh history of attempted points.
        self.beta_star_scale = float(beta_star_scale)
        self.next_log_beta_step = self.initial_log_beta_step
        self.squeeze_history = []
        self.report = dict(initial_beta_factor=self.beta_star_scale, initial={}, attempts=self.squeeze_history,
                           stage_seconds=self.stage_seconds)

        # The last accepted point supplies the rollback settings for each new trial.
        self.accepted_knob_values = None
        self.accepted_twiss = self.accepted_off = self.accepted_metrics = None
        self.global_twiss = self.global_metrics = None
        self.threading_result = self.closure_result = None
        self.orbit_cleanup_result = self.initial_twiss_result = None
        self.initial_correction_result = self.polishing_result = None

        # Keep the IP corrections and their reports available after the run.
        self.ip_orbit_data = None
        self.waist_correction = self.chromatic_dy_and_coupling_correction = None
        self.chromatic_optics_correction = self.ip_report = self.chromatic_optics_report = None
        self.recovery = None

        self.line.set(self.optics_scan.strengths(self.beta_star_scale))

    @_timed
    def thread_trajectory(self):
        cfg = self.config
        self.reference_twiss = self.response_cache.references[self.beta_star_scale]
        self.threading_result = thread_trajectory(
            self.line, self.reference_twiss, section_length=cfg.section_length, bpm_tol=cfg.bpm_tol,
            max_iterations=cfg.threading_max_iterations, max_backtracks=cfg.threading_max_backtracks,
            noise_std=self.settings.orbit.noise_std, rng=self.measurement_rngs.orbit)

    @_timed
    def close_trajectory(self):
        cfg = self.config
        self.closure_result = close_trajectory(
            self.line, self.reference_twiss, window_length=cfg.boundary_window, bpm_tol=cfg.bpm_tol,
            max_iterations=cfg.boundary_max_iterations, max_backtracks=cfg.boundary_max_backtracks,
            rcond=cfg.boundary_rcond, enable_apertures=True,
            noise_std=self.settings.orbit.noise_std, rng=self.measurement_rngs.orbit)

        if getattr(self.line, '_radiation_model', None) == 'mean':
            self.report['one_turn_change'] = dict(threading=self.threading_result.longitudinal,
                                                  closure=self.closure_result.longitudinal)

    @_timed
    def initial_correction(self, co_guess):
        """Find stable optics and meet the on-momentum goals before squeezing."""
        logger.info('Starting global correction at beta scale %g.', self.beta_star_scale,
                    extra={'event': 'workflow_started', 'progress': {'value': self.beta_star_scale}})
        responses = None if self.response_cache is None else self.response_cache.at(self.beta_star_scale)
        self._build_correction(responses, chromaticity=False)
        correction = self.combined_correction

        # Clean the orbit and keep the selected strength penalty throughout the squeeze.
        self.orbit_cleanup_result = correction.orbit_cleanup.run(co_guess=co_guess, require_ready=True)
        weight = self.orbit_cleanup_result.corrector_strength_weight
        if weight is not None:
            self.orbit_corrector_strength_weight = weight

        # Find stable tunes from the cleaned orbit, then correct the on-momentum optics.
        self.initial_twiss_result = find_stable_twiss(
            correction.tune_correction, co_guess=self.orbit_cleanup_result.orbit.particle_on_co,
            tune_step=self.settings.tunes.scan_step, require_stable=True)
        result = self.initial_correction_result = correction.correct(
            twiss=self.initial_twiss_result.twiss, settings=self.settings,
            max_iterations=self.settings.initial_max_iterations,
            orbit_corrector_strength_weight=self.orbit_corrector_strength_weight)

        # The first accepted point supplies the starting orbit and rollback settings.
        self.report['initial'].update(twiss=self.initial_twiss_result.report, correction=result.report)
        if result.report['status'] == 'interrupted':
            raise KeyboardInterrupt
        if not result.report['on_momentum_ready'] or result.report['status'] in ('failed', 'not_ready'):
            raise ValueError('Initial correction did not meet the on-momentum goals')
        self._retain_machine(result.twiss, result.metrics)

    def _build_correction(self, responses, *, chromaticity):
        """Release the previous response matrices before preparing the current optics."""
        self.combined_correction = None
        gc.collect()
        if responses is None:
            with nominal_reference(self.line, delta_chrom=self.settings.chromaticity.delta_chrom) as reference:
                self.combined_correction = CommissioningCorrection(
                    self.line, reference, measurement_rngs=self.measurement_rngs, settings=self.settings)
        else:
            self.combined_correction = CommissioningCorrection(
                self.line, responses.reference, measurement_rngs=self.measurement_rngs,
                settings=self.settings, responses=responses)
        self.combined_correction.enabled.chromaticity = chromaticity

    def _retain_machine(self, twiss, metrics):
        """Save the knob values and optics of the same accepted machine."""
        self.accepted_knob_values = np.array(self.line.get(self.machine_knob_names))
        self.accepted_twiss = twiss
        self.accepted_metrics = metrics

    @_timed
    def squeeze(self):
        """Lower beta* until nominal optics are reached, retrying rejected steps."""
        line, settings = self.line, self.settings
        attempted = set()
        while self.beta_star_scale > 1.:
            # Propose a smaller beta* without retrying a rejected point from the same start.
            target, log_step, responses = self._propose_squeeze_step(attempted)
            attempted.add(target)
            step = dict(index=len(self.squeeze_history)+1, from_factor=self.beta_star_scale,
                        to_factor=target, log_step=log_step, accepted=False)
            self.squeeze_history.append(step)
            logger.info('SQUEEZE %d: %.8f -> %.8f', step['index'], self.beta_star_scale, target,
                        extra={'event': 'trial_started', 'progress': step})

            started = perf_counter()
            try:
                # Install the proposed optics and prepare the corresponding responses.
                line.set(self.optics_scan.strengths(target))
                self._build_correction(responses, chromaticity=True)

                # Start from the last accepted orbit. Use the new reference momentum for Twiss.
                cleanup = self.combined_correction.orbit_correction.correct(
                    co_guess=self.accepted_twiss.particle_on_co, require_ready=True,
                    corrector_strength_weight=self.orbit_corrector_strength_weight)
                twiss = correction_twiss(line, reference=self.combined_correction.reference_twiss,
                                         co_guess=cleanup.orbit.particle_on_co, chrom=False)

                # Correct the proposed point, including Q' once the on-momentum goals pass.
                result = self.combined_correction.correct(
                    twiss=twiss, settings=settings, max_iterations=settings.max_iterations,
                    orbit_corrector_strength_weight=self.orbit_corrector_strength_weight,
                    max_orbit_failures=settings.max_orbit_failures,
                    max_consecutive_orbit_failures=settings.max_consecutive_orbit_failures)
                step['correction'] = result.report
                status = result.report['status']
                if status == 'interrupted':
                    raise KeyboardInterrupt

                # Advance only when all enabled goals are met.
                if status not in ('failed', 'not_ready') and result.report['all_targets_met']:
                    self._retain_machine(result.twiss, result.metrics)
                    self.beta_star_scale = target
                    step['accepted'] = True
                    attempted.clear()
            except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
                step['error'] = str(error)
                logger.info('Squeeze step failed: %s', error)
            finally:
                # Restore the accepted optics and trims even on an interrupt or unexpected error.
                line.set(self.machine_knob_names, self.accepted_knob_values)
                step['seconds'] = perf_counter() - started

            logger.info('  %s in %.1f s', 'ACCEPTED' if step['accepted'] else 'REJECTED',
                        step['seconds'], extra={'event': 'trial_finished', 'progress': step})
            self._adapt_squeeze_step(step)
        self.status = 'completed'

    def _propose_squeeze_step(self, attempted):
        """Snap to an untried cached point when available, then use the actual log step."""
        log_beta = np.log(self.beta_star_scale)
        log_step = min(self.next_log_beta_step, log_beta)
        target = np.exp(log_beta - log_step)
        responses = None
        if self.response_cache is not None:
            target, responses = self.response_cache.snap(
                target, current_beta_star_scale=self.beta_star_scale, exclude=attempted)
            log_step = log_beta - np.log(target)
        return float(target), float(log_step), responses

    def _adapt_squeeze_step(self, step):
        log_step = step['log_step']
        if step['accepted']:
            self.next_log_beta_step = log_step
            if step['correction']['iterations_attempted'] <= 4:
                self.next_log_beta_step = min(1.5 * log_step, self.max_log_beta_step)
        elif log_step / 2 >= self.min_log_beta_step:
            self.next_log_beta_step = log_step / 2
        else:
            self.status = 'failed'
            logger.error('Minimum beta step reached.', extra={'event': 'run_failed'})
            message = f'Beta squeeze failed at scale {self.beta_star_scale:g}: '
            if 'error' in step:
                raise RuntimeError(message + step['error'])
            if step['correction']['status'] in ('failed', 'not_ready'):
                raise RuntimeError(message + 'destination correction failed')
            raise SqueezeIncomplete(message + 'the next step would be below the minimum allowed')

    @_timed
    def polish(self):
        """Tighten coupling at nominal beta* and keep the final correction endpoint."""
        logger.info('Polishing coupling with Q-prime correction.', extra={'event': 'polishing_started'})

        # Reuse the final optics model, even when commissioning started at nominal beta*.
        correction = self.combined_correction
        correction.enabled.chromaticity = True
        correction.coupling_optimizer.c_minus_tol = self.settings.polishing.c_minus_tol
        self.polishing_result = correction.correct(
            twiss=self.accepted_twiss, settings=self.settings,
            max_iterations=self.settings.polishing.max_iterations, orbit_only_if_needed=True,
            orbit_corrector_strength_weight=self.orbit_corrector_strength_weight)

        # Keep the endpoint even when the tighter goals are missed.
        self.report['polishing'] = self.polishing_result.report
        self._retain_machine(self.polishing_result.twiss, self.polishing_result.metrics)
        status = self.polishing_result.report['status']
        if status == 'interrupted':
            raise KeyboardInterrupt
        self.status = 'completed' if status == 'converged' else 'polishing_incomplete'

        # Report the global result before cycling the line for the IP corrections.
        self.report.update(status=self.status, beta_factor=self.beta_star_scale,
            next_log_step=self.next_log_beta_step, metrics=self.accepted_metrics,
            total_seconds=perf_counter()-self.run_started,
            nominal_reached=self.beta_star_scale == 1. and self.accepted_knob_values is not None,
            chromaticity_checked=self.accepted_metrics['chromaticity_target_met'] is not None,
            ready_for_squeeze=False,
            squeeze_chromaticity_checked=bool(self.squeeze_history),
            accepted_steps=sum(step_report['accepted'] for step_report in self.squeeze_history),
            orbit_corrector_strength_weight=self.orbit_corrector_strength_weight,
            settings=self.settings)
        logger.info('Global correction %s: beta* scale %g, %.1f s.',
                    self.status, self.beta_star_scale, self.report['total_seconds'],
                    extra={'event': 'run_finished', 'progress': self.report})

    @_timed
    def save_global_checkpoint(self):
        for key in ('orbit', 'coupling', 'phase_optics', 'chromaticity'):
            values = self.global_metrics.get(key)
            if values is not None:
                require_finite(values, f'global.{key}')
        self.ready = global_ready(self.report)
        name = 'global_machine.json.gz' if self.ready else 'partial_machine.json.gz'
        self.output = Path(self.config.output_dir) / name
        self.line.to_json(self.output)
        logger.info('Saved %s (%s)', self.output, self.report['status'])

    def _restore_global_checkpoint(self):
        """Return to the global origin and trims after an incomplete IP fit."""
        self.ready = False
        self.line = xt.load(self.output, with_progress=False)
        self.accepted_twiss = self.global_twiss

    @property
    def ip_reference(self):
        return self.ip_prepared[0] if self.ip_prepared is not None else None

    @property
    def ip_dir(self):
        return Path(self.config.output_dir) / 'ip_correction'

    @_timed
    def prepare_ip(self):
        """Cycle the live machine without changing its taper, or resume a recovery checkpoint."""
        if not self.joint_fit.bpm_rdt_limits or not self.joint_fit.feedback.joint:
            raise ValueError('Joint commissioning requires BPM RDT limits and joint orbit/tune checks')
        reference_dir = self.config.reference_dir
        start = self.ip_settings.start
        if self.line is None:
            self.line = load_correction_line(self.output, reference_dir, start=start)
        else:
            self.line.cycle(name_first_element=start, inplace=True)
            enable_mean_radiation(self.line)
        self.ip_orbit_data = orbit_response_data(reference_dir)

    @_timed
    def correct_waist(self):
        """Fit the waist and keep its finite checkpoint even when a target is missed."""
        settings = self.ip_settings
        reference, responses, specs = self.ip_prepared
        initial = ip_twiss(self.line, reference)
        self.ip_report['before'] = ip_metrics(initial, reference)
        started = perf_counter()
        feedback = IPOrbitTuneFeedback(self.line, reference, initial, self.ip_orbit_data,
                                       settings=settings.waist_feedback)
        correction = self.waist_correction = build_waist_correction(
            self.line, reference, feedback, initial, settings=settings,
            response=responses['waist'], spec=specs['waist'])
        progress = CorrectionProgress('waist', self.ip_dir, self.ip_report)
        outcome = correction.correct(report=progress.record_iteration)
        progress.record_result(outcome, elapsed_s=perf_counter()-started)
        self.line.to_json(self.ip_dir/'after_waist.json.gz')
        save_json(self.ip_dir/'waist_trims.json', correction.trim_report())
        progress.finish_ip_stage()

    @_timed
    def correct_chromatic_dy_and_coupling(self):
        """Finish the IP checkpoint and report absolute limits after reloading it."""
        waist = self.ip_report['history'][0]
        require_finite(waist['metrics'], 'waist')
        require_finite(waist['objective'], 'waist objective')
        progress = CorrectionProgress('chromatic_dy_and_coupling', self.ip_dir, self.ip_report)
        self.chromatic_dy_and_coupling_correction, candidate, outcome = self._fit_chromatic_dy_and_coupling(
            self.line, self.ip_dir, progress.record_iteration, baseline=self.waist_correction.last_twiss)
        row = progress.record_result(outcome)
        record_joint_quality(self.ip_report, self.ip_settings, self.joint_fit)
        progress.finish_ip_stage()
        result = self.ip_dir/'corrected_machine.json.gz'
        shutil.copy2(candidate, result)
        metrics = row['metrics']
        failures = row['acceptance_failures']
        accepted = not failures and not self.ip_report['issues'] and all(
            step['target_met'] for step in self.ip_report['history'])
        self.ip_report.update(status='completed', accepted=accepted, targets_met=accepted, after=metrics,
                              output=str(result), acceptance_failures=failures,
                              synchrobetatron_tune_residual=float(
                                  metrics['qx'] - int(self.ip_reference.twiss.qx) - 2.2*abs(metrics['qs'])))
        self._accept_ip_checkpoint(result, metrics, self.chromatic_dy_and_coupling_correction)

    def _fit_chromatic_dy_and_coupling(self, line, output, report, *, baseline):
        """Use the same fit and checkpoint checks for commissioning and the recovery retry."""
        started = perf_counter()
        reference, responses, specs = self.ip_prepared
        stage = 'chromatic_dy_and_coupling'
        feedback = IPOrbitTuneFeedback(line, reference, baseline, self.ip_orbit_data,
                                       settings=self.joint_fit.feedback)
        guard = skew_preservation_settings(self.ip_settings, ip_metrics(baseline, reference))
        correction = build_chromatic_dy_and_coupling_correction(
            line, reference, feedback, guard, self.joint_fit, response=responses[stage], spec=specs[stage])
        before = correction.metrics()
        result = correction.correct(report=report).copy()
        candidate = output/'after_joint_skew.json.gz'
        line.to_json(candidate)
        save_json(output/'joint_skew_trims.json', correction.trim_report())
        result.update(validate_skew_checkpoint(correction, candidate, self.ip_settings))
        result.update(before=before, response=fingerprint(specs[stage]), elapsed_s=perf_counter()-started,
                      waist_preservation_limits=dict(max_ip_alpha=guard.waist_alpha_tolerance,
                          max_ip_beta_relative_error=guard.waist_beta_relative_tolerance))
        require_finite(result['metrics'], stage)
        require_finite(result['objective'], 'chromatic Dy and coupling objective')
        return correction, candidate, result

    def _accept_ip_checkpoint(self, path, metrics, correction):
        """Keep the live scan together with the quality metrics from the reload."""
        self._retain_machine(correction.last_twiss, metrics)
        self.output = path
        self.accepted_off = correction.last_off

    @_timed
    def correct_chromatic_optics(self):
        """Keep the accepted IP machine unless the serialized candidate passes validation."""
        if not self.ready:
            logger.info('Chromatic optics skipped: earlier correction incomplete', extra={
                'event': 'chromatic_optics_finished', 'progress': dict(
                    status='not_run', message='Skipped: preceding correction incomplete', retained_input=True)})
            return
        settings = self.chromatic_optics_settings
        settings.validate()
        waist = self.ip_report.get('waist_reference', self.ip_report['history'][-1]['before'])
        if (self.joint_fit is None or waist is None
                or tuple(settings.momentum_offsets) != tuple(self.ip_settings.momentum_offsets)):
            raise ValueError('Chromatic optics requires the skew fit, waist metrics and matching IP momentum offsets')
        output = Path(self.config.output_dir)/'normal_optics'
        correction = None
        retained = True
        try:
            with chromatic_optics_progress(self.output, output, settings, self.ip_settings) as progress:
                report = self.chromatic_optics_report = progress.report
                reference, spec, response, path = self.chromatic_optics_prepared
                report['cache'] = str(path)
                feedback = IPOrbitTuneFeedback(self.line, reference, self.accepted_twiss, self.ip_orbit_data,
                                               settings=self.joint_fit.feedback)
                correction = self.chromatic_optics_correction = build_chromatic_optics_correction(
                    self.line, reference, feedback, settings, self.ip_settings, response=response, spec=spec,
                    waist=waist, joint_fit=self.joint_fit, initial_off=self.accepted_off)
                report.update(joint_fit=asdict(self.joint_fit), taper_preserved=True)
                validate_chromatic_optics_input(correction, report)
                progress.start_optics()
                fit = correction.correct(report=progress.record_iteration)
                progress.record_result(fit)
                require_finite(fit['objective'], 'chromatic optics objective')
                if not fit['accepted_steps']:
                    progress.retain_input()
                    return
                candidate = output/'normal_candidate.json.gz'
                self.line.to_json(candidate)
                save_json(output/'normal_trims.json', correction.trim_report())
                progress.validating_optics()
                check = validate_chromatic_optics_checkpoint(correction, candidate)
                progress.checked_optics(check)
                if check['failures']:
                    progress.retain_input(candidate, check['failures'])
                    return

                result = output/'corrected_machine.json.gz'
                issues = correction.issues(check['metrics'])
                shutil.copy2(candidate, result)
                progress.finish_optics(result, check, issues)
                self._accept_ip_checkpoint(result, check['metrics'], correction)
                retained = False
        finally:
            if retained:
                # Restore the full machine, even if construction failed before the first reading.
                self.line.set(self.machine_knob_names, self.accepted_knob_values)
                if correction is not None:
                    correction.retain(correction.entrance)
                    correction.restore()  # Include the orbit and tune correction snapshots.

    @_timed
    def recover_coupling(self, warnings):
        """Retry coupling, refit the IP and repeat chromatic optics if enabled."""
        directory = Path(self.config.output_dir)/'recovery'
        recovery = self.recovery = SimpleNamespace(before=warnings, after=None, accepted=False)
        logger.info('Retrying chromatic Dy and coupling from the saved waist with %d final warnings.', len(warnings),
                    extra={'event': 'recovery_started'})

        # Share prepared responses. Keep the trial machine and stage timings separate.
        trial = copy(self)
        trial.stage_seconds = {}
        trial.config = replace(self.config, output_dir=directory)
        trial.joint_fit = replace(self.joint_fit, bpm_repair_fractions=(.5, .75, 1.))
        trial.line = trial.chromatic_optics_correction = trial.chromatic_optics_report = None
        try:
            trial.output = trial.retry_chromatic_dy_and_coupling(
                self.ip_dir/'after_waist.json.gz', directory/'initial_skew')
            with ip_progress(trial.output, trial.ip_dir, trial.ip_settings, trial.joint_fit,
                             waist_reference=self.ip_report['history'][-1]['before']) as trial.ip_report:
                trial.prepare_ip()
                trial.correct_waist()
                trial.correct_chromatic_dy_and_coupling()
            if trial.ip_report['status'] != 'completed':
                raise ValueError('Recovery IP correction incomplete')
            skew = trial.ip_report['history'][-1]
            if any(i.get('observable') in ('orbit_rms_m', 'tune_error') for i in skew.get('issues', [])):
                raise ValueError('Recovery refit failed orbit or tune validation after reload')
            trial.correct_chromatic_optics()
            recovery.after = warning_issues(final_issues(trial.ip_report, trial.chromatic_optics_report))
            recovery.accepted = recovery_improves(warnings, recovery.after)
        except Exception as error:
            recovery.error = repr(error)
            logger.exception('Coupling recovery failed, retaining the original machine.')
        if recovery.accepted:
            for name in ('line', 'output', 'accepted_twiss', 'accepted_off', 'accepted_metrics', 'accepted_knob_values',
                         'ip_orbit_data', 'waist_correction', 'chromatic_dy_and_coupling_correction',
                         'chromatic_optics_correction', 'ip_report', 'chromatic_optics_report'):
                setattr(self, name, getattr(trial, name))
        self.report['recovery'] = report_json(vars(recovery))
        directory.mkdir(parents=True, exist_ok=True)
        save_json(directory/'progress.json', self.report['recovery'])
        logger.info('Coupling recovery %s.', 'accepted' if recovery.accepted else 'discarded',
                    extra={'event': 'recovery_finished', 'progress': self.report['recovery']})

    def retry_chromatic_dy_and_coupling(self, waist, output):
        """Retry from the saved waist on a separate machine before refitting the IP."""
        progress = CorrectionProgress.retry(output)
        reference = self.ip_reference
        line = load_correction_line(waist, reference.reference_dir, start=reference.twiss.name[0])
        _, candidate, row = self._fit_chromatic_dy_and_coupling(
            line, output, progress.record_iteration, baseline=ip_twiss(line, reference))
        progress.finish_retry(row, self.joint_fit, waist, candidate)
        if reloaded_feedback_issues(row):
            raise ValueError('Recovery chromatic Dy and coupling failed orbit or tune validation after reload')
        return candidate

    @_timed
    def export_machine(self):
        final = Path(self.config.output_dir)/'final_machine.json.gz'
        if self.ready:
            shutil.copy2(self.output, final)
            self.output = final
        else:
            final.unlink(missing_ok=True)

    def _finish_run(self):
        self.report['total_seconds'] = perf_counter() - self.run_started
        logger.info('Workflow timing [s]: %s', ', '.join(
            f'{name} {elapsed:.1f}' for name, elapsed in self.stage_seconds.items()))
        return SimpleNamespace(twiss=self.accepted_twiss, beta_star_scale=self.beta_star_scale,
            report=self.report, ip_report=self.ip_report, chromatic_optics_report=self.chromatic_optics_report,
            output=self.output)


def global_ready(report):
    if report.get('polishing', {}).get('status') in ('failed', 'not_ready'):
        return False
    if report['status'] == 'completed':
        return report.get('nominal_reached', True)
    return (report['status'] == 'polishing_incomplete'
            and report.get('nominal_reached', False)
            and report['polishing']['status'] in ('iteration_limit', 'stalled'))
