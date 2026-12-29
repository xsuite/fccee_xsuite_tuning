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

from fccee_tuning.commissioning.commissioning_correction import CommissioningCorrection
from fccee_tuning.machine.correction_knobs import correction_knob_names
from fccee_tuning.corrections.corr_tune import find_stable_twiss
from fccee_tuning.corrections.corr_threading import thread_trajectory, close_trajectory
from fccee_tuning.corrections.orbit_tune_feedback import IPOrbitTuneFeedback
from fccee_tuning.responses.ip_references import orbit_response_data
from fccee_tuning.corrections.corr_waist import build_waist_correction
from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import build_chromatic_dy_and_coupling_correction
from fccee_tuning.corrections.corr_chromatic_optics import build_chromatic_optics_correction
from fccee_tuning.commissioning.correction_progress import (
    CorrectionProgress, ip_event, ip_progress, chromatic_optics_progress)
from fccee_tuning.responses.response_cache import fingerprint
from fccee_tuning.commissioning.correction_quality import (
    ip_metrics, record_joint_quality, reloaded_feedback_issues, final_issues,
    needs_coupling_recovery, recovery_improves, require_finite, warning_issues)
from fccee_tuning.progress_log import report_json, save_json
from fccee_tuning.machine.machine_preparation import load_correction_line
from fccee_tuning.machine.optics import correction_twiss, ip_twiss


logger = logging.getLogger(__name__)


class SqueezeIncomplete(RuntimeError):
    """The smallest available step missed its goals before reaching nominal beta*."""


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

    def __init__(self, line, *, config, optics_scan, measurement_rngs, settings, response_cache,
                 ip_settings=None, skew_settings=None, chromatic_optics_settings=None,
                 ip_prepared=None, chromatic_optics_prepared=None):
        self.line = line
        self.settings = settings
        self.measurement_rngs = measurement_rngs
        self.config = config
        self.ip_settings = ip_settings
        self.skew_settings = skew_settings
        self.chromatic_optics_settings = chromatic_optics_settings
        self.ip_prepared = ip_prepared
        self.chromatic_optics_prepared = chromatic_optics_prepared

        # Express relative reductions as steps in log(beta*) for the adaptive squeeze.
        self.optics_scan = optics_scan
        self.response_cache = response_cache
        self.initial_log_beta_step = -np.log1p(-settings.initial_reduction)
        self.max_log_beta_step = -np.log1p(-settings.max_reduction)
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
            self.correct_waist_and_skew()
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
        self.accepted_twiss = self.accepted_off_momentum_twiss = self.accepted_metrics = None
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

        # Start with on-momentum correction at the initial optics.
        responses = self.response_cache.at(self.beta_star_scale)
        correction = self.combined_correction = CommissioningCorrection(
            line=self.line, reference_twiss=responses.reference_twiss, measurement_rngs=self.measurement_rngs,
            settings=self.settings, responses=responses)

        # Clean the orbit and keep the selected strength penalty throughout the squeeze.
        self.orbit_cleanup_result = correction.orbit_cleanup.run(co_guess=co_guess, require_ready=True)
        weight = self.orbit_cleanup_result.corrector_strength_weight
        if weight is not None:
            self.orbit_corrector_strength_weight = weight

        # Find stable tunes from the cleaned orbit, then correct the on-momentum optics.
        self.initial_twiss_result = find_stable_twiss(
            correction.tune_correction, co_guess=self.orbit_cleanup_result.orbit_reading.particle_on_co,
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
        self._retain_machine(twiss=result.twiss, metrics=result.metrics)

    def _retain_machine(self, twiss, metrics):
        """Save the knob values and optics of the same accepted machine."""
        self.accepted_knob_values = np.array(self.line.get(self.machine_knob_names))
        self.accepted_twiss = twiss
        self.accepted_metrics = metrics

    @_timed
    def squeeze(self):
        """Lower beta* until nominal optics are reached, retrying rejected steps."""
        line, settings = self.line, self.settings
        grid = self.response_cache.beta_star_scales
        candidates = grid[grid < self.beta_star_scale]
        while self.beta_star_scale > 1.:
            # Choose the nearest prepared point and record the actual step in log(beta*).
            log_beta = np.log(self.beta_star_scale)
            proposed = np.exp(max(0., log_beta - self.next_log_beta_step))
            target = float(min(candidates, key=lambda beta: abs(beta - proposed)))
            log_step = float(log_beta - np.log(target))
            responses = self.response_cache.at(target)
            step = dict(index=len(self.squeeze_history)+1, from_factor=self.beta_star_scale,
                        to_factor=target, log_step=log_step, accepted=False)
            self.squeeze_history.append(step)
            logger.info('SQUEEZE %d: %.8f -> %.8f', step['index'], self.beta_star_scale, target,
                        extra={'event': 'trial_started', 'progress': step})

            started = perf_counter()
            try:
                # Install the proposed optics and release the previous response matrices.
                line.set(self.optics_scan.strengths(target))
                self.combined_correction = None
                gc.collect()

                # Build the correction at this point and enable chromaticity correction.
                self.combined_correction = CommissioningCorrection(
                    line=line, reference_twiss=responses.reference_twiss, measurement_rngs=self.measurement_rngs,
                    settings=settings, responses=responses)
                self.combined_correction.enabled.chromaticity = True

                # Start from the last accepted orbit. Use the new reference momentum for Twiss.
                cleanup = self.combined_correction.orbit_correction.correct(
                    co_guess=self.accepted_twiss.particle_on_co, require_ready=True,
                    corrector_strength_weight=self.orbit_corrector_strength_weight)
                twiss = correction_twiss(line=line, reference_twiss=self.combined_correction.reference_twiss,
                                         co_guess=cleanup.orbit_reading.particle_on_co, chrom=False)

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
                    self._retain_machine(twiss=result.twiss, metrics=result.metrics)
                    self.beta_star_scale = target
                    step['accepted'] = True
            except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
                step['error'] = str(error)
                logger.info('Squeeze step failed: %s', error)
            finally:
                # Restore the accepted optics and trims even on an interrupt or unexpected error.
                line.set(self.machine_knob_names, self.accepted_knob_values)
                step['seconds'] = perf_counter() - started

            logger.info('  %s in %.1f s', 'ACCEPTED' if step['accepted'] else 'REJECTED',
                        step['seconds'], extra={'event': 'trial_finished', 'progress': step})

            # Grow easy steps. After advancing, all lower prepared points are eligible again.
            if step['accepted']:
                candidates = grid[grid < target]
                self.next_log_beta_step = log_step
                if step['correction']['iterations_attempted'] <= 4:
                    self.next_log_beta_step = min(1.5 * log_step, self.max_log_beta_step)
            else:
                # Retry midway in log(beta*), strictly between the accepted and rejected points.
                candidates = candidates[candidates > target]
                if candidates.size == 0:
                    self._raise_squeeze_failure(step)
                self.next_log_beta_step = log_step / 2
        self.status = 'completed'

    def _raise_squeeze_failure(self, step):
        self.status = 'failed'
        message = (f'Beta squeeze failed at scale {self.beta_star_scale:g}: '
                   f'no prepared point between {self.beta_star_scale:g} and {step["to_factor"]:g}')
        logger.error(message, extra={'event': 'run_failed'})
        if 'error' in step:
            raise RuntimeError(f"{message}. {step['error']}")
        if step['correction']['status'] in ('failed', 'not_ready'):
            raise RuntimeError(message + '. Destination correction failed')
        raise SqueezeIncomplete(message)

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
        self._retain_machine(
            twiss=self.polishing_result.twiss, metrics=self.polishing_result.metrics)
        status = self.polishing_result.report['status']
        if status == 'interrupted':
            raise KeyboardInterrupt
        self.status = 'completed' if status == 'converged' else 'polishing_incomplete'

        # Report the global result before the IP corrections.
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
        """Restore the global trims after an incomplete IP fit."""
        self.ready = False
        self.line = xt.load(self.output, with_progress=False)
        self.accepted_twiss = self.global_twiss

    @property
    def ip_reference(self):
        return self.ip_prepared[0] if self.ip_prepared is not None else None

    @property
    def ip_dir(self):
        return Path(self.config.output_dir) / 'ip_correction'

    def correct_waist_and_skew(self, *, waist_reference=None):
        """Use the same IP sequence on the first pass and after coupling recovery."""
        with ip_progress(self.output, self.ip_dir, self.ip_settings, self.skew_settings,
                         waist_reference=waist_reference) as self.ip_report:
            self.prepare_ip()
            self.correct_waist()
            self.correct_chromatic_dy_and_coupling()

    @_timed
    def prepare_ip(self):
        """Keep the live machine at the septum or resume a recovery checkpoint."""
        if not self.skew_settings.feedback.joint:
            raise ValueError('Joint commissioning requires joint orbit/tune checks')
        reference_dir = self.config.reference_dir
        if self.line is None:
            self.line = load_correction_line(
                path=self.output, reference_dir=reference_dir, start=self.ip_reference.twiss.name[0])
        self.ip_orbit_data = orbit_response_data(reference_dir)

    @_timed
    def correct_waist(self):
        """Fit the waist and keep its finite checkpoint even when a target is missed."""
        settings = self.ip_settings
        reference, responses, response_specs = self.ip_prepared
        incoming_twiss = ip_twiss(line=self.line, reference=reference)
        self.ip_report['before'] = ip_metrics(reading_or_twiss=incoming_twiss, reference=reference)
        started = perf_counter()
        feedback = IPOrbitTuneFeedback(
            line=self.line, reference=reference, incoming_twiss=incoming_twiss,
            responses=self.ip_orbit_data, settings=settings.waist_feedback)
        correction = self.waist_correction = build_waist_correction(
            line=self.line, reference=reference, feedback=feedback, incoming_twiss=incoming_twiss,
            settings=settings, response=responses['waist'], response_spec=response_specs['waist'])
        progress = CorrectionProgress(stage='waist', output=self.ip_dir, report=self.ip_report)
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
        progress = CorrectionProgress(
            stage='chromatic_dy_and_coupling', output=self.ip_dir, report=self.ip_report)
        correction, checkpoint_path, outcome = self._fit_chromatic_dy_and_coupling(
            line=self.line, output=self.ip_dir, report=progress.record_iteration,
            incoming_twiss=self.waist_correction.twiss)
        self.chromatic_dy_and_coupling_correction = correction
        row = progress.record_result(outcome)
        record_joint_quality(self.ip_report, self.ip_settings, self.skew_settings)
        progress.finish_ip_stage()

        # Keep the finite checkpoint even when absolute targets were missed.
        result = self.ip_dir/'corrected_machine.json.gz'
        shutil.copy2(checkpoint_path, result)
        progress.finish_ip(result, reference_qx=self.ip_reference.twiss.qx)
        self._accept_ip_checkpoint(path=result, metrics=row['metrics'], correction=correction)

    def _fit_chromatic_dy_and_coupling(self, line, output, report, *, incoming_twiss):
        """Use the same fit and checkpoint checks for commissioning and the recovery retry."""
        started = perf_counter()
        reference, responses, response_specs = self.ip_prepared
        stage = 'chromatic_dy_and_coupling'
        feedback = IPOrbitTuneFeedback(
            line=line, reference=reference, incoming_twiss=incoming_twiss,
            responses=self.ip_orbit_data, settings=self.skew_settings.feedback)
        correction = build_chromatic_dy_and_coupling_correction(
            line=line, reference=reference, feedback=feedback,
            settings=self.skew_settings, ip_settings=self.ip_settings,
            response=responses[stage], response_spec=response_specs[stage])

        before = correction.metrics()
        ip_event(stage, 'correcting', 'Measured input to chromatic skew correction', before=before)
        result = correction.correct(report=report).copy()

        # Reload with the absolute limits, independent of the incoming waist.
        checkpoint_path = output/'after_joint_skew.json.gz'
        line.to_json(checkpoint_path)
        save_json(output/'joint_skew_trims.json', correction.trim_report())
        result.update(correction.validate_checkpoint(checkpoint_path))
        result.update(before=before, response=fingerprint(response_specs[stage]), elapsed_s=perf_counter()-started)
        require_finite(result['metrics'], stage)
        require_finite(result['objective'], 'chromatic Dy and coupling objective')
        return correction, checkpoint_path, result

    def _accept_ip_checkpoint(self, path, metrics, correction):
        """Keep the live scan together with the quality metrics from the reload."""
        self._retain_machine(twiss=correction.twiss, metrics=metrics)
        self.output = path
        self.accepted_off_momentum_twiss = correction.retained_reading.off_momentum_twiss

    @_timed
    def correct_chromatic_optics(self):
        """Keep the accepted IP machine unless the serialized candidate passes validation."""
        if not self.ready:
            logger.info('Chromatic optics skipped: earlier correction incomplete', extra={
                'event': 'chromatic_optics_finished', 'progress': dict(
                    status='not_run', message='Skipped: preceding correction incomplete', retained_input=True)})
            return

        settings = self.chromatic_optics_settings
        waist = self.ip_report.get('waist_reference', self.ip_report['history'][-1]['before'])
        output = Path(self.config.output_dir)/'normal_optics'

        # Roll back even if construction fails before the first reading.
        self.chromatic_optics_correction = None
        accepted = False
        try:
            with chromatic_optics_progress(self.output, output, settings, self.ip_settings) as progress:
                self.chromatic_optics_report = progress.report
                accepted = self._fit_chromatic_optics(waist=waist, output=output, progress=progress)
        finally:
            if not accepted:
                self.line.set(self.machine_knob_names, self.accepted_knob_values)
                correction = self.chromatic_optics_correction
                if correction is not None:
                    correction.retain(correction.initial_reading)
                    correction.restore()  # Include the orbit and tune correction snapshots.

    def _fit_chromatic_optics(self, waist, output, progress):
        """Fit the incoming IP optics and independently check the saved candidate."""
        reference, response_spec, response, path = self.chromatic_optics_prepared
        progress.report['cache'] = str(path)
        feedback = IPOrbitTuneFeedback(
            line=self.line, reference=reference, incoming_twiss=self.accepted_twiss,
            responses=self.ip_orbit_data, settings=self.skew_settings.feedback)
        correction = self.chromatic_optics_correction = build_chromatic_optics_correction(
            line=self.line, reference=reference, feedback=feedback,
            settings=self.chromatic_optics_settings, ip_settings=self.ip_settings,
            response=response, response_spec=response_spec, waist=waist, skew_settings=self.skew_settings,
            incoming_off_momentum_twiss=self.accepted_off_momentum_twiss)

        # Validate the fallback before trying any changes.
        progress.report.update(joint_fit=asdict(self.skew_settings), taper_preserved=True)
        correction.validate_input(progress.report)
        progress.start_optics()
        outcome = correction.correct(report=progress.record_iteration)
        progress.record_result(outcome)
        require_finite(outcome['objective'], 'chromatic optics objective')
        if not outcome['accepted_steps']:
            progress.retain_input()
            return False

        # Independently check the saved optics, including the wider momentum grid.
        checkpoint_path = output/'normal_candidate.json.gz'
        self.line.to_json(checkpoint_path)
        save_json(output/'normal_trims.json', correction.trim_report())
        progress.validating_optics()
        check = correction.validate_checkpoint(checkpoint_path)
        progress.checked_optics(check)
        if check['failures']:
            progress.retain_input(checkpoint_path=checkpoint_path, failures=check['failures'])
            return False

        result = output/'corrected_machine.json.gz'
        shutil.copy2(checkpoint_path, result)
        progress.finish_optics(result=result, check=check)
        self._accept_ip_checkpoint(path=result, metrics=check['metrics'], correction=correction)
        return True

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
        trial.skew_settings = replace(self.skew_settings, bpm_repair_fractions=(.5, .75, 1.))
        trial.line = trial.chromatic_optics_correction = trial.chromatic_optics_report = None
        try:
            trial.output = trial.retry_chromatic_dy_and_coupling(
                waist=self.ip_dir/'after_waist.json.gz', output=directory/'initial_skew')
            trial.correct_waist_and_skew(waist_reference=self.ip_report['history'][-1]['before'])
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
            for name in ('line', 'output', 'accepted_twiss', 'accepted_off_momentum_twiss',
                         'accepted_metrics', 'accepted_knob_values',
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
        line = load_correction_line(
            path=waist, reference_dir=reference.reference_dir, start=reference.twiss.name[0])
        _, checkpoint_path, row = self._fit_chromatic_dy_and_coupling(
            line=line, output=output, report=progress.record_iteration,
            incoming_twiss=ip_twiss(line=line, reference=reference))
        progress.finish_retry(
            result=row, skew_settings=self.skew_settings, source=waist, checkpoint_path=checkpoint_path)
        if reloaded_feedback_issues(row):
            raise ValueError('Recovery chromatic Dy and coupling failed orbit or tune validation after reload')
        return checkpoint_path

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
