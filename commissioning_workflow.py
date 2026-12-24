"""Commission the prepared machine from injection through radiating IP optics."""

import logging
import gc
import shutil
from copy import copy
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from commissioning_correction import CommissioningCorrection
from corr_threading import thread_trajectory, close_trajectory
from corr_ip import (IPOrbitTuneFeedback, Model, event as ip_event, ip_progress,
                     orbit_response_data, record_joint_quality, reloaded_feedback_issues)
from corr_waist import build_waist_correction
from corr_chromatic_dy_and_coupling import build_chromatic_dy_and_coupling_correction
from corr_joint_ip import load_radiating_checkpoint, skew_preservation_settings, validate_skew_checkpoint
from corr_chromatic_optics import (build_chromatic_optics_correction, chromatic_optics_progress,
                                   validate_chromatic_optics_input, validate_chromatic_optics_checkpoint)
from ip_response_cache import fingerprint
from correction_quality import (final_issues, needs_coupling_recovery, recovery_improves,
                                require_finite, warning_issues)
from radiation_tools import report_json, save_json
from commissioning_radiation import correction_twiss, enable_mean_radiation, load_correction_line


logger = logging.getLogger(__name__)


class SqueezeIncomplete(RuntimeError):
    """The minimum squeeze step was reached before nominal beta star."""


class CommissioningWorkflow:
    """Correct each optics point, including Q' at the end of squeeze steps.

    Choose beta steps from correction performance, optionally snapping each
    proposal to an untried cached point within 10% of its target.
    """

    def __init__(self, line, *, optics_scan, measurement_rngs, settings, response_cache=None,
                 config=None, ip_settings=None, joint_fit=None, chromatic_optics_settings=None,
                 ip_prepared=None, chromatic_optics_prepared=None):
        self.config = config
        self.ip_settings = ip_settings
        self.joint_fit = joint_fit
        self.chromatic_optics_settings = chromatic_optics_settings
        self.ip_prepared = ip_prepared
        self.chromatic_optics_prepared = chromatic_optics_prepared
        self.line = line
        self.optics_scan = optics_scan
        self.measurement_rngs = measurement_rngs
        self.settings = settings
        self.response_cache = response_cache
        self.orbit_corrector_strength_weight = settings.orbit.corrector_strength_weight
        self.initial_log_beta_step, self.max_log_beta_step, self.min_log_beta_step = -np.log1p(-np.array(
            [settings.initial_reduction, settings.max_reduction, settings.min_reduction]))
        self.combined_correction = None
        correction_knobs = line.metadata['correction_knobs']
        self.correction_knob_names = list(dict.fromkeys(
            correction_knobs['orbit']['x']['knobs'] + correction_knobs['orbit']['y']['knobs']
            + [name for group in ('coupling', 'optics', 'tunes', 'chromaticity')
               for name in correction_knobs[group]['knobs']]))
        self.machine_knob_names = optics_scan.knob_names + self.correction_knob_names

    def run(self, *, beta_star_scale, co_guess):
        """Run all configured stages. With no run config, use the global stages alone.

        Startup failures propagate. Squeeze attempts restore the accepted
        machine before retrying expected failures or propagating other errors.
        """
        self.run_started = perf_counter()
        self.beta_star_scale = float(beta_star_scale)
        self.next_log_beta_step = self.initial_log_beta_step
        self.squeeze_history = []
        self.status = 'running'
        self.accepted_knob_values = None
        self.accepted_twiss = self.accepted_metrics = self.initial_correction_result = None
        self.orbit_cleanup_result = self.initial_twiss_result = None
        self.polishing_result = None
        self.stage_seconds = {}
        self.report = dict(initial_beta_factor=self.beta_star_scale, initial={}, attempts=self.squeeze_history,
                           stage_seconds=self.stage_seconds)

        self.threading_result = self.closure_result = self.reference_twiss = None
        self.ip_model = self.ip_orbit_data = None
        self.waist_correction = self.chromatic_dy_and_coupling_correction = None
        self.chromatic_optics_correction = self.ip_report = self.chromatic_optics_report = None
        self.recovery = None
        self.output = None
        self.line.set(self.optics_scan.strengths(self.beta_star_scale))
        if self.config is not None:
            self.reference_twiss = self.response_cache.references[self.beta_star_scale]
            self._timed(self.thread_trajectory)
            self._timed(self.close_trajectory)
            if getattr(self.line, '_radiation_model', None) == 'mean':
                self.report['one_turn_change'] = dict(threading=self.threading_result.longitudinal,
                                                      closure=self.closure_result.longitudinal)

        self._timed(self.initial_correction, co_guess)
        self._timed(self.squeeze)
        self._timed(self.polish)
        self.global_twiss = self.accepted_twiss
        self.global_metrics = self.accepted_metrics
        if self.config is not None:
            self._timed(self.save_global_checkpoint)
            if self.ready:
                with ip_progress(self.output, self.ip_dir, self.ip_settings, self.joint_fit) as self.ip_report:
                    self._timed(self.prepare_ip)
                    self._timed(self.correct_waist)
                    self._timed(self.correct_chromatic_dy_and_coupling)
                if self.ip_report['status'] != 'completed':
                    # The checkpoint still has the global origin and the last accepted trims.
                    self.ready = False
                    self.line = xt.load(self.output, with_progress=False)
                    self.accepted_twiss = self.global_twiss
            self._timed(self.correct_chromatic_optics)
            if self.ready and self.ip_report:
                warnings = warning_issues(final_issues(self.ip_report, self.chromatic_optics_report))
                if needs_coupling_recovery(warnings):
                    self._timed(self.recover_coupling, warnings)
            self._timed(self.export_machine)
        self.report['total_seconds'] = perf_counter() - self.run_started
        logger.info('Workflow timing [s]: %s', ', '.join(
            f'{name} {elapsed:.1f}' for name, elapsed in self.stage_seconds.items()))
        return SimpleNamespace(twiss=self.accepted_twiss, beta_star_scale=self.beta_star_scale,
            report=self.report, ip_report=self.ip_report, chromatic_optics_report=self.chromatic_optics_report,
            output=self.output)

    def _timed(self, stage, *args):
        started = perf_counter()
        try:
            stage(*args)
        finally:
            self.stage_seconds[stage.__name__] = perf_counter() - started

    def thread_trajectory(self):
        cfg = self.config
        self.threading_result = thread_trajectory(
            self.line, self.reference_twiss, section_length=cfg.section_length, bpm_tol=cfg.bpm_tol,
            max_iterations=cfg.threading_max_iterations, max_backtracks=cfg.threading_max_backtracks,
            noise_std=self.settings.orbit.noise_std, rng=self.measurement_rngs.orbit)

    def close_trajectory(self):
        cfg = self.config
        self.closure_result = close_trajectory(
            self.line, self.reference_twiss, window_length=cfg.boundary_window, bpm_tol=cfg.bpm_tol,
            max_iterations=cfg.boundary_max_iterations, max_backtracks=cfg.boundary_max_backtracks,
            rcond=cfg.boundary_rcond, enable_apertures=True,
            noise_std=self.settings.orbit.noise_std, rng=self.measurement_rngs.orbit)

    def initial_correction(self, co_guess):
        logger.info('Starting global correction at beta scale %g.', self.beta_star_scale,
                    extra={'event': 'workflow_started', 'progress': {'value': self.beta_star_scale}})

        # Release previous response cycles before allocating new models.
        self.combined_correction = None
        gc.collect()

        # Allocate the combined correction model for the current line and settings.
        responses = None if self.response_cache is None else self.response_cache.at(self.beta_star_scale)
        self.combined_correction = CommissioningCorrection(self.line,
            measurement_rngs=self.measurement_rngs, settings=self.settings,
            responses=responses)

        # Clean the initial orbit and choose the fixed weight for later corrections.
        self.orbit_cleanup_result = self.combined_correction.orbit_cleanup.run(
            co_guess=co_guess, require_ready=True)

        # Choose the orbit corrector strength weight based on the cleanup result.
        selected_orbit_weight = self.orbit_cleanup_result.corrector_strength_weight
        if selected_orbit_weight is not None:
            self.orbit_corrector_strength_weight = selected_orbit_weight

        # Find full optics, using the tune scan if necessary.
        self.initial_twiss_result = self.combined_correction.tune_correction.find_stable_twiss(
            co_guess=self.orbit_cleanup_result.orbit.particle_on_co,
            tune_step=self.settings.tunes.scan_step, require_stable=True)

        # Combined correction at the starting point
        self.initial_correction_result = self.combined_correction.correct(
            twiss=self.initial_twiss_result.twiss,
            max_iterations=self.settings.initial_max_iterations, settings=self.settings,
            orbit_corrector_strength_weight=self.orbit_corrector_strength_weight)

        # Store the initial correction results in the report
        self.report['initial']['twiss'] = self.initial_twiss_result.report
        self.report['initial']['correction'] = self.initial_correction_result.report

        # Check the status of the initial correction and raise appropriate exceptions if needed.
        if self.initial_correction_result.report['status'] == 'interrupted':
            raise KeyboardInterrupt
        elif (not self.initial_correction_result.report['on_momentum_ready']
                or self.initial_correction_result.report['status'] in ('failed', 'not_ready')):
            raise ValueError('Initial correction did not meet the on-momentum goals')
        else:
            # Accept the initial correction results as the starting point for the squeeze procedure.
            self.accepted_twiss = self.initial_correction_result.twiss
            self.accepted_metrics = self.combined_correction.evaluate(self.initial_correction_result.measurement)
            self.accepted_knob_values = np.array(self.line.get(self.machine_knob_names))

    def squeeze(self):
        """Adapt the step after each attempt, restoring the last accepted knobs."""
        attempted_beta_star_scales = set()
        while self.beta_star_scale > 1.:
            log_beta = np.log(self.beta_star_scale)
            log_beta_step = min(self.next_log_beta_step, log_beta)
            target_log_beta = log_beta - log_beta_step
            target_beta_star_scale = np.exp(target_log_beta)
            responses = None
            if self.response_cache is not None:
                target_beta_star_scale, responses = self.response_cache.snap(target_beta_star_scale,
                    current_beta_star_scale=self.beta_star_scale, exclude=attempted_beta_star_scales)
                log_beta_step = log_beta - np.log(target_beta_star_scale)
            attempted_beta_star_scales.add(target_beta_star_scale)
            squeeze_step_started = perf_counter()
            step_report = dict(index=len(self.squeeze_history)+1, from_factor=self.beta_star_scale,
                to_factor=float(target_beta_star_scale), log_step=float(log_beta_step), accepted=False)
            self.squeeze_history.append(step_report)
            logger.info(f'SQUEEZE {step_report["index"]}: {self.beta_star_scale:.8f} -> {target_beta_star_scale:.8f}',
                        extra={'event': 'trial_started', 'progress': step_report})
            try:
                # Configure the proposed machine optics, then build its models.
                self.line.set(self.optics_scan.strengths(target_beta_star_scale))
                # Release previous response cycles before allocating new models.
                self.combined_correction = None
                gc.collect()
                self.combined_correction = CommissioningCorrection(self.line,
                    measurement_rngs=self.measurement_rngs, settings=self.settings,
                    responses=responses)
                self.combined_correction.enabled.chromaticity = True

                # Correct the orbit at the weight selected during initial cleanup.
                orbit_correction_result = self.combined_correction.orbit_cleanup.correct_orbit_at_fixed_weight(
                    co_guess=self.accepted_twiss.particle_on_co,
                    corrector_strength_weight=self.orbit_corrector_strength_weight, require_ready=True)

                # Compute full optics to initialize coupling and optics correction.
                orbit_cleaned_twiss = correction_twiss(
                    self.line, reference=self.combined_correction.reference_twiss,
                    chrom=False, co_guess=orbit_correction_result.orbit.particle_on_co)

                # Correct coupling and optics with inner orbit and tune correction.
                correction_result = self.combined_correction.correct(twiss=orbit_cleaned_twiss,
                    max_iterations=self.settings.max_iterations, settings=self.settings,
                    orbit_corrector_strength_weight=self.orbit_corrector_strength_weight,
                    max_orbit_failures=self.settings.max_orbit_failures,
                    max_consecutive_orbit_failures=self.settings.max_consecutive_orbit_failures)
                step_report['correction'] = correction_result.report
                if correction_result.report['status'] == 'interrupted':
                    raise KeyboardInterrupt

                # Accept the complete change only when on-momentum and Q' goals pass together.
                step_report['accepted'] = bool(correction_result.report['all_targets_met']
                    and correction_result.report['status'] not in ('failed', 'not_ready'))
                if step_report['accepted']:
                    self.beta_star_scale = float(target_beta_star_scale)
                    self.accepted_twiss = correction_result.twiss
                    self.accepted_metrics = self.combined_correction.evaluate(correction_result.measurement)
                    self.accepted_knob_values = np.array(self.line.get(self.machine_knob_names))
            except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
                step_report['error'] = str(error)
                logger.info('Destination failed: %s', error)
            finally:
                self.line.set(self.machine_knob_names, self.accepted_knob_values)
                step_report['seconds'] = perf_counter()-squeeze_step_started
                # Release trial snapshots before the next model build.
                orbit_correction_result = orbit_cleaned_twiss = correction_result = None
            logger.info(f'  {"ACCEPTED" if step_report["accepted"] else "REJECTED"} in {step_report["seconds"]:.1f} s',
                        extra={'event': 'trial_finished', 'progress': step_report})

            # Choose the next step from this attempt's outcome.
            if step_report['accepted']:
                attempted_beta_star_scales.clear()
                if step_report['correction']['iterations_attempted'] <= 4:
                    # we can attempt to go faster on the next step
                    self.next_log_beta_step = min(1.5 * log_beta_step, self.max_log_beta_step)
                else:
                    # we keep the same pace on the next step
                    self.next_log_beta_step = log_beta_step
            elif log_beta_step / 2 < self.min_log_beta_step:
                self.status = 'failed'
                logger.error('Minimum beta step reached.', extra={'event': 'run_failed'})
                message = f'Beta squeeze failed at scale {self.beta_star_scale:g}: '
                if 'error' in step_report:
                    raise RuntimeError(message + step_report['error'])
                if step_report['correction']['status'] in ('failed', 'not_ready'):
                    raise RuntimeError(message + 'destination correction failed')
                raise SqueezeIncomplete(message + 'the next step would be below the minimum allowed')
            else:
                # we attempt a smaller step on the next iteration
                self.next_log_beta_step = log_beta_step / 2
        self.status = 'completed'

    def polish(self):
        """Tighten the coupling and chromaticity targets at nominal beta star."""
        logger.info('Polishing coupling with Q-prime correction.', extra={'event': 'polishing_started'})
        self.combined_correction.enabled.chromaticity = True
        self.combined_correction.coupling_optimizer.c_minus_tol = self.settings.polishing.c_minus_tol
        self.polishing_result = self.combined_correction.correct(
            twiss=self.accepted_twiss, settings=self.settings,
            max_iterations=self.settings.polishing.max_iterations,
            orbit_only_if_needed=True,
            orbit_corrector_strength_weight=self.orbit_corrector_strength_weight)

        # Store the polishing result in the report.
        self.report['polishing'] = self.polishing_result.report
        self.accepted_twiss = self.polishing_result.twiss
        self.accepted_metrics = self.polishing_result.metrics
        self.accepted_knob_values = np.array(self.line.get(self.machine_knob_names))

        # If polishing was interrupted, we stop the workflow immediately.
        if self.polishing_result.report['status'] == 'interrupted':
            raise KeyboardInterrupt
        if self.polishing_result.report['status'] != 'converged':
            self.status = 'polishing_incomplete'

        # Update the overall report with the final status and metrics.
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

    @property
    def ip_dir(self):
        return Path(self.config.output_dir) / 'ip_correction'

    def prepare_ip(self):
        """Cycle the live machine without changing its taper, or resume a recovery checkpoint."""
        if not self.joint_fit.bpm_rdt_limits or not self.joint_fit.feedback.joint:
            raise ValueError('Joint commissioning requires BPM RDT limits and joint orbit/tune checks')
        nominal, _, _ = self.ip_prepared
        reference_dir = self.config.reference_dir
        start = self.ip_settings.start
        if self.line is None:
            self.line = load_correction_line(self.output, reference_dir, start=start)
        else:
            self.line.cycle(name_first_element=start, inplace=True)
            enable_mean_radiation(self.line)
        self.ip_model = Model(self.line, nominal.ref, nominal.kw, reference_dir)
        self.ip_orbit_data = orbit_response_data(reference_dir)

    def correct_waist(self):
        """Fit the waist and keep its finite checkpoint even when a target is missed."""
        model, settings = self.ip_model, self.ip_settings
        _, responses, specs = self.ip_prepared
        initial = model.twiss()
        self.ip_report['before'] = model.metrics(initial)
        started = perf_counter()
        feedback = IPOrbitTuneFeedback(model, model.twiss(), self.ip_orbit_data,
                                       settings=settings.waist_feedback)
        correction = self.waist_correction = build_waist_correction(
            model, feedback, initial, settings=settings, response=responses['waist'], spec=specs['waist'])
        row = dict(stage='waist', response_source='nominal cache', iterations=[])
        self.ip_report['history'].append(row)
        ip_event('waist', 'correcting', 'Fitting IP waist', response_source=row['response_source'])

        def report_iteration(item):
            row['iterations'].append(item)
            save_json(self.ip_dir/'progress.json', self.ip_report)
            ip_event('waist', 'correcting', 'IP correction trial evaluated',
                     response_source=row['response_source'], **item)

        outcome = correction.correct(report=report_iteration)
        row.update(outcome, elapsed_s=perf_counter()-started)
        self.line.to_json(self.ip_dir/'after_waist.json.gz')
        save_json(self.ip_dir/'waist_trims.json', correction.trim_report())
        save_json(self.ip_dir/'progress.json', self.ip_report)
        ip_event('waist', 'completed' if outcome['target_met'] else 'incomplete',
                 f"IP stage finished: {outcome['stop_reason']}", response_source=row['response_source'], **outcome)

    def _fit_chromatic_dy_and_coupling(self, model, output, report):
        """Use the same fit and checkpoint checks for commissioning and the recovery retry."""
        started = perf_counter()
        clean, responses, specs = self.ip_prepared
        stage = 'chromatic_dy_and_coupling'
        baseline = model.twiss()
        feedback = IPOrbitTuneFeedback(model, baseline, self.ip_orbit_data, settings=self.joint_fit.feedback)
        guard = skew_preservation_settings(self.ip_settings, model.metrics(baseline))
        correction = build_chromatic_dy_and_coupling_correction(
            model, feedback, guard, self.joint_fit, response=responses[stage], spec=specs[stage])
        before = correction.metrics()
        result = correction.correct(report=report).copy()
        candidate = output/'after_joint_skew.json.gz'
        model.line.to_json(candidate)
        save_json(output/'joint_skew_trims.json', correction.trim_report())
        result.update(validate_skew_checkpoint(correction, candidate, clean, self.ip_settings))
        result.update(before=before, response=fingerprint(specs[stage]), elapsed_s=perf_counter()-started,
                      waist_preservation_limits=dict(max_ip_alpha=guard.waist_alpha_tolerance,
                          max_ip_beta_relative_error=guard.waist_beta_relative_tolerance))
        require_finite(result['metrics'], stage)
        require_finite(result['objective'], 'chromatic Dy and coupling objective')
        return correction, candidate, result

    def correct_chromatic_dy_and_coupling(self):
        """Finish the IP checkpoint and report absolute limits after reloading it."""
        stage = 'chromatic_dy_and_coupling'
        progress = self.ip_report
        waist = progress['history'][0]
        require_finite(waist['metrics'], 'waist')
        require_finite(waist['objective'], 'waist objective')
        row = dict(stage=stage, iterations=[], response_source='nominal cache')
        progress['history'].append(row)
        ip_event(stage, 'correcting', 'Fitting chromatic Dy and coupling', response_source=row['response_source'])

        def report_iteration(item):
            item = report_json(item)
            row['accepted_steps'] = item['accepted_steps']
            row['iterations'].append(item)
            save_json(self.ip_dir/'progress.json', progress)
            ip_event(stage, 'correcting', 'Chromatic Dy and coupling trial evaluated',
                     response_source=row['response_source'], **item)

        self.chromatic_dy_and_coupling_correction, candidate, outcome = self._fit_chromatic_dy_and_coupling(
            self.ip_model, self.ip_dir, report_iteration)
        row.update(report_json(outcome))
        record_joint_quality(progress, self.ip_settings, self.joint_fit)
        ip_event(stage, 'completed' if row['target_met'] else 'incomplete',
                 'Chromatic Dy and coupling correction accepted' if row['target_met']
                 else 'Chromatic Dy and coupling targets unmet',
                 **{k: v for k, v in row.items() if k not in ('stage', 'iterations')})
        result = self.ip_dir/'corrected_machine.json.gz'
        shutil.copy2(candidate, result)
        metrics = row['metrics']
        accepted = not row['acceptance_failures'] and not progress['issues'] and all(
            step['target_met'] for step in progress['history'])
        progress.update(status='completed', accepted=accepted, targets_met=accepted, after=metrics,
                        output=str(result), acceptance_failures=row['acceptance_failures'],
                        synchrobetatron_tune_residual=float(
                            metrics['qx'] - int(self.ip_model.ref.qx) - 2.2*abs(metrics['qs'])))
        self._accept_ip_checkpoint(result, metrics)

    def _accept_ip_checkpoint(self, path, metrics):
        twiss = self.ip_model.twiss()
        values = np.array(self.line.get(self.machine_knob_names))
        self.output, self.accepted_metrics = path, metrics
        self.accepted_twiss, self.accepted_knob_values = twiss, values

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
        model = self.ip_model
        correction = None
        retained = True
        try:
            with chromatic_optics_progress(self.output, output, settings, self.ip_settings) as (report, publish):
                self.chromatic_optics_report = report
                clean, spec, response, path = self.chromatic_optics_prepared
                report['cache'] = str(path)
                feedback = IPOrbitTuneFeedback(model, model.twiss(), self.ip_orbit_data,
                                               settings=self.joint_fit.feedback)
                correction = self.chromatic_optics_correction = build_chromatic_optics_correction(
                    model, clean, feedback, settings, self.ip_settings, response=response, spec=spec,
                    waist=waist, joint_fit=self.joint_fit)
                report.update(joint_fit=asdict(self.joint_fit), taper_preserved=True)
                validate_chromatic_optics_input(correction, report)
                publish('correcting', 'Fitting BPM phases, Dx and tunes using the nominal cache',
                        metrics=report['before'])

                def report_iteration(row):
                    report['iterations'].append(row)
                    publish('correcting', 'Chromatic optics trial evaluated', **row)

                fit = correction.correct(report=report_iteration)
                report.update(fit)
                require_finite(fit['objective'], 'chromatic optics objective')
                if not fit['accepted_steps']:
                    publish('retained', 'Input retained — no admissible improvement', after=report['before'])
                    return
                candidate = output/'normal_candidate.json.gz'
                self.line.to_json(candidate)
                save_json(output/'normal_trims.json', correction.trim_report())
                publish('validating', 'Reloading the chromatic optics candidate with its saved taper')
                check = validate_chromatic_optics_checkpoint(correction, candidate)
                publish('validating', 'Checked joint constraints and validation offsets',
                        validation=check['validation'], ip_targets_met=check['ip_targets_met'])
                report['candidate_metrics'] = check['metrics']
                if check['failures']:
                    publish('retained', 'Input retained: final validation failed', stop_reason='validation_failed',
                            candidate=str(candidate), acceptance_failures=check['failures'], after=report['before'])
                    return

                result = output/'corrected_machine.json.gz'
                issues = correction.issues(check['metrics'])
                shutil.copy2(candidate, result)
                publish('completed', 'Chromatic optics improvement accepted', output=str(result.resolve()),
                        retained_input=False, after=check['metrics'], objective=check['objective'],
                        acceptance_failures=[], issues=issues, warnings=warning_issues(issues), targets_met=not issues)
                self._accept_ip_checkpoint(result, check['metrics'])
                retained = False
        finally:
            if retained:
                # Restore the orbit and tune feedback trims as well as the quadrupoles.
                self.line.set(self.machine_knob_names, self.accepted_knob_values)
                if correction is not None:
                    correction.retain(correction.entrance)

    def retry_chromatic_dy_and_coupling(self, waist, output):
        """Retry from the saved waist on a separate machine before refitting the IP."""
        output.mkdir(parents=True, exist_ok=True)
        iterations = []

        def report_iteration(row):
            iterations.append(report_json(row))
            save_json(output/'progress.json', dict(status='running', iterations=iterations))
            ip_event('chromatic_dy_and_coupling', 'correcting',
                     'Recovery chromatic Dy and coupling trial evaluated', **iterations[-1])

        model = load_radiating_checkpoint(waist, self.ip_prepared[0])
        _, candidate, row = self._fit_chromatic_dy_and_coupling(model, output, report_iteration)
        save_json(output/'progress.json', report_json(dict(row, iterations=iterations,
            joint_fit=asdict(self.joint_fit), input=str(waist), output=str(candidate))))
        if reloaded_feedback_issues(row):
            raise ValueError('Recovery chromatic Dy and coupling failed orbit or tune validation after reload')
        return candidate

    def recover_coupling(self, warnings):
        """Retry coupling, refit the IP and repeat chromatic optics if enabled."""
        directory = Path(self.config.output_dir)/'recovery'
        recovery = self.recovery = SimpleNamespace(before=warnings, after=None, accepted=False)
        logger.info('Retrying chromatic Dy and coupling from the saved waist with %d final warnings.', len(warnings),
                    extra={'event': 'recovery_started'})
        # Share prepared responses, but never use the retained line for a trial.
        trial = copy(self)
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
            for name in ('line', 'output', 'accepted_twiss', 'accepted_metrics', 'accepted_knob_values',
                         'ip_model', 'ip_orbit_data', 'waist_correction', 'chromatic_dy_and_coupling_correction',
                         'chromatic_optics_correction', 'ip_report', 'chromatic_optics_report'):
                setattr(self, name, getattr(trial, name))
        self.report['recovery'] = report_json(vars(recovery))
        directory.mkdir(parents=True, exist_ok=True)
        save_json(directory/'progress.json', self.report['recovery'])
        logger.info('Coupling recovery %s.', 'accepted' if recovery.accepted else 'discarded',
                    extra={'event': 'recovery_finished', 'progress': self.report['recovery']})

    def export_machine(self):
        final = Path(self.config.output_dir)/'final_machine.json.gz'
        if self.ready:
            shutil.copy2(self.output, final)
            self.output = final
        else:
            final.unlink(missing_ok=True)


def global_ready(report):
    if report.get('polishing', {}).get('status') in ('failed', 'not_ready'):
        return False
    if report['status'] == 'completed':
        return report.get('nominal_reached', True)
    return (report['status'] == 'polishing_incomplete'
            and report.get('nominal_reached', False)
            and report['polishing']['status'] in ('iteration_limit', 'stalled'))
