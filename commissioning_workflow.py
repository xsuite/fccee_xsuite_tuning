"""Orbit cleanup, beta squeeze and final coupling polishing with Q' correction."""

import logging
import gc
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from commissioning_correction import CommissioningCorrection


logger = logging.getLogger(__name__)


class CommissioningWorkflow:
    """Correct each optics point, including Q' at the end of squeeze steps.

    With response_cache, target successive saved points and bisect failed steps.
    Without it, choose continuous beta steps from correction performance.
    """

    def __init__(self, line, *, optics_scan, measurement_rngs, settings, response_cache=None):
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
        """Clean the orbit, squeeze, then polish coupling while correcting Q'.

        Startup failures propagate. Squeeze attempts restore the accepted
        machine before retrying expected failures or propagating other errors.
        """
        self.run_started = perf_counter()
        self.beta_star_scale = float(beta_star_scale)
        self.next_log_beta_step = self.initial_log_beta_step
        if self.response_cache is not None:
            if self.response_cache.at(self.beta_star_scale) is None:
                raise ValueError('The initial beta* point must be in the response cache')
            remaining_destinations = [float(beta) for beta in self.response_cache.beta_star_scales
                                      if beta < self.beta_star_scale]
            next_beta_star_scale = remaining_destinations[0] if remaining_destinations else 1.
        self.squeeze_history = []
        self.status = 'running'
        self.accepted_knob_values = None
        self.accepted_twiss = self.accepted_metrics = self.initial_correction_result = None
        self.orbit_cleanup_result = self.initial_twiss_result = None
        self.polishing_result = None
        self.report = dict(initial_beta_factor=self.beta_star_scale, initial={}, attempts=self.squeeze_history)

        logger.info('Starting commissioning at beta scale %g.', self.beta_star_scale,
                    extra={'event': 'workflow_started', 'progress': {'value': self.beta_star_scale}})

        # Set the initial optics and prepare the shared correction models.
        self.line.set(self.optics_scan.strengths(self.beta_star_scale))

        # Release previous response cycles before allocating new models.
        self.combined_correction = None
        gc.collect()

        # Allocate the combined correction model for the current line and settings.
        self.combined_correction = CommissioningCorrection(self.line,
            measurement_rngs=self.measurement_rngs, settings=self.settings,
            responses=None if self.response_cache is None else self.response_cache.at(self.beta_star_scale))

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

        # Squeeze to nominal beta star, adapting the step after each destination.
        while self.beta_star_scale > 1.:
            log_beta = np.log(self.beta_star_scale)
            if self.response_cache is not None:
                # Keep the saved beta exactly, so lookup never depends on exp/log rounding.
                target_beta_star_scale = next_beta_star_scale
                log_beta_step = log_beta - np.log(target_beta_star_scale)
            else:
                log_beta_step = min(self.next_log_beta_step, log_beta)
                target_log_beta = log_beta - log_beta_step
                target_beta_star_scale = np.exp(target_log_beta)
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
                    responses=None if self.response_cache is None else self.response_cache.at(target_beta_star_scale))
                self.combined_correction.enabled.chromaticity = True

                # Correct the orbit at the weight selected during initial cleanup.
                orbit_correction_result = self.combined_correction.orbit_cleanup.correct_orbit_at_fixed_weight(
                    co_guess=self.accepted_twiss.particle_on_co,
                    corrector_strength_weight=self.orbit_corrector_strength_weight, require_ready=True)

                # Compute full optics to initialize coupling and optics correction.
                orbit_cleaned_twiss = self.line.twiss4d(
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
                if self.response_cache is not None:
                    # An intermediate success retries the pending saved destination.
                    if self.beta_star_scale == remaining_destinations[0]:
                        remaining_destinations.pop(0)
                    if remaining_destinations:
                        next_beta_star_scale = remaining_destinations[0]
                elif step_report['correction']['iterations_attempted'] <= 4:
                    # we can attempt to go faster on the next step
                    self.next_log_beta_step = min(1.5 * log_beta_step, self.max_log_beta_step)
                else:
                    # we keep the same pace on the next step
                    self.next_log_beta_step = log_beta_step
            elif log_beta_step / 2 < self.min_log_beta_step:
                self.status = 'failed'
                logger.error('Minimum beta step reached.', extra={'event': 'run_failed'})
                raise RuntimeError(
                    f'Beta squeeze failed at scale {self.beta_star_scale:g}: '
                    'the next step would be below the minimum allowed')
            else:
                # we attempt a smaller step on the next iteration
                self.next_log_beta_step = log_beta_step / 2
                if self.response_cache is not None:
                    next_beta_star_scale = np.exp(log_beta - log_beta_step / 2)
        self.status = 'completed'

        # Polish coupling and Q', leaving an orbit already at its target untouched.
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
        logger.info('Commissioning %s: beta* scale %g, %.1f s.',
                    self.status, self.beta_star_scale, self.report['total_seconds'],
                    extra={'event': 'run_finished', 'progress': self.report})
        return SimpleNamespace(twiss=self.accepted_twiss, beta_star_scale=self.beta_star_scale, report=self.report)
