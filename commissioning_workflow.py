"""Orbit cleanup, correction at the starting optics, and adaptive beta squeeze."""

import gc
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from commissioning_correction import prepare_models, CommissioningCorrection
from correction_with_orbit import OrbitCorrectionLimit


class CommissioningWorkflow:
    """Correct each optics point before advancing; chromaticity is unchecked."""

    def __init__(self, line, *, optics_scan, orbit_measurement, phase_rng,
                 settings, log=print):
        self.line = line
        self.optics_scan = optics_scan
        self.orbit_measurement = orbit_measurement
        self.phase_rng = phase_rng
        self.settings = settings
        self.orbit_corrector_strength_weight = settings.orbit.corrector_strength_weight
        self.initial_log_beta_step, self.max_log_beta_step, self.min_log_beta_step = -np.log1p(-np.array(
            [settings.initial_reduction, settings.max_reduction, settings.min_reduction]))
        self.log = log
        self.correction_models = self.combined_correction = None
        correction_knobs = line.metadata['correction_knobs']
        self.correction_knob_names = list(dict.fromkeys(
            correction_knobs['orbit']['x']['knobs'] + correction_knobs['orbit']['y']['knobs']
            + [name for group in ('coupling', 'optics', 'tunes', 'chromaticity')
               for name in correction_knobs[group]['knobs']]))
        self.machine_knob_names = optics_scan.knob_names + self.correction_knob_names

    def run(self, *, beta_star_scale, co_guess):
        """Clean the orbit, correct the starting point, then squeeze to nominal."""
        self.run_started = perf_counter()
        self.beta_star_scale = float(beta_star_scale)
        self.next_log_beta_step = self.initial_log_beta_step
        self.squeeze_history = []
        self.status = 'running'
        self.accepted_knob_values = None
        self.accepted_twiss = self.accepted_metrics = self.initial_correction_result = None
        self.orbit_cleanup_result = self.initial_twiss_result = None
        self.report = dict(initial_beta_factor=self.beta_star_scale, initial={}, attempts=self.squeeze_history)
        try:
            # Set the initial optics and prepare the shared correction models.
            self.line.set(self.optics_scan.strengths(self.beta_star_scale))
            self._prepare_correction_models(co_guess=co_guess)
            self.report['initial']['preparation_seconds'] = self.model_preparation_seconds

            # Clean the initial orbit and choose the fixed weight for later corrections.
            orbit_cleanup_started = perf_counter()
            self.log('Cleaning the initial orbit and selecting its weight.', flush=True)
            self.orbit_cleanup_result = self.correction_models.orbit_cleanup.run()
            self.report['initial']['orbit_cleanup_seconds'] = perf_counter() - orbit_cleanup_started
            if not self.orbit_cleanup_result.report['ready_for_optics']:
                raise ValueError('Orbit cleanup did not reach the BPM bounds')
            selected_orbit_weight = self.orbit_cleanup_result.report['selected_state']['corrector_strength_weight']
            if selected_orbit_weight is not None:
                self.orbit_corrector_strength_weight = selected_orbit_weight

            # Find full optics, using the tune scan if necessary.
            twiss_search_started = perf_counter()
            self.initial_twiss_result = self.combined_correction.tune_correction.find_stable_twiss(
                co_guess=self.orbit_cleanup_result.orbit.particle_on_co, tune_step=self.settings.tunes.scan_step)
            self.report['initial']['twiss_seconds'] = perf_counter() - twiss_search_started
            self.report['initial']['twiss'] = self.initial_twiss_result.report
            if self.initial_twiss_result.twiss is None:
                raise ValueError('No stable full Twiss found in the tune scan')

            # The same fixed-optics correction is used at entry and every destination.
            self.initial_correction_result = self.combined_correction.correct(
                twiss=self.initial_twiss_result.twiss,
                max_iterations=self.settings.initial_max_iterations, settings=self.settings,
                orbit_corrector_strength_weight=self.orbit_corrector_strength_weight)
            self.report['initial']['correction'] = self.initial_correction_result.report
            if self.initial_correction_result.report['status'] == 'interrupted':
                raise KeyboardInterrupt
            if (not self.initial_correction_result.report['on_momentum_ready']
                    or self.initial_correction_result.report['status'] in ('failed', 'not_ready')):
                raise ValueError('Initial correction did not meet the on-momentum goals')
            self._accept_optics_point(self.beta_star_scale, self.initial_correction_result)

            # Squeeze to nominal, adapting the step after each destination.
            while self.beta_star_scale > 1.:
                log_beta_step = min(self.next_log_beta_step, np.log(self.beta_star_scale))
                target_beta_star_scale = (1. if log_beta_step == np.log(self.beta_star_scale)
                                         else self.beta_star_scale * np.exp(-log_beta_step))
                squeeze_step_started = perf_counter()
                step_report = dict(index=len(self.squeeze_history)+1, from_factor=self.beta_star_scale,
                    to_factor=float(target_beta_star_scale), log_step=float(log_beta_step), accepted=False)
                self.squeeze_history.append(step_report)
                self.log(f'SQUEEZE {step_report["index"]}: {self.beta_star_scale:.8f} -> {target_beta_star_scale:.8f}', flush=True)
                orbit_failure_budget = SimpleNamespace(total=0, consecutive=0)
                try:
                    # Configure the proposed machine optics, then build its models.
                    self.line.set(self.optics_scan.strengths(target_beta_star_scale))
                    self._prepare_correction_models(co_guess=self.accepted_twiss.particle_on_co)
                    step_report['preparation_seconds'] = self.model_preparation_seconds
                    self.combined_correction.coupling_correction.orbit_failure_budget = orbit_failure_budget
                    self.combined_correction.optics_correction.orbit_failure_budget = orbit_failure_budget

                    # Clean the orbit, then correct coupling and optics with inner tunes.
                    orbit_cleaned_twiss = self._clean_squeeze_orbit(orbit_failure_budget)
                    correction_result = self.combined_correction.correct(twiss=orbit_cleaned_twiss,
                        max_iterations=self.settings.max_iterations, settings=self.settings,
                        orbit_corrector_strength_weight=self.orbit_corrector_strength_weight)
                    step_report['correction'] = correction_result.report
                    if correction_result.report['status'] == 'interrupted':
                        raise KeyboardInterrupt

                    # Accept the complete change only when all on-momentum goals pass.
                    step_report['accepted'] = bool(correction_result.report['on_momentum_ready']
                        and correction_result.report['status'] not in ('failed', 'not_ready'))
                    if step_report['accepted']:
                        self._accept_optics_point(target_beta_star_scale, correction_result)
                except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError, OrbitCorrectionLimit) as error:
                    step_report['error'] = str(error)
                finally:
                    self.line.set(self.machine_knob_names, self.accepted_knob_values)
                    step_report.update(orbit_failures=orbit_failure_budget.total,
                        seconds=perf_counter()-squeeze_step_started)
                    # Release trial snapshots before the next model build.
                    orbit_cleaned_twiss = correction_result = None
                self.log(f'  {"ACCEPTED" if step_report["accepted"] else "REJECTED"} in {step_report["seconds"]:.1f} s', flush=True)

                # Choose the next step from this attempt's outcome.
                if step_report['accepted']:
                    if step_report['correction']['iterations_attempted'] <= 4:
                        self.next_log_beta_step = min(1.5 * log_beta_step, self.max_log_beta_step)
                    else:
                        self.next_log_beta_step = log_beta_step
                elif log_beta_step / 2 < self.min_log_beta_step:
                    self.status = 'minimum_step'
                    break
                else:
                    self.next_log_beta_step = log_beta_step / 2
            else:
                self.status = 'completed'
        except KeyboardInterrupt:
            self.status = 'interrupted'
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
            self.status = 'failed'
            self.report['error'] = str(error)
        except Exception:
            self.status = 'failed'
            raise
        finally:
            if self.accepted_knob_values is not None:
                self.line.set(self.machine_knob_names, self.accepted_knob_values)
            self.report.update(status=self.status, beta_factor=self.beta_star_scale,
                next_log_step=self.next_log_beta_step, metrics=self.accepted_metrics,
                total_seconds=perf_counter()-self.run_started,
                nominal_reached=self.beta_star_scale == 1. and self.accepted_knob_values is not None,
                chromaticity_checked=False, ready_for_squeeze=False,
                accepted_steps=sum(step_report['accepted'] for step_report in self.squeeze_history),
                orbit_corrector_strength_weight=self.orbit_corrector_strength_weight,
                settings=self.settings)
        return SimpleNamespace(twiss=self.accepted_twiss, beta_star_scale=self.beta_star_scale, report=self.report)

    def _prepare_correction_models(self, *, co_guess):
        """Prepare correction models for the currently installed nominal optics."""
        model_preparation_started = perf_counter()
        self.log('Preparing correction models.', flush=True)
        # Release response cycles before allocating the next point's models.
        self.combined_correction = self.correction_models = None
        gc.collect()
        orbit_readings = self.orbit_measurement.run(co_guess=co_guess)
        self.correction_models = prepare_models(self.line,
            orbit_measurement=self.orbit_measurement, orbit=orbit_readings,
            phase_rng=self.phase_rng, settings=self.settings)
        self.combined_correction = CommissioningCorrection(self.line,
            orbit_cleanup=self.correction_models.orbit_cleanup, coupling_optimizer=self.correction_models.coupling,
            optics_optimizer=self.correction_models.optics, tune_optimizer=self.correction_models.tunes, log=self.log)
        self.model_preparation_seconds = perf_counter() - model_preparation_started

    def _clean_squeeze_orbit(self, orbit_failure_budget):
        try:
            orbit_cleanup = self.correction_models.orbit_cleanup
            orbit_correction_result = orbit_cleanup.correct_orbit_at_fixed_weight(
                orbit=orbit_cleanup.initial_state.orbit,
                corrector_strength_weight=self.orbit_corrector_strength_weight)
            if not orbit_correction_result.report['ready']:
                raise ValueError('Destination baseline orbit is outside the BPM bounds')
            return self.line.twiss4d(chrom=False, co_guess=orbit_correction_result.orbit.particle_on_co)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError):
            orbit_failure_budget.total += 1
            raise

    def _accept_optics_point(self, beta_star_scale, correction_result):
        self.beta_star_scale = float(beta_star_scale)
        self.accepted_twiss = correction_result.twiss
        self.accepted_metrics = self.combined_correction.evaluate(correction_result.measurement)
        self.accepted_knob_values = np.array(self.line.get(self.machine_knob_names))
