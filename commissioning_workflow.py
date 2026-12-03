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
        self.models = self.correction = None
        circuits = line.metadata['correction_knobs']
        self.trim_names = list(dict.fromkeys(
            circuits['orbit']['x']['knobs'] + circuits['orbit']['y']['knobs']
            + [name for group in ('coupling', 'optics', 'tunes', 'chromaticity')
               for name in circuits[group]['knobs']]))
        self.control_names = optics_scan.knob_names + self.trim_names

    def run(self, *, beta_star_scale, co_guess):
        """Clean the orbit, correct the starting point, then squeeze to nominal."""
        self.started = perf_counter()
        self.beta_star_scale = float(beta_star_scale)
        self.next_log_beta_step = self.initial_log_beta_step
        self.history = []
        self.status = 'running'
        self.accepted_values = None
        self.twiss = self.metrics = self.initial_result = None
        self.cleanup = self.initial_optics = None
        self.report = dict(initial_beta_factor=self.beta_star_scale, initial={}, attempts=self.history)
        try:
            # Prepare once: startup cleanup and correction share these models.
            self._prepare(self.beta_star_scale, co_guess)
            self.report['initial']['preparation_seconds'] = self.preparation_seconds
            self._clean_initial_orbit()
            initial_twiss = self._find_initial_twiss()

            # The same fixed-optics correction is used at entry and every destination.
            self.initial_result = self.correction.correct(twiss=initial_twiss,
                max_iterations=self.settings.initial_max_iterations, settings=self.settings,
                orbit_corrector_strength_weight=self.orbit_corrector_strength_weight)
            self.report['initial']['correction'] = self.initial_result.report
            if self.initial_result.report['status'] == 'interrupted':
                raise KeyboardInterrupt
            if (not self.initial_result.report['on_momentum_ready']
                    or self.initial_result.report['status'] in ('failed', 'not_ready')):
                raise ValueError('Initial correction did not meet the on-momentum goals')
            self._accept_point(self.beta_star_scale, self.initial_result)

            self._squeeze()
        except KeyboardInterrupt:
            self.status = 'interrupted'
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
            self.status = 'failed'
            self.report['error'] = str(error)
        except Exception:
            self.status = 'failed'
            raise
        finally:
            if self.accepted_values is not None:
                self.line.set(self.control_names, self.accepted_values)
            self._update_report()
        return SimpleNamespace(twiss=self.twiss, beta_star_scale=self.beta_star_scale, report=self.report)

    def _prepare(self, beta_star_scale, co_guess):
        started = perf_counter()
        self.log(f'Preparing models at beta* scale {beta_star_scale:.8f}', flush=True)
        # Release response cycles before allocating the next point's models.
        self.correction = self.models = None
        gc.collect()
        self.line.set(self.optics_scan.strengths(beta_star_scale))
        orbit = self.orbit_measurement.run(co_guess=co_guess)
        self.models = prepare_models(self.line, orbit_measurement=self.orbit_measurement, orbit=orbit,
                                     phase_rng=self.phase_rng, settings=self.settings)
        self.correction = CommissioningCorrection(self.line,
            orbit_cleanup=self.models.orbit_cleanup, coupling_optimizer=self.models.coupling,
            optics_optimizer=self.models.optics, tune_optimizer=self.models.tunes, log=self.log)
        self.preparation_seconds = perf_counter() - started

    def _clean_initial_orbit(self):
        started = perf_counter()
        self.log('Cleaning the initial orbit and selecting its weight.', flush=True)
        self.cleanup = self.models.orbit_cleanup.run()
        self.report['initial']['orbit_cleanup_seconds'] = perf_counter() - started
        if not self.cleanup.report['ready_for_optics']:
            raise ValueError('Orbit cleanup did not reach the BPM bounds')
        orbit_corrector_strength_weight = self.cleanup.report['selected_state']['corrector_strength_weight']
        if orbit_corrector_strength_weight is not None:
            self.orbit_corrector_strength_weight = orbit_corrector_strength_weight

    def _find_initial_twiss(self):
        started = perf_counter()
        self.initial_optics = self.correction.tune_correction.find_stable_twiss(
            co_guess=self.cleanup.orbit.particle_on_co, tune_step=self.settings.tunes.scan_step)
        self.report['initial']['twiss_seconds'] = perf_counter() - started
        self.report['initial']['twiss'] = self.initial_optics.report
        if self.initial_optics.twiss is None:
            raise ValueError('No stable full Twiss found in the tune scan')
        return self.initial_optics.twiss

    def _squeeze(self):
        while self.beta_star_scale > 1.:
            log_beta_step = min(self.next_log_beta_step, np.log(self.beta_star_scale))
            target_beta_star_scale = (1. if log_beta_step == np.log(self.beta_star_scale)
                                     else self.beta_star_scale * np.exp(-log_beta_step))
            trial = self._try_destination(target_beta_star_scale, log_beta_step)
            if trial['accepted']:
                if trial['correction']['iterations_attempted'] <= 4:
                    self.next_log_beta_step = min(1.5 * log_beta_step, self.max_log_beta_step)
                else:
                    self.next_log_beta_step = log_beta_step
            elif log_beta_step / 2 < self.min_log_beta_step:
                self.status = 'minimum_step'
                return
            else:
                self.next_log_beta_step = log_beta_step / 2
        self.status = 'completed'

    def _try_destination(self, target_beta_star_scale, log_beta_step):
        started = perf_counter()
        trial = dict(index=len(self.history)+1, from_factor=self.beta_star_scale,
            to_factor=float(target_beta_star_scale), log_step=float(log_beta_step), accepted=False)
        self.history.append(trial)
        self.log(f'SQUEEZE {trial["index"]}: {self.beta_star_scale:.8f} -> {target_beta_star_scale:.8f}', flush=True)
        orbit_failure_budget = SimpleNamespace(total=0, consecutive=0)
        try:
            self._prepare(target_beta_star_scale, self.twiss.particle_on_co)
            trial['preparation_seconds'] = self.preparation_seconds
            self.correction.coupling_correction.orbit_failure_budget = orbit_failure_budget
            self.correction.optics_correction.orbit_failure_budget = orbit_failure_budget
            twiss = self._clean_destination_orbit(orbit_failure_budget)
            result = self.correction.correct(twiss=twiss,
                max_iterations=self.settings.max_iterations, settings=self.settings,
                orbit_corrector_strength_weight=self.orbit_corrector_strength_weight)
            trial['correction'] = result.report
            if result.report['status'] == 'interrupted':
                raise KeyboardInterrupt
            trial['accepted'] = bool(result.report['on_momentum_ready']
                and result.report['status'] not in ('failed', 'not_ready'))
            if trial['accepted']:
                self._accept_point(target_beta_star_scale, result)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError, OrbitCorrectionLimit) as error:
            trial['error'] = str(error)
        finally:
            self.line.set(self.control_names, self.accepted_values)
            trial.update(orbit_failures=orbit_failure_budget.total, seconds=perf_counter()-started)
        self.log(f'  {"ACCEPTED" if trial["accepted"] else "REJECTED"} in {trial["seconds"]:.1f} s', flush=True)
        return trial

    def _clean_destination_orbit(self, orbit_failure_budget):
        try:
            orbit_cleanup = self.models.orbit_cleanup
            cleaned_orbit = orbit_cleanup.correct_orbit_at_fixed_weight(
                orbit=orbit_cleanup.initial_state.orbit,
                corrector_strength_weight=self.orbit_corrector_strength_weight)
            if not cleaned_orbit.report['ready']:
                raise ValueError('Destination baseline orbit is outside the BPM bounds')
            return self.line.twiss4d(chrom=False, co_guess=cleaned_orbit.orbit.particle_on_co)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError):
            orbit_failure_budget.total += 1
            raise

    def _accept_point(self, beta_star_scale, result):
        self.beta_star_scale = float(beta_star_scale)
        self.twiss = result.twiss
        self.metrics = self.correction.evaluate(result.measurement)
        self.accepted_values = np.array(self.line.get(self.control_names))

    def _update_report(self):
        """Summarize the retained state and attempts for interactive inspection."""
        self.report.update(status=self.status, beta_factor=self.beta_star_scale,
            next_log_step=self.next_log_beta_step, metrics=self.metrics, total_seconds=perf_counter()-self.started,
            nominal_reached=self.beta_star_scale == 1. and self.accepted_values is not None,
            chromaticity_checked=False, ready_for_squeeze=False,
            accepted_steps=sum(trial['accepted'] for trial in self.history),
            orbit_corrector_strength_weight=self.orbit_corrector_strength_weight,
            settings=self.settings)
