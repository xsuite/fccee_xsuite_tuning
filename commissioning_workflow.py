"""Orbit cleanup, correction at the starting optics, and adaptive beta squeeze."""

import gc
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from commissioning_correction import prepare_models, CommissioningCorrection
from correction_with_orbit import OrbitCorrectionLimit
import commissioning_io as output


class CommissioningWorkflow:
    """Correct each optics point before advancing; chromaticity is unchecked."""

    def __init__(self, line, *, scan, measurement, rng, model_settings, correction_settings,
                 output_dir, initial_max_iterations=40, max_iterations=10, tune_scan_step=.05,
                 initial_reduction=.30, max_reduction=.50, min_reduction=.01, log=print):
        self.line, self.scan, self.measurement, self.rng = line, scan, measurement, rng
        self.model_settings = model_settings
        self.correction_settings = dict(correction_settings)
        self.initial_max_iterations, self.max_iterations = initial_max_iterations, max_iterations
        self.tune_scan_step = tune_scan_step
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.initial_step, self.max_step, self.min_step = -np.log1p(-np.array(
            [initial_reduction, max_reduction, min_reduction]))
        self.log = log
        self.models = self.correction = None
        circuits = line.metadata['correction_knobs']
        self.trim_names = list(dict.fromkeys(
            circuits['orbit']['x']['knobs'] + circuits['orbit']['y']['knobs']
            + [name for group in ('coupling', 'optics', 'tunes', 'chromaticity')
               for name in circuits[group]['knobs']]))
        self.control_names = scan.knob_names + self.trim_names

    def run(self, *, beta_factor, co_guess, resume=False, next_step=None):
        """Correct the starting point, then squeeze; resume skips startup orbit cleanup."""
        self.started = perf_counter()
        self.factor = float(beta_factor)
        self.next_step = self.initial_step if next_step is None else float(next_step)
        self.history = []
        self.status = 'running'
        self.accepted_values = None
        self.twiss = self.metrics = self.initial_result = None
        self.cleanup = self.initial_optics = None
        self.report = dict(initial_beta_factor=self.factor, resume=resume, initial={}, attempts=self.history)
        try:
            # Prepare once: startup cleanup and correction share these models.
            self._prepare(self.factor, co_guess)
            self.report['initial']['preparation_seconds'] = self.preparation_seconds
            if resume:
                initial_twiss = self.line.twiss4d(chrom=False, co_guess=co_guess)
            else:
                self._clean_initial_orbit()
                initial_twiss = self._find_initial_twiss()

            # The same fixed-optics correction is used at entry and every destination.
            self.initial_result = self.correction.correct(twiss=initial_twiss,
                max_iterations=self.initial_max_iterations, **self.correction_settings)
            self.report['initial']['correction'] = self.initial_result.report
            output.save_combined_correction(self.line, self.models.optics, self.initial_result,
                                            self.output_dir / 'correction')
            if self.initial_result.report['status'] == 'interrupted':
                raise KeyboardInterrupt
            if (not self.initial_result.report['on_momentum_ready']
                    or self.initial_result.report['status'] in ('failed', 'not_ready')):
                raise ValueError('Initial correction did not meet the on-momentum goals')
            self._accept_point(self.factor, self.initial_result)
            output.save_commissioning_checkpoint(self)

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
                if self.status != 'completed':
                    output.save_commissioning_checkpoint(self)
            output.save_commissioning_report(self, elapsed=perf_counter()-self.started)
        return SimpleNamespace(twiss=self.twiss, beta_factor=self.factor, report=self.report)

    def _prepare(self, factor, co_guess):
        started = perf_counter()
        self.log(f'Preparing models at beta factor {factor:.8f}', flush=True)
        # Release response cycles before allocating the next point's models.
        self.correction = self.models = None
        gc.collect()
        self.line.set(self.scan.strengths(factor))
        orbit = self.measurement.run(co_guess=co_guess)
        self.models = prepare_models(self.line, measurement=self.measurement, orbit=orbit,
                                     rng=self.rng, **self.model_settings)
        self.correction = CommissioningCorrection(self.line,
            orbit_cleanup=self.models.orbit_cleanup, coupling_optimizer=self.models.coupling,
            optics_optimizer=self.models.optics, tune_optimizer=self.models.tunes, log=self.log)
        self.preparation_seconds = perf_counter() - started

    def _clean_initial_orbit(self):
        started = perf_counter()
        self.log('Cleaning the initial orbit and selecting its weight.', flush=True)
        self.cleanup = self.models.orbit_cleanup.run()
        self.report['initial']['orbit_cleanup_seconds'] = perf_counter() - started
        output.save_orbit_cleanup(self.line, self.models.reference, self.cleanup, None,
                                  self.output_dir / 'orbit_cleanup')
        if not self.cleanup.report['ready_for_optics']:
            raise ValueError('Orbit cleanup did not reach the BPM bounds')
        weight = self.cleanup.report['selected_state']['corrector_strength_weight']
        if weight is not None:
            self.correction_settings['orbit_corrector_strength_weight'] = weight

    def _find_initial_twiss(self):
        started = perf_counter()
        self.initial_optics = self.correction.tune_correction.find_stable_twiss(
            co_guess=self.cleanup.orbit.particle_on_co, tune_step=self.tune_scan_step)
        self.report['initial']['twiss_seconds'] = perf_counter() - started
        self.report['initial']['twiss'] = self.initial_optics.report
        output.save_initial_twiss(self.initial_optics, self.output_dir)
        if self.initial_optics.twiss is None:
            raise ValueError('No stable full Twiss found in the tune scan')
        return self.initial_optics.twiss

    def _squeeze(self):
        while self.factor > 1.:
            step = min(self.next_step, np.log(self.factor))
            destination = 1. if step == np.log(self.factor) else self.factor * np.exp(-step)
            trial = self._try_destination(destination, step)
            if trial['accepted']:
                if trial['correction']['iterations_attempted'] <= 4:
                    self.next_step = min(1.5 * step, self.max_step)
                else:
                    self.next_step = step
                output.save_commissioning_checkpoint(self)
            elif step / 2 < self.min_step:
                self.status = 'minimum_step'
                return
            else:
                self.next_step = step / 2
            output.save_commissioning_report(self, elapsed=perf_counter()-self.started)
        self.status = 'completed'

    def _try_destination(self, destination, step):
        started = perf_counter()
        trial = dict(index=len(self.history)+1, from_factor=self.factor,
            to_factor=float(destination), log_step=float(step), accepted=False)
        self.history.append(trial)
        self.log(f'SQUEEZE {trial["index"]}: {self.factor:.8f} -> {destination:.8f}', flush=True)
        budget = SimpleNamespace(total=0, consecutive=0)
        try:
            self._prepare(destination, self.twiss.particle_on_co)
            trial['preparation_seconds'] = self.preparation_seconds
            self.correction.coupling_correction.orbit_failure_budget = budget
            self.correction.optics_correction.orbit_failure_budget = budget
            twiss = self._clean_destination_orbit(budget)
            result = self.correction.correct(twiss=twiss,
                max_iterations=self.max_iterations, **self.correction_settings)
            trial['correction'] = result.report
            if result.report['status'] == 'interrupted':
                raise KeyboardInterrupt
            trial['accepted'] = bool(result.report['on_momentum_ready']
                and result.report['status'] not in ('failed', 'not_ready'))
            if trial['accepted']:
                self._accept_point(destination, result)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError, OrbitCorrectionLimit) as error:
            trial['error'] = str(error)
        finally:
            self.line.set(self.control_names, self.accepted_values)
            trial.update(orbit_failures=budget.total, seconds=perf_counter()-started)
        self.log(f'  {"ACCEPTED" if trial["accepted"] else "REJECTED"} in {trial["seconds"]:.1f} s', flush=True)
        return trial

    def _clean_destination_orbit(self, budget):
        try:
            orbit_cleanup = self.models.orbit_cleanup
            baseline = orbit_cleanup.correct_orbit_at_fixed_weight(
                orbit=orbit_cleanup.initial_state.orbit,
                corrector_strength_weight=self.correction_settings['orbit_corrector_strength_weight'])
            if not baseline.report['ready']:
                raise ValueError('Destination baseline orbit is outside the BPM bounds')
            return self.line.twiss4d(chrom=False, co_guess=baseline.orbit.particle_on_co)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError):
            budget.total += 1
            raise

    def _accept_point(self, factor, result):
        self.factor = float(factor)
        self.twiss = result.twiss
        self.metrics = self.correction.evaluate(result.measurement)
        self.accepted_values = np.array(self.line.get(self.control_names))
