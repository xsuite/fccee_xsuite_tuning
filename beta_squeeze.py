"""Adaptive beta squeeze with on-momentum correction; chromaticity is unchecked."""

import gc
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from commissioning_workflow import prepare_models, CommissioningCorrection
from correction_with_orbit import OrbitCorrectionLimit


class OpticsScan:
    """Linearly interpolate absolute nominal strengths in the scheduled beta factor."""

    def __init__(self, directory):
        directory = Path(directory)
        summary = json.loads((directory / 'scan_summary.json').read_text())
        self.files = sorted(summary, key=lambda name: summary[name]['beta_factor'])
        self.factors = np.array([summary[name]['beta_factor'] for name in self.files])
        points = [json.loads((directory / name).read_text()) for name in self.files]
        self.knob_names = list(points[0])
        self.values = np.array([[point[name] for name in self.knob_names] for point in points])

    def strengths(self, factor):
        if not self.factors[0] <= factor <= self.factors[-1]:
            raise ValueError('Requested beta factor lies outside the saved optics scan')
        return {name: float(np.interp(factor, self.factors, self.values[:, j]))
                for j, name in enumerate(self.knob_names)}


class BetaSqueeze:
    """Retain only destinations meeting all on-momentum goals; preserve RNG progress."""

    def __init__(self, line, *, scan, measurement, rng, model_settings, correction_settings,
                 output_dir, initial_reduction=.30, max_reduction=.50, min_reduction=.01,
                 log=print):
        self.line, self.scan, self.measurement, self.rng = line, scan, measurement, rng
        self.model_settings, self.correction_settings = model_settings, correction_settings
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

    def _prepare(self, factor, co_guess):
        # Optimizers retain response cycles; release the old destination before allocation.
        self.correction = self.models = None
        gc.collect()
        self.line.set(self.scan.strengths(factor))
        orbit = self.measurement.run(co_guess=co_guess)
        self.models = prepare_models(self.line, measurement=self.measurement, orbit=orbit,
                                     rng=self.rng, **self.model_settings)
        self.correction = CommissioningCorrection(self.line,
            orbit_cleanup=self.models.orbit_cleanup, coupling_optimizer=self.models.coupling,
            optics_optimizer=self.models.optics, tune_optimizer=self.models.tunes, log=self.log)

    def run(self, *, beta_factor, co_guess, next_step=None):
        """Squeeze to factor one, or return the last accepted checkpoint on failure."""
        started = perf_counter()
        self.factor = float(beta_factor)
        self.next_step = self.initial_step if next_step is None else float(next_step)
        self.history = []
        self.status = 'running'
        self.accepted_values = np.array(self.line.get(self.control_names))
        self.twiss = None
        self.metrics = None
        self.report = dict(chromaticity_checked=False, ready_for_squeeze=False, attempts=self.history,
            initial_beta_factor=self.factor, correction_settings=self.correction_settings,
            model_settings={key: vars(value) if isinstance(value, SimpleNamespace) else value
                            for key, value in self.model_settings.items()})
        # Validate the input afresh; this experiment deliberately bypasses only chromaticity.
        entry_started = perf_counter()
        try:
            self._prepare(self.factor, co_guess)
            self.twiss = self.line.twiss4d(chrom=False, co_guess=co_guess)
            measured = self.models.phase_measurement.from_twiss(self.twiss)
            self.metrics = self.correction.evaluate(measured)
            if not self.metrics['on_momentum_ready']:
                raise ValueError('Squeeze input does not meet the on-momentum goals')
            self.report['entry_preparation_seconds'] = perf_counter() - entry_started
            self.report['entry_checkpoint_seconds'] = self._save_checkpoint()

            while self.factor > 1.:
                step = min(self.next_step, np.log(self.factor))
                destination = max(1., self.factor * np.exp(-step))
                # Avoid a final roundoff-sized step past the exact endpoint.
                if step == np.log(self.factor):
                    destination = 1.
                trial = dict(index=len(self.history)+1, from_factor=self.factor,
                    to_factor=float(destination), log_step=float(step), accepted=False,
                    preparation_seconds=0., correction_seconds=0.)
                self.history.append(trial)
                self.log(f'SQUEEZE {trial["index"]}: {self.factor:.8f} -> {destination:.8f}', flush=True)
                trial_started = perf_counter()
                budget = SimpleNamespace(total=0, consecutive=0)
                phase = 'preparation_seconds'
                recovering_baseline = False
                try:
                    phase_started = perf_counter()
                    self._prepare(destination, self.twiss.particle_on_co)
                    trial['preparation_seconds'] = perf_counter() - phase_started
                    self.correction.coupling_correction.orbit_failure_budget = budget
                    self.correction.optics_correction.orbit_failure_budget = budget
                    phase = 'correction_seconds'
                    phase_started = perf_counter()
                    recovering_baseline = True
                    baseline = self.models.orbit_cleanup.correct_orbit_at_fixed_weight(
                        orbit=self.models.orbit_cleanup.initial_state.orbit,
                        corrector_strength_weight=self.correction_settings['orbit_corrector_strength_weight'])
                    if not baseline.report['ready']:
                        raise ValueError('Destination baseline orbit is outside the BPM bounds')
                    trial_twiss = self.line.twiss4d(chrom=False, co_guess=baseline.orbit.particle_on_co)
                    recovering_baseline = False
                    result = self.correction.correct(twiss=trial_twiss, **self.correction_settings)
                    trial['correction_seconds'] = perf_counter() - phase_started
                    trial['correction'] = result.report
                    if result.report['status'] == 'interrupted':
                        raise KeyboardInterrupt
                    trial['accepted'] = bool(result.report['on_momentum_ready']
                        and result.report['status'] not in ('failed', 'not_ready'))
                    if trial['accepted']:
                        self.factor = float(destination)
                        self.twiss = result.twiss
                        self.metrics = self.correction.evaluate(result.measurement)
                        self.accepted_values = np.array(self.line.get(self.control_names))
                        if result.report['iterations_attempted'] <= 4:
                            self.next_step = min(1.5 * step, self.max_step)
                        else:
                            self.next_step = step
                except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError, OrbitCorrectionLimit) as error:
                    trial['error'] = str(error)
                    if recovering_baseline:
                        budget.total += 1
                finally:
                    self.line.set(self.control_names, self.accepted_values)
                    if not trial[phase]:
                        trial[phase] = perf_counter() - phase_started
                    trial.update(orbit_failures=budget.total, seconds=perf_counter()-trial_started)
                self.log(f'  {"ACCEPTED" if trial["accepted"] else "REJECTED"} '
                    f'in {trial["seconds"]:.1f} s; preparation {trial["preparation_seconds"]:.1f} s, '
                    f'correction {trial["correction_seconds"]:.1f} s', flush=True)
                if trial['accepted']:
                    trial['checkpoint_seconds'] = self._save_checkpoint()
                elif step / 2 < self.min_step:
                    self.status = 'minimum_step'
                    break
                else:
                    self.next_step = step / 2
                self._save_report(perf_counter()-started)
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
            self.line.set(self.control_names, self.accepted_values)
            if self.status != 'completed' and self.twiss is not None and self.metrics is not None:
                self._save_checkpoint()
            self._save_report(perf_counter()-started)
        self.log(f'Squeeze {self.status}: beta factor {self.factor:.8f}; '
                 f'{self.report["total_seconds"]:.1f} s', flush=True)
        return SimpleNamespace(twiss=self.twiss, beta_factor=self.factor, report=self.report)

    def _save_checkpoint(self):
        started = perf_counter()
        metadata = self.line.metadata.setdefault('commissioning', {})
        metadata.update(stage='squeeze_without_chromaticity', ready_for_squeeze=False,
            on_momentum_ready=self.metrics['on_momentum_ready'], chromaticity_checked=False,
            phase_rng_state=self.rng.bit_generator.state)
        self.line.metadata['squeeze'] = dict(beta_factor=self.factor, next_log_step=self.next_step,
            orbit_corrector_strength_weight=self.correction_settings['orbit_corrector_strength_weight'])
        temporary = self.output_dir / 'checkpoint.tmp.json'
        self.line.to_json(temporary)
        temporary.replace(self.output_dir / 'checkpoint.json')
        self.twiss.particle_on_co.to_json(self.output_dir / 'orbit_guess.json')
        return perf_counter() - started

    def _save_report(self, elapsed):
        self.report.update(status=self.status, beta_factor=self.factor, next_log_step=self.next_step,
            nominal_reached=self.factor == 1., metrics=self.metrics, total_seconds=elapsed,
            accepted_steps=sum(trial['accepted'] for trial in self.history))
        (self.output_dir / 'summary.json').write_text(json.dumps(self.report, indent=2)+'\n')
