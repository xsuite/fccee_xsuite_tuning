"""Reusable on-momentum commissioning loop at one nominal optics setting."""

import logging
from types import SimpleNamespace
from time import perf_counter

import numpy as np

import corr_coupling
import corr_optics
import corr_tune
import orbit_cleanup as orbit_module
from beam_measurements import CouplingMeasurement, DispersionMeasurement, TuneMeasurement


logger = logging.getLogger(__name__)


def prepare_models(line, *, orbit_measurement, orbit, settings, phase_rng):
    """Build clean responses and all five SVDs; restore the installed machine."""
    started = perf_counter()
    logger.info('Preparing correction responses and SVDs.')
    circuits = line.metadata['correction_knobs']
    switches = {name: float(line[name]) for key, name in circuits['switches'].items()
                if key != 'nonlinear'}
    tune_knobs = circuits['tunes']['knobs']
    saved_tune_values = line.get(tune_knobs)
    try:
        line.set(dict.fromkeys(switches, 0.))
        reference = line.twiss4d(chrom=False)
        bpm_names = list(dict.fromkeys(circuits['orbit']['x']['monitors']
                                      + circuits['orbit']['y']['monitors']))
        orbit_cleanup = orbit_module.OrbitCleanup(line=line, reference=reference,
            measurement=orbit_measurement, orbit=orbit, settings=settings.orbit)
        dispersion_measurement = DispersionMeasurement(line)
        tune_measurement = TuneMeasurement(line)
        coupling_measurement = CouplingMeasurement(line,
            dispersion_measurement=dispersion_measurement, tune_measurement=tune_measurement)
        coupling = corr_coupling.build_coupling_corr_optimizer(line=line, reference=reference,
            observation_names=bpm_names, settings=settings.coupling, measurement=coupling_measurement)
        phase_measurement = corr_optics.PhaseOpticsMeasurement(line=line, reference=reference,
            observation_names=bpm_names, noise_std=settings.optics.phase_noise_std, rng=phase_rng,
            dispersion_measurement=dispersion_measurement, tune_measurement=tune_measurement)
        optics = corr_optics.build_phase_optics_corr_optimizer(line=line, reference=reference,
            measurement=phase_measurement, interaction_points=settings.optics.interaction_points,
            settings=settings.optics)
        line.set(tune_knobs, np.zeros(len(tune_knobs)))
        line[circuits['switches']['tunes']] = 1.
        tunes = corr_tune.build_tune_corr_optimizer(line=line, reference=reference,
            settings=settings.tunes, measurement=tune_measurement)
        orbit_svds = [opt.response.svd for opt in orbit_cleanup.optimizers]
        coupling_svd, optics_svd, tune_svd = coupling.response.svd, optics.response.svd, tunes.response.svd
    finally:
        line.set(tune_knobs, saved_tune_values)
        line.set(switches)
    logger.info('Correction responses and SVDs prepared in %.1f s.', perf_counter()-started)
    return SimpleNamespace(reference=reference, orbit_cleanup=orbit_cleanup, coupling=coupling,
        optics=optics, tunes=tunes, phase_measurement=phase_measurement, orbit_svds=orbit_svds,
        coupling_svd=coupling_svd, optics_svd=optics_svd, tune_svd=tune_svd,
        coupling_measurement=coupling_measurement, dispersion_measurement=dispersion_measurement,
        tune_measurement=tune_measurement)


class CommissioningCorrection:
    """Coupling and optics with inner orbit/tunes, without chromaticity correction."""

    def __init__(self, line, *, orbit_cleanup, coupling_optimizer, optics_optimizer,
                 tune_optimizer):
        self.line = line
        self.orbit_cleanup = orbit_cleanup
        self.coupling_optimizer = coupling_optimizer
        self.optics_optimizer = optics_optimizer
        self.tune_optimizer = tune_optimizer
        self.tune_correction = corr_tune.TuneCorrection(line,
            tune_optimizer=tune_optimizer, orbit_correction=orbit_cleanup)
        self.coupling_correction = corr_coupling.CouplingCorrection(line,
            coupling_optimizer=coupling_optimizer, orbit_correction=orbit_cleanup,
            tune_correction=self.tune_correction)
        self.optics_correction = corr_optics.OpticsCorrection(line,
            optics_optimizer=optics_optimizer, orbit_correction=orbit_cleanup,
            tune_correction=self.tune_correction)
        self.knob_names = list(dict.fromkeys(self.coupling_correction.knob_names
                                            + self.optics_correction.knob_names))

    def evaluate(self, measured_optics):
        """Check all on-momentum goals on one retained measurement."""
        acquisition = measured_optics.acquisition
        coupling, optics, tunes = self.coupling_optimizer, self.optics_optimizer, self.tune_optimizer
        coupling_settings = coupling.settings
        orbit_settings = self.orbit_cleanup.settings
        orbit_measurement = self.orbit_cleanup.measurement
        measured_coupling = acquisition.get(coupling.measurement)
        measured_tunes = acquisition.get(tunes.measurement)
        coupling_metrics = coupling.compute_metrics(measured_coupling)
        coupling_metrics = dict(c_minus=coupling_metrics['c_minus'], dy_rms=coupling_metrics['dy_rms'],
                                coupling_rms=coupling_metrics['coupling_rms'].tolist())
        optics_metrics = optics.compute_metrics(measured_optics)
        orbit = acquisition.get(orbit_measurement)
        readings = np.array([orbit.bx, orbit.by])
        orbit_ready = bool(np.all(np.isfinite(readings))
            and np.all(np.sqrt(np.mean(readings**2, axis=1)) <= orbit_settings.max_bpm_rms)
            and np.max(np.abs(readings)) <= orbit_settings.max_bpm_abs)
        coupling_target_met = bool(abs(coupling_metrics['c_minus']) < coupling_settings.c_minus_tol
            and coupling_metrics['dy_rms'] < coupling_settings.dispersion_rms_tol)
        optics_target_met = optics.goal(measured_optics)
        tune_target_met = tunes.goal(measured_tunes)
        on_momentum_ready = orbit_ready and coupling_target_met and optics_target_met and tune_target_met
        return dict(coupling=coupling_metrics,
            phase_optics={key: np.asarray(value).tolist() for key, value in optics_metrics.items()},
            orbit_ready=orbit_ready, coupling_target_met=coupling_target_met,
            optics_target_met=optics_target_met, tune_target_met=tune_target_met,
            on_momentum_ready=on_momentum_ready)

    def correct(self, *, twiss, settings, max_iterations, orbit_corrector_strength_weight,
                max_orbit_failures=None, max_consecutive_orbit_failures=None):
        """Alternate stages, sharing a total allowance through their reported counts.

        Orbit-failure limits default to None for initial commissioning. Squeeze
        callers supply a total per destination and a consecutive limit per direction.
        """
        started = perf_counter()
        line = self.line
        coupling_correction, optics_correction = self.coupling_correction, self.optics_correction
        coupling_settings = self.coupling_optimizer.settings
        phase_measurement = self.optics_optimizer.measurement
        measured_optics = phase_measurement.from_twiss(twiss)
        initial_measurement = measured_optics
        orbit_options = dict(max_iterations=1, alternate_orbit=True,
            orbit_corrector_strength_weight=orbit_corrector_strength_weight,
            max_consecutive_orbit_failures=max_consecutive_orbit_failures)
        orbit_failures = 0
        all_knobs = self.knob_names
        history = []
        stage_seconds = dict(coupling=0., optics=0.)
        status = 'iteration_limit'
        stop_reason = None
        self.coupling_result = self.optics_result = None
        for iteration in range(1, max_iterations + 1):
            previous_values = np.array(line.get(all_knobs))
            iteration_report = dict(iteration=iteration, stages={})
            history.append(iteration_report)
            for stage in ('coupling', 'optics'):
                stage_started = perf_counter()
                orbit_options['max_orbit_failures'] = (
                    None if max_orbit_failures is None else max_orbit_failures - orbit_failures)
                if stage == 'coupling':
                    # The repeated coupling goal includes vertical dispersion.
                    coupling_result = coupling_correction.correct(
                        measured=measured_optics.acquisition.get(self.coupling_optimizer.measurement),
                        gains=settings.coupling.gains, rescale_tunes=settings.coupling.rescale_tunes,
                        c_minus_tol=coupling_settings.c_minus_tol,
                        dispersion_rms_tol=coupling_settings.dispersion_rms_tol,
                        alternate_tunes=settings.alternate_tunes, tune_gains=settings.tunes.gains,
                        min_iterations=0, **orbit_options)
                    self.coupling_result = stage_result = coupling_result
                else:
                    # Judge optics only after the orbit and provisional tune adjustments.
                    optics_result = optics_correction.correct(
                        measured=measured_optics, gains=settings.optics.gains,
                        alternate_tunes=settings.alternate_tunes, tune_gains=settings.tunes.gains,
                        noise_margin_sigma=settings.optics.noise_margin_sigma, **orbit_options)
                    self.optics_result = stage_result = optics_result
                stage_seconds[stage] += perf_counter() - stage_started
                iteration_report['stages'][stage] = stage_result.report
                orbit_failures += stage_result.report['orbit_failures']
                if max_orbit_failures is not None and orbit_failures >= max_orbit_failures:
                    # Reject before acquiring more observables or starting another stage.
                    status, stop_reason = 'failed', 'orbit_failure_limit'
                    break
                if stage == 'optics':
                    measured_optics = optics_result.measurement
                twiss = stage_result.twiss
                if measured_optics.twiss is not twiss:
                    measured_optics = stage_result.measurement.acquisition.get(phase_measurement)
                if stage_result.report['status'] in ('failed', 'not_ready', 'interrupted'):
                    status = stage_result.report['status']
                    break

            metrics = self.evaluate(measured_optics)
            iteration_report.update(metrics)
            logger.info(f'Outer iteration {iteration}: C-={metrics["coupling"]["c_minus"]:.3g}, '
                     f'Dy RMS={metrics["coupling"]["dy_rms"]:.3g} m, '
                     f'phase RMS={metrics["phase_optics"]["phase_rms"]}, '
                     f'Dx RMS={metrics["phase_optics"]["dx_rms"]:.3g} m, '
                     f'tune errors={metrics["phase_optics"]["tune_error"]}')
            if status in ('failed', 'not_ready', 'interrupted'):
                break
            if metrics['on_momentum_ready']:
                status = 'converged'
                break
            if np.array_equal(line.get(all_knobs), previous_values):
                status = 'stalled'
                break
        report = dict(status=status, stop_reason=stop_reason, orbit_failures=orbit_failures,
            history=history, iterations_attempted=len(history),
            orbit_corrector_strength_weight=orbit_corrector_strength_weight,
            correction_seconds=perf_counter()-started, stage_seconds=stage_seconds, **metrics)
        logger.info('Combined correction %s after %d iterations in %.1f s.',
                    status, len(history), report['correction_seconds'])
        self.result = SimpleNamespace(initial_measurement=initial_measurement,
                                      measurement=measured_optics, twiss=twiss, report=report)
        return self.result
