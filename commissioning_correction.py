"""Combined correction at one nominal optics setting, with optional chromatic stages."""

import logging
from types import SimpleNamespace
from time import perf_counter

import numpy as np

import corr_coupling
import corr_chromaticity
import corr_chromatic_coupling
import corr_optics
import corr_tune
import orbit_cleanup as orbit_module
from corr_orbit import OrbitMeasurement
from beam_measurements import CouplingMeasurement, DispersionMeasurement, TuneMeasurement


logger = logging.getLogger(__name__)


class CommissioningCorrection:
    """Prepare and correct one nominal optics point, with optional chromatic stages.

    Construction builds the clean responses and SVDs and restores the machine.
    Call correct() to alternate coupling/optics with inner orbit/tunes.
    Set enabled.chromaticity to correct Q' once on-momentum goals pass.
    Set enabled.chromatic_coupling for a direct skew-sextupole step after each pass;
    its corrected-machine response is built only on first use.
    """

    def __init__(self, line, *, settings, measurement_rngs):
        self.line = line
        self.enabled = SimpleNamespace(coupling=True, optics=True,
                                       chromaticity=False, chromatic_coupling=False)
        self.build_optimizers(settings=settings, measurement_rngs=measurement_rngs)

    def build_optimizers(self, *, settings, measurement_rngs):
        """Build measurements, optimizers, SVDs and their correction stages.

        Uses the currently installed nominal optics and restores machine settings.
        Calling again replaces the previous models without acquiring the machine orbit.
        """
        started = perf_counter()
        logger.info('Preparing correction responses and SVDs.')
        line = self.line
        circuits = line.metadata['correction_knobs']

        # Save the machine settings before building the clean reference models.
        switches = {name: float(line[name]) for key, name in circuits['switches'].items()
                    if key != 'nonlinear'}
        tune_knobs = circuits['tunes']['knobs']
        saved_tune_values = line.get(tune_knobs)

        # Compute nominal optics with errors and correction trims off.
        line.set(dict.fromkeys(switches, 0.))
        self.reference_twiss = line.twiss4d(chrom=False)
        bpm_names = list(dict.fromkeys(circuits['orbit']['x']['monitors']
                                      + circuits['orbit']['y']['monitors']))

        # Build the orbit measurement and both orbit optimizers.
        self.orbit_measurement = OrbitMeasurement(line, noise_std=settings.orbit.noise_std,
            rng=measurement_rngs.orbit)
        self.orbit_cleanup = orbit_module.OrbitCleanup(line=line, reference=self.reference_twiss,
            measurement=self.orbit_measurement, settings=settings.orbit)

        # Share dispersion and tune measurements across correction stages.
        self.dispersion_measurement = DispersionMeasurement(line)
        self.tune_measurement = TuneMeasurement(line)

        # Build coupling correction with C-minus and vertical-dispersion goals.
        self.coupling_measurement = CouplingMeasurement(line,
            rdt_noise_std=settings.coupling.rdt_noise_std, rng=measurement_rngs.coupling,
            dispersion_measurement=self.dispersion_measurement, tune_measurement=self.tune_measurement)
        self.coupling_optimizer = corr_coupling.build_coupling_corr_optimizer(
            line=line, reference=self.reference_twiss, observation_names=bpm_names,
            settings=settings.coupling, measurement=self.coupling_measurement)
        self.coupling_optimizer.c_minus_tol = settings.coupling.c_minus_tol
        self.coupling_optimizer.dy_rms_tol = settings.coupling.dispersion_rms_tol
        # Commissioning has no separate RDT or IP readiness gates.
        self.coupling_optimizer.rdt_rms_tol = np.inf
        self.coupling_optimizer.rdt_ip_tol = self.coupling_optimizer.dy_ip_tol = np.inf

        # Build phase-optics correction with the supplied phase-noise stream.
        self.phase_measurement = corr_optics.PhaseOpticsMeasurement(line=line, reference=self.reference_twiss,
            observation_names=bpm_names, noise_std=settings.optics.phase_noise_std, rng=measurement_rngs.phase,
            dispersion_measurement=self.dispersion_measurement, tune_measurement=self.tune_measurement)
        self.optics_optimizer = corr_optics.build_phase_optics_corr_optimizer(
            line=line, reference=self.reference_twiss, measurement=self.phase_measurement,
            interaction_points=settings.optics.interaction_points, settings=settings.optics)

        # Build Q' targets and the four-family response at nominal nonlinear strength.
        chromaticity_reference = line.twiss4d(chrom=True, delta_chrom=settings.chromaticity.delta_chrom)
        chromaticity_knobs = circuits['chromaticity']['knobs']
        saved_chromaticity_values = line.get(chromaticity_knobs)
        line.set(chromaticity_knobs, np.zeros(len(chromaticity_knobs)))
        line[circuits['switches']['chromaticity']] = 1.
        self.chromaticity_optimizer = corr_chromaticity.build_chromaticity_corr_optimizer(
            line=line, reference=chromaticity_reference, settings=settings.chromaticity,
            delta_chrom=settings.chromaticity.delta_chrom)
        line[circuits['switches']['chromaticity']] = 0.
        line.set(chromaticity_knobs, saved_chromaticity_values)

        # Enable tune knobs at zero trim to compute their response.
        line.set(tune_knobs, np.zeros(len(tune_knobs)))
        line[circuits['switches']['tunes']] = 1.
        self.tune_optimizer = corr_tune.build_tune_corr_optimizer(
            line=line, reference=self.reference_twiss, settings=settings.tunes,
            measurement=self.tune_measurement)

        # Materialize the cached SVDs before any correction starts.
        for optimizer in [*self.orbit_cleanup.optimizers, self.coupling_optimizer,
                          self.optics_optimizer, self.tune_optimizer, self.chromaticity_optimizer]:
            _ = optimizer.response.svd

        # Restore the machine after preparing the models.
        line.set(tune_knobs, saved_tune_values)
        line.set(switches)

        # Connect coupling and optics stages to their inner orbit/tune correction.
        self.tune_correction = corr_tune.TuneCorrection(line,
            tune_optimizer=self.tune_optimizer, orbit_correction=self.orbit_cleanup)
        self.coupling_correction = corr_coupling.CouplingCorrection(line,
            coupling_optimizer=self.coupling_optimizer, orbit_correction=self.orbit_cleanup,
            tune_correction=self.tune_correction)
        self.optics_correction = corr_optics.OpticsCorrection(line,
            optics_optimizer=self.optics_optimizer, orbit_correction=self.orbit_cleanup,
            tune_correction=self.tune_correction)
        self.chromaticity_correction = corr_chromaticity.ChromaticityCorrection(line,
            chromaticity_optimizer=self.chromaticity_optimizer)
        # Chromatic coupling stays disabled; its response needs a corrected machine.
        self.chromatic_coupling = corr_chromatic_coupling.ChromaticCouplingCorrection(
            line, settings=settings.chromatic_coupling)
        self.knob_names = list(dict.fromkeys(self.coupling_correction.knob_names
            + self.optics_correction.knob_names + self.chromaticity_correction.knob_names
            + self.chromatic_coupling.knob_names))
        logger.info('Correction responses and SVDs prepared in %.1f s.', perf_counter()-started)

    def evaluate(self, measured_optics):
        """Return correction metrics and readiness for one measured machine state.

        measured_optics is a PhaseOpticsMeasurement result containing BPM phase
        advances, horizontal dispersion, tunes and their uncertainties, including
        configured measurement noise. Its shared acquisition supplies orbit and
        coupling readings from the same underlying Twiss, reusing cached readings.

        on_momentum_ready requires orbit bounds and all coupling, optics and tune
        optimizer goals to pass. When chromatic coupling is enabled, also read
        its off-momentum slopes and include its goal in all_targets_met. Those
        readings require two off-momentum Twiss calculations on first access.
        all_targets_met checks enabled stage goals plus orbit and tunes;
        on_momentum_ready always reports all ordinary goals. Disabled chromatic
        coupling is not measured. Q' is measured only when enabled and all
        on-momentum goals pass; its first read may require a chromatic Twiss.
        """
        # Read coupling and tunes from the same acquisition as the phase optics.
        acquisition = measured_optics.acquisition
        coupling, optics, tunes = self.coupling_optimizer, self.optics_optimizer, self.tune_optimizer
        orbit_settings = self.orbit_cleanup.settings
        orbit_measurement = self.orbit_cleanup.measurement
        measured_coupling = acquisition.get(coupling.measurement)
        measured_tunes = acquisition.get(tunes.measurement)

        # Collect coupling and phase-optics metrics for the report.
        coupling_metrics = coupling.compute_metrics(measured_coupling)
        coupling_metrics = dict(c_minus=coupling_metrics['c_minus'], dy_rms=coupling_metrics['dy_rms'],
                                coupling_rms=coupling_metrics['coupling_rms'].tolist())
        optics_metrics = optics.compute_metrics(measured_optics)

        # Require finite orbit readings within both RMS and peak BPM bounds.
        orbit = acquisition.get(orbit_measurement)
        readings = np.array([orbit.bx, orbit.by])
        orbit_ready = bool(np.all(np.isfinite(readings))
            and np.all(np.sqrt(np.mean(readings**2, axis=1)) <= orbit_settings.max_bpm_rms)
            and np.max(np.abs(readings)) <= orbit_settings.max_bpm_abs)

        # Check each optimizer's goals on this retained machine state.
        coupling_target_met = coupling.goal(measured_coupling)
        optics_target_met = optics.goal(measured_optics)
        tune_target_met = tunes.goal(measured_tunes)

        # Combine all readiness criteria and return the metrics together.
        on_momentum_ready = orbit_ready and coupling_target_met and optics_target_met and tune_target_met
        chromaticity_metrics = None
        chromaticity_target_met = None
        if self.enabled.chromaticity and on_momentum_ready:
            measured_chromaticity = acquisition.get(self.chromaticity_optimizer.measurement)
            chromaticity_metrics = {key: np.asarray(value).tolist() for key, value in
                self.chromaticity_optimizer.compute_metrics(measured_chromaticity).items()}
            chromaticity_target_met = self.chromaticity_optimizer.goal(measured_chromaticity)
        # Measure chromatic coupling only when the workflow has enabled it.
        chromatic_metrics = None
        chromatic_target_met = None
        if self.enabled.chromatic_coupling:
            measured_chromatic = acquisition.get(self.chromatic_coupling.measurement)
            chromatic_metrics = corr_chromatic_coupling.compute_metrics(None, measured_chromatic)
            chromatic_target_met = self.chromatic_coupling.goal(measured_chromatic)
        all_targets_met = (orbit_ready and tune_target_met
            and (not self.enabled.coupling or coupling_target_met)
            and (not self.enabled.optics or optics_target_met)
            and (not self.enabled.chromaticity or chromaticity_target_met)
            and (not self.enabled.chromatic_coupling or chromatic_target_met))
        return dict(coupling=coupling_metrics,
            phase_optics={key: np.asarray(value).tolist() for key, value in optics_metrics.items()},
            orbit_ready=orbit_ready, coupling_target_met=coupling_target_met,
            optics_target_met=optics_target_met, tune_target_met=tune_target_met,
            on_momentum_ready=on_momentum_ready, all_targets_met=bool(all_targets_met),
            chromaticity=chromaticity_metrics, chromaticity_target_met=chromaticity_target_met,
            chromatic_coupling=chromatic_metrics, chromatic_coupling_target_met=chromatic_target_met)

    def correct(self, *, twiss, settings, max_iterations, orbit_corrector_strength_weight,
                max_orbit_failures=None, max_consecutive_orbit_failures=None):
        """Alternate stages, sharing a total allowance through their reported counts.

        Orbit-failure limits default to None for initial commissioning. Squeeze
        callers supply a total per destination and a consecutive limit per direction.
        Each optimizer owns the tolerances used by its stage and the combined goal.
        """
        started = perf_counter()
        line = self.line
        coupling_correction, optics_correction = self.coupling_correction, self.optics_correction
        phase_measurement = self.optics_optimizer.measurement
        measured_optics = phase_measurement.from_twiss(twiss)
        initial_measurement = measured_optics
        orbit_options = dict(max_iterations=1, alternate_orbit=True,
            orbit_corrector_strength_weight=orbit_corrector_strength_weight,
            max_consecutive_orbit_failures=max_consecutive_orbit_failures)
        orbit_failures = 0
        all_knobs = self.knob_names
        history = []
        stages = [stage for stage in ('coupling', 'optics', 'chromaticity', 'chromatic_coupling')
                  if getattr(self.enabled, stage)]
        stage_seconds = dict.fromkeys(stages, 0.)
        status = 'iteration_limit'
        stop_reason = None
        self.coupling_result = self.optics_result = self.chromatic_coupling_result = None
        self.chromaticity_result = None
        for iteration in range(1, max_iterations + 1):
            previous_values = np.array(line.get(all_knobs))
            iteration_report = dict(iteration=iteration, stages={})
            history.append(iteration_report)
            for stage in stages:
                stage_started = perf_counter()
                orbit_options['max_orbit_failures'] = (
                    None if max_orbit_failures is None else max_orbit_failures - orbit_failures)
                if stage == 'coupling':
                    coupling_result = coupling_correction.correct(
                        measured=measured_optics.acquisition.get(self.coupling_optimizer.measurement),
                        gains=settings.coupling.gains, rescale_tunes=settings.coupling.rescale_tunes,
                        alternate_tunes=settings.alternate_tunes, tune_gains=settings.tunes.gains,
                        min_iterations=0, **orbit_options)
                    self.coupling_result = stage_result = coupling_result
                elif stage == 'optics':
                    optics_result = optics_correction.correct(
                        measured=measured_optics, gains=settings.optics.gains,
                        alternate_tunes=settings.alternate_tunes, tune_gains=settings.tunes.gains,
                        noise_margin_sigma=settings.optics.noise_margin_sigma, **orbit_options)
                    self.optics_result = stage_result = optics_result
                elif stage == 'chromaticity':
                    # Adjust Q' only after on-momentum correction; recheck all goals afterwards.
                    if not self.evaluate(measured_optics)['on_momentum_ready']:
                        continue
                    self.chromaticity_result = stage_result = self.chromaticity_correction.correct(
                        measured=measured_optics.acquisition.get(self.chromaticity_optimizer.measurement),
                        max_iterations=1, gains=settings.chromaticity.gains)
                else:
                    # Accept the direct skew-sextupole effect; do not refine inside the trial.
                    self.chromatic_coupling_result = stage_result = self.chromatic_coupling.correct(
                        measured=measured_optics.acquisition.get(self.chromatic_coupling.measurement),
                        max_iterations=1, gains=settings.chromatic_coupling.gains)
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
            if self.enabled.chromatic_coupling:
                logger.info('  Chromatic coupling |g-|=%g; all goals met: %s',
                    metrics['chromatic_coupling']['g_minus_abs'], metrics['all_targets_met'])
            if metrics['chromaticity'] is not None:
                logger.info('  Chromaticity errors=%s; all goals met: %s',
                    metrics['chromaticity']['chromaticity_error'], metrics['all_targets_met'])
            if status in ('failed', 'not_ready', 'interrupted'):
                break
            if metrics['all_targets_met']:
                status = 'converged'
                break
            if np.array_equal(line.get(all_knobs), previous_values):
                status = 'stalled'
                break
        report = dict(status=status, stop_reason=stop_reason, orbit_failures=orbit_failures,
            c_minus_tol=self.coupling_optimizer.c_minus_tol,
            history=history, iterations_attempted=len(history),
            orbit_corrector_strength_weight=orbit_corrector_strength_weight,
            correction_seconds=perf_counter()-started, stage_seconds=stage_seconds, **metrics)
        if self.enabled.chromatic_coupling and self.chromatic_coupling.optimizer is not None:
            report['chromatic_coupling_preparation'] = self.chromatic_coupling.optimizer.preparation_report
            report['chromatic_coupling_strengths'] = dict(zip(self.chromatic_coupling.knob_names,
                map(float, line.get(self.chromatic_coupling.knob_names))))
        logger.info('Combined correction %s after %d iterations in %.1f s.',
                    status, len(history), report['correction_seconds'])
        self.result = SimpleNamespace(initial_measurement=initial_measurement,
                                      measurement=measured_optics, twiss=twiss, metrics=metrics, report=report)
        return self.result
