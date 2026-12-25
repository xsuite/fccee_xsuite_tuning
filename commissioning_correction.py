"""Combined correction at one nominal optics setting, with optional Q' correction."""

import logging
from types import SimpleNamespace
from time import perf_counter

import numpy as np

import corr_coupling
import corr_chromaticity
import corr_optics
import corr_tune
import orbit_cleanup as orbit_module
from corr_orbit import OrbitMeasurement
from orbit_tune_feedback import GlobalOrbitTuneFeedback
from beam_measurements import CouplingMeasurement, DispersionMeasurement, TuneMeasurement
from commissioning_radiation import reference_twiss


logger = logging.getLogger(__name__)


class CommissioningCorrection:
    """Prepare and correct one nominal optics point, with optional Q' correction.

    Construction builds or loads clean responses/SVDs and restores the machine.
    Call correct() to alternate coupling/optics with inner orbit/tunes.
    Set enabled.chromaticity to correct Q' once on-momentum goals pass.
    """

    def __init__(self, line, *, settings, measurement_rngs, responses=None):
        self.line = line
        self.enabled = SimpleNamespace(coupling=True, optics=True,
                                       chromaticity=False)
        self.build_optimizers(settings=settings, measurement_rngs=measurement_rngs, responses=responses)

    def build_optimizers(self, *, settings, measurement_rngs, responses=None):
        """Build measurements, optimizers, SVDs and their correction stages.

        Uses the currently installed nominal optics and restores machine settings.
        Calling again replaces the previous models without acquiring the machine orbit.
        responses optionally supplies a CachedResponses point from 100b; its raw
        matrices bypass response builders and its factors bypass decomposition.
        """
        started = perf_counter()
        if responses is None:
            logger.info('Preparing correction responses and SVDs.')
        else:
            logger.info('Loading saved correction responses and SVDs from %s.', responses.directory)
        line = self.line
        circuits = line.metadata['correction_knobs']

        reference = getattr(responses, 'reference', None)
        if reference is not None:
            # No probes or changes to the seeded machine for a prepared point.
            self.reference_twiss = reference
            self._make_optimizers(settings, measurement_rngs, responses, reference)
        else:
            # Standalone use and adaptive destinations outside the response grid.
            switches = {name: float(line[name]) for key, name in circuits['switches'].items()
                        if key != 'nonlinear'}
            trims = circuits['tunes']['knobs'] + circuits['chromaticity']['knobs']
            saved = line.get(trims)
            try:
                line.set(dict.fromkeys(switches, 0.))
                if getattr(line, '_radiation_model', None) == 'mean':
                    self.reference_twiss = reference_twiss(
                        line, chrom=True, delta_chrom=settings.chromaticity.delta_chrom)
                    chromaticity_reference = self.reference_twiss
                else:
                    self.reference_twiss = line.twiss4d(chrom=False)
                    chromaticity_reference = line.twiss4d(
                        chrom=True, delta_chrom=settings.chromaticity.delta_chrom)
                if responses is not None:
                    responses.check_reference(self.reference_twiss)
                self._make_optimizers(settings, measurement_rngs, responses, chromaticity_reference)
            finally:
                line.set(trims, saved)
                line.set(switches)

        self.tune_correction = corr_tune.TuneCorrection(line, tune_optimizer=self.tune_optimizer)
        self.coupling_correction = corr_coupling.CouplingCorrection(line, coupling_optimizer=self.coupling_optimizer)
        self.optics_correction = corr_optics.OpticsCorrection(line, optics_optimizer=self.optics_optimizer)
        self.chromaticity_correction = corr_chromaticity.ChromaticityCorrection(line,
            chromaticity_optimizer=self.chromaticity_optimizer)
        self.knob_names = list(dict.fromkeys(self.coupling_correction.knob_names
            + self.orbit_cleanup.knob_names + self.tune_correction.knob_names
            + self.optics_correction.knob_names + self.chromaticity_correction.knob_names))
        logger.info('Correction responses and SVDs prepared in %.1f s.', perf_counter()-started)

    def _make_optimizers(self, settings, measurement_rngs, responses, chromaticity_reference):
        line = self.line
        circuits = line.metadata['correction_knobs']
        bpm_names = list(dict.fromkeys(circuits['orbit']['x']['monitors']
                                      + circuits['orbit']['y']['monitors']))

        # Build the orbit measurement and both orbit optimizers.
        self.orbit_measurement = OrbitMeasurement(line, noise_std=settings.orbit.noise_std,
            rng=measurement_rngs.orbit)
        self.orbit_cleanup = orbit_module.OrbitCleanup(line=line, reference=self.reference_twiss,
            measurement=self.orbit_measurement, settings=settings.orbit,
            responses=None if responses is None else
                {plane: responses[f'orbit_{plane}'] for plane in 'xy'})

        # Share dispersion and tune measurements across correction stages.
        self.dispersion_measurement = DispersionMeasurement(line, reference=self.reference_twiss)
        self.tune_measurement = TuneMeasurement(line, reference=self.reference_twiss)

        # Build coupling correction with C-minus and vertical-dispersion goals.
        self.coupling_measurement = CouplingMeasurement(line,
            rdt_noise_std=settings.coupling.rdt_noise_std, rng=measurement_rngs.coupling,
            dispersion_measurement=self.dispersion_measurement, tune_measurement=self.tune_measurement)
        self.coupling_optimizer = corr_coupling.build_coupling_corr_optimizer(
            line=line, reference=self.reference_twiss, observation_names=bpm_names,
            settings=settings.coupling, measurement=self.coupling_measurement,
            response=None if responses is None else responses['coupling'])

        # Build phase-optics correction with the supplied phase-noise stream.
        self.phase_measurement = corr_optics.PhaseOpticsMeasurement(line=line, reference=self.reference_twiss,
            observation_names=bpm_names, noise_std=settings.optics.phase_noise_std, rng=measurement_rngs.phase,
            dispersion_measurement=self.dispersion_measurement, tune_measurement=self.tune_measurement)
        self.optics_optimizer = corr_optics.build_phase_optics_corr_optimizer(
            line=line, reference=self.reference_twiss, measurement=self.phase_measurement,
            interaction_points=settings.optics.interaction_points, settings=settings.optics,
            response=None if responses is None else responses['optics'])

        # Only a new numerical response needs to probe the trim families.
        if responses is None:
            chromaticity_knobs = circuits['chromaticity']['knobs']
            line.set(chromaticity_knobs, np.zeros(len(chromaticity_knobs)))
            line[circuits['switches']['chromaticity']] = 1.
        self.chromaticity_optimizer = corr_chromaticity.build_chromaticity_corr_optimizer(
            line=line, reference=chromaticity_reference, settings=settings.chromaticity,
            delta_chrom=settings.chromaticity.delta_chrom,
            response=None if responses is None else responses['chromaticity'])
        if responses is None:
            line[circuits['switches']['chromaticity']] = 0.
            tune_knobs = circuits['tunes']['knobs']
            line.set(tune_knobs, np.zeros(len(tune_knobs)))
            line[circuits['switches']['tunes']] = 1.
        self.tune_optimizer = corr_tune.build_tune_corr_optimizer(
            line=line, reference=self.reference_twiss, settings=settings.tunes,
            measurement=self.tune_measurement,
            response=None if responses is None else responses['tunes'])

        # Materialize new SVDs; imported responses already carry their factors.
        self.optimizers = dict(orbit_x=self.orbit_cleanup.optimizers[0],
            orbit_y=self.orbit_cleanup.optimizers[1], coupling=self.coupling_optimizer,
            optics=self.optics_optimizer, tunes=self.tune_optimizer,
            chromaticity=self.chromaticity_optimizer)
        for optimizer in self.optimizers.values():
            _ = optimizer.response.svd

    def evaluate(self, measured_optics):
        """Return correction metrics and readiness for one measured machine state.

        measured_optics is a PhaseOpticsMeasurement result containing BPM phase
        advances, horizontal dispersion, tunes and their uncertainties, including
        configured measurement noise. Its shared acquisition supplies orbit and
        coupling readings from the same underlying Twiss, reusing cached readings.

        on_momentum_ready requires orbit bounds and all coupling, optics and tune
        optimizer goals to pass.
        all_targets_met checks enabled stage goals plus orbit and tunes;
        on_momentum_ready always reports all ordinary goals. Q' is measured only
        when enabled and all on-momentum goals pass; its first read may require
        a chromatic Twiss.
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
        orbit_metrics = {}
        for optimizer in self.orbit_cleanup.optimizers:
            bpm = orbit['b' + optimizer.plane][optimizer.monitor_indices]
            kicks = np.array([orbit[name] for name in optimizer.knob_names])
            orbit_metrics[optimizer.plane] = dict(
                bpm_rms=float(np.sqrt(np.mean(bpm**2))), bpm_max=float(np.max(np.abs(bpm))),
                kick_rms=float(np.sqrt(np.mean(kicks**2))), kick_max=float(np.max(np.abs(kicks))))

        # Check each optimizer's goals on this retained machine state.
        coupling_target_met = coupling.goal(measured_coupling, metrics=coupling_metrics)
        optics_target_met = optics.goal(measured_optics, metrics=optics_metrics)
        tune_target_met = tunes.goal(measured_tunes)

        # Combine all readiness criteria and return the metrics together.
        on_momentum_ready = orbit_ready and coupling_target_met and optics_target_met and tune_target_met
        chromaticity_metrics = None
        chromaticity_target_met = None
        if self.enabled.chromaticity and on_momentum_ready:
            measured_chromaticity = acquisition.get(self.chromaticity_optimizer.measurement)
            chromaticity_metrics = {key: np.asarray(value).tolist() for key, value in
                self.chromaticity_optimizer.compute_metrics(measured_chromaticity).items()}
            chromaticity_target_met = self.chromaticity_optimizer.goal(
                measured_chromaticity, metrics=chromaticity_metrics)
        all_targets_met = (orbit_ready and tune_target_met
            and (not self.enabled.coupling or coupling_target_met)
            and (not self.enabled.optics or optics_target_met)
            and (not self.enabled.chromaticity or chromaticity_target_met))
        return dict(orbit=orbit_metrics, coupling=coupling_metrics,
            phase_optics={key: np.asarray(value).tolist() for key, value in optics_metrics.items()},
            orbit_ready=orbit_ready, coupling_target_met=coupling_target_met,
            optics_target_met=optics_target_met, tune_target_met=tune_target_met,
            on_momentum_ready=on_momentum_ready, all_targets_met=bool(all_targets_met),
            chromaticity=chromaticity_metrics, chromaticity_target_met=chromaticity_target_met)

    def correct(self, *, twiss, settings, max_iterations, orbit_corrector_strength_weight,
                orbit_only_if_needed=False, max_orbit_failures=None, max_consecutive_orbit_failures=None):
        """Alternate stages, sharing a total allowance through their reported counts.

        Orbit-failure limits default to None for initial commissioning. Squeeze
        callers supply a total per destination and a consecutive limit per direction.
        Each optimizer owns the tolerances used by its stage and the combined goal.
        orbit_only_if_needed avoids moving an orbit already at its preferred
        RMS target and within its peak bound during coupling/optics trials.
        """
        started = perf_counter()
        line = self.line
        coupling_correction, optics_correction = self.coupling_correction, self.optics_correction
        phase_measurement = self.optics_optimizer.measurement
        measured_optics = phase_measurement.from_twiss(twiss)
        initial_measurement = measured_optics
        # Share the correctors, but read each stage's own observables after a change.
        def make_feedback(measurement):
            return GlobalOrbitTuneFeedback(measurement, settings=settings.feedback,
                orbit_correction=self.orbit_cleanup.correction,
                orbit_corrector_strength_weight=orbit_corrector_strength_weight,
                orbit_only_if_needed=orbit_only_if_needed,
                tune_correction=self.tune_correction if settings.alternate_tunes else None,
                tune_gains=settings.tunes.gains if settings.alternate_tunes else None)

        coupling_feedback = make_feedback(self.coupling_optimizer.measurement)
        optics_feedback = make_feedback(phase_measurement)
        limits = dict(max_consecutive_orbit_failures=max_consecutive_orbit_failures)
        orbit_failures = 0
        all_knobs = self.knob_names
        history = []
        stages = [stage for stage in ('coupling', 'optics', 'chromaticity')
                  if getattr(self.enabled, stage)]
        stage_seconds = dict.fromkeys(stages, 0.)
        status = 'iteration_limit'
        stop_reason = None
        self.coupling_result = self.optics_result = None
        self.chromaticity_result = None
        for iteration in range(1, max_iterations + 1):
            previous_values = np.array(line.get(all_knobs))
            iteration_report = dict(iteration=iteration, stages={})
            history.append(iteration_report)
            checked_optics = None
            for stage in stages:
                if stage == 'chromaticity':
                    checked_optics = measured_optics
                    metrics = self.evaluate(checked_optics)
                    if not metrics['on_momentum_ready']:
                        continue
                logger.info('Correction stage: %s (iteration %d).', stage, iteration,
                            extra={'event': 'stage_started', 'progress': {'stage': stage, 'iteration': iteration}})
                stage_started = perf_counter()
                limits['max_orbit_failures'] = (
                    None if max_orbit_failures is None else max_orbit_failures - orbit_failures)
                if stage == 'coupling':
                    coupling_result = coupling_correction.correct(
                        measured=measured_optics.acquisition.get(self.coupling_optimizer.measurement),
                        gains=settings.coupling.gains, rescale_tunes=settings.coupling.rescale_tunes,
                        orbit_tune_feedback=coupling_feedback, max_iterations=1, min_iterations=0, **limits)
                    self.coupling_result = stage_result = coupling_result
                elif stage == 'optics':
                    optics_result = optics_correction.correct(
                        measured=measured_optics, gains=settings.optics.gains,
                        orbit_tune_feedback=optics_feedback, max_iterations=1,
                        noise_margin_sigma=settings.optics.noise_margin_sigma, **limits)
                    self.optics_result = stage_result = optics_result
                elif stage == 'chromaticity':
                    # Adjust Q' only after on-momentum correction; recheck all goals afterwards.
                    self.chromaticity_result = stage_result = self.chromaticity_correction.correct(
                        measured=measured_optics.acquisition.get(self.chromaticity_optimizer.measurement),
                        max_iterations=1, gains=settings.chromaticity.gains)
                stage_seconds[stage] += perf_counter() - stage_started
                iteration_report['stages'][stage] = stage_result.report
                logger.info('%s correction: %s.', stage, stage_result.report['status'],
                            extra={'event': 'stage_finished', 'stage_name': stage, 'progress': stage_result.report})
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

            # A skipped or unchanged chromaticity step leaves the same reading.
            if measured_optics is not checked_optics:
                metrics = self.evaluate(measured_optics)
            iteration_report.update(metrics)
            logger.info(f'Outer iteration {iteration}: C-={metrics["coupling"]["c_minus"]:.3g}, '
                     f'Dy RMS={metrics["coupling"]["dy_rms"]:.3g} m, '
                     f'phase RMS={metrics["phase_optics"]["phase_rms"]}, '
                     f'Dx RMS={metrics["phase_optics"]["dx_rms"]:.3g} m, '
                     f'tune errors={metrics["phase_optics"]["tune_error"]}',
                     extra={'event': 'iteration', 'progress': dict(iteration=iteration,
                            c_minus_tol=self.coupling_optimizer.c_minus_tol, **metrics)})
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
            orbit_only_if_needed=orbit_only_if_needed,
            c_minus_tol=self.coupling_optimizer.c_minus_tol,
            history=history, iterations_attempted=len(history),
            orbit_corrector_strength_weight=orbit_corrector_strength_weight,
            correction_seconds=perf_counter()-started, stage_seconds=stage_seconds, **metrics)
        logger.info('Combined correction %s after %d iterations in %.1f s.',
                    status, len(history), report['correction_seconds'],
                    extra={'event': 'correction_finished', 'progress': report})
        self.result = SimpleNamespace(initial_measurement=initial_measurement,
                                      measurement=measured_optics, twiss=twiss, metrics=metrics, report=report)
        return self.result
