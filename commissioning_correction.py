"""Combined correction at one nominal optics setting, with optional Q' correction."""

import logging
from types import SimpleNamespace
from time import perf_counter

import numpy as np

import corr_coupling
import corr_chromaticity
import corr_optics
import corr_tune
import corr_orbit
from orbit_cleanup import OrbitCleanup
from orbit_tune_feedback import GlobalOrbitTuneFeedback
from measurement import DispersionMeasurement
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
            self._build_corrections(settings, measurement_rngs, responses, reference)
        else:
            # Standalone use and adaptive destinations outside the response grid.
            switches = {name: float(line[name]) for key, name in circuits['switches'].items()
                        if key != 'nonlinear'}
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
                self._build_corrections(settings, measurement_rngs, responses, chromaticity_reference)
            finally:
                line.set(switches)

        self.knob_names = list(dict.fromkeys(self.coupling_correction.knob_names
            + self.orbit_correction.knob_names + self.tune_correction.knob_names
            + self.optics_correction.knob_names + self.chromaticity_correction.knob_names))
        logger.info('Correction responses and SVDs prepared in %.1f s.', perf_counter()-started)

    def _build_corrections(self, settings, measurement_rngs, responses, chromaticity_reference):
        line, reference = self.line, self.reference_twiss

        def response(name):
            return None if responses is None else responses[name]

        self.orbit_correction = corr_orbit.build_orbit_correction(
            line, reference, settings=settings.orbit, rng=measurement_rngs.orbit,
            responses=None if responses is None else {p: response('orbit_' + p) for p in 'xy'})
        self.orbit_cleanup = OrbitCleanup(self.orbit_correction)
        self.orbit_measurement = self.orbit_correction.measurement

        # An acquisition must give the same tune and dispersion readings to every stage.
        self.dispersion_measurement = DispersionMeasurement(line, reference=reference)
        self.tune_measurement = corr_tune.TuneMeasurement(line, reference=reference)
        shared = dict(observation_names=self.orbit_measurement.bpm_names,
                      dispersion_measurement=self.dispersion_measurement,
                      tune_measurement=self.tune_measurement)
        self.coupling_correction = corr_coupling.build_coupling_correction(
            line, reference, settings=settings.coupling, rng=measurement_rngs.coupling,
            response=response('coupling'), **shared)
        self.optics_correction = corr_optics.build_optics_correction(
            line, reference, settings=settings.optics, rng=measurement_rngs.phase,
            response=response('optics'), **shared)
        self.chromaticity_correction = corr_chromaticity.build_chromaticity_correction(
            line, chromaticity_reference, settings=settings.chromaticity, response=response('chromaticity'))
        self.tune_correction = corr_tune.build_tune_correction(
            line, reference, settings=settings.tunes, measurement=self.tune_measurement,
            response=response('tunes'))

        self.coupling_measurement = self.coupling_correction.measurement
        self.phase_measurement = self.optics_correction.measurement
        self.coupling_optimizer = self.coupling_correction.optimizer
        self.optics_optimizer = self.optics_correction.optimizer
        self.tune_optimizer = self.tune_correction.optimizer
        self.chromaticity_optimizer = self.chromaticity_correction.optimizer

        # Materialize new SVDs; imported responses already carry their factors.
        self.optimizers = dict(orbit_x=self.orbit_correction.optimizers[0],
            orbit_y=self.orbit_correction.optimizers[1], coupling=self.coupling_optimizer,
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
        measured_coupling = self.coupling_correction.measurement.read(acquisition)
        measured_tunes = self.tune_correction.measurement.read(acquisition)

        # Collect coupling and phase-optics metrics for the report.
        coupling_metrics = coupling.compute_metrics(measured_coupling)
        coupling_metrics = dict(c_minus=coupling_metrics['c_minus'], dy_rms=coupling_metrics['dy_rms'],
                                coupling_rms=coupling_metrics['coupling_rms'].tolist())
        optics_metrics = optics.compute_metrics(measured_optics)

        # Check the full orbit, then report the monitors selected for each plane.
        orbit = self.orbit_correction.measurement.read(acquisition)
        orbit_ready = corr_orbit.full_orbit_ready(orbit, self.orbit_correction.settings)
        orbit_metrics = {}
        for opt in self.orbit_correction.optimizers:
            readings, kicks = corr_orbit.plane_values(opt, orbit)
            orbit_metrics[opt.plane] = corr_orbit.plane_metrics(readings, kicks)

        # Check each optimizer's goals on this retained machine state.
        coupling_target_met = coupling.goal(measured_coupling, metrics=coupling_metrics)
        optics_target_met = optics.goal(measured_optics, metrics=optics_metrics)
        tune_target_met = tunes.goal(measured_tunes)

        # Combine all readiness criteria and return the metrics together.
        on_momentum_ready = orbit_ready and coupling_target_met and optics_target_met and tune_target_met
        chromaticity_metrics = None
        chromaticity_target_met = None
        if self.enabled.chromaticity and on_momentum_ready:
            measured_chromaticity = self.chromaticity_correction.measurement.read(acquisition)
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
        phase_measurement = self.optics_correction.measurement
        initial_measurement = measured_optics = phase_measurement.from_twiss(twiss)
        stages = self._stages(settings, orbit_corrector_strength_weight, orbit_only_if_needed)
        orbit_failures = 0
        history = []
        stage_seconds = dict.fromkeys(stages, 0.)
        status = 'iteration_limit'
        stop_reason = None
        self.coupling_result = self.optics_result = self.chromaticity_result = None
        for iteration in range(1, max_iterations + 1):
            previous_values = np.array(line.get(self.knob_names))
            iteration_report = dict(iteration=iteration, stages={})
            history.append(iteration_report)
            checked_optics = None
            for stage, (correction, options) in stages.items():
                if stage == 'chromaticity':
                    # Apply Q' only to a machine that meets all on-momentum goals.
                    checked_optics = measured_optics
                    metrics = self.evaluate(checked_optics)
                    if not metrics['on_momentum_ready']:
                        continue
                    limits = {}
                else:
                    remaining = None if max_orbit_failures is None else max_orbit_failures - orbit_failures
                    limits = dict(max_orbit_failures=remaining,
                                  max_consecutive_orbit_failures=max_consecutive_orbit_failures)

                logger.info('Correction stage: %s (iteration %d).', stage, iteration,
                            extra={'event': 'stage_started', 'progress': {'stage': stage, 'iteration': iteration}})
                stage_started = perf_counter()
                measured = (measured_optics if stage == 'optics' else
                            correction.measurement.read(measured_optics.acquisition))
                stage_result = correction.correct(measured=measured, max_iterations=1, **options, **limits)
                setattr(self, f'{stage}_result', stage_result)
                stage_seconds[stage] += perf_counter() - stage_started
                stage_report = iteration_report['stages'][stage] = stage_result.report
                logger.info('%s correction: %s.', stage, stage_report['status'],
                            extra={'event': 'stage_finished', 'stage_name': stage, 'progress': stage_report})

                orbit_failures += stage_report['orbit_failures']
                if max_orbit_failures is not None and orbit_failures >= max_orbit_failures:
                    # Reject before acquiring more observables or starting another stage.
                    status, stop_reason = 'failed', 'orbit_failure_limit'
                    break
                twiss = stage_result.twiss
                if stage == 'optics':
                    measured_optics = stage_result.measurement
                elif measured_optics.twiss is not twiss:
                    measured_optics = phase_measurement.read(stage_result.measurement.acquisition)
                if stage_report['status'] in ('failed', 'not_ready', 'interrupted'):
                    status = stage_report['status']
                    break

            # A skipped or unchanged chromaticity step leaves the same reading.
            if measured_optics is not checked_optics:
                metrics = self.evaluate(measured_optics)
            iteration_report.update(metrics)
            self._log_iteration(iteration, metrics)
            if status in ('failed', 'not_ready', 'interrupted'):
                break
            if metrics['all_targets_met']:
                status = 'converged'
                break
            if np.array_equal(line.get(self.knob_names), previous_values):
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

    def _stages(self, settings, orbit_corrector_strength_weight, orbit_only_if_needed):
        """Select corrections in execution order and bind the settings shared by all iterations."""
        def make_feedback(measurement):
            return GlobalOrbitTuneFeedback(measurement, settings=settings.feedback,
                orbit_correction=self.orbit_correction,
                orbit_corrector_strength_weight=orbit_corrector_strength_weight,
                orbit_only_if_needed=orbit_only_if_needed,
                tune_correction=self.tune_correction if settings.alternate_tunes else None,
                tune_gains=settings.tunes.gains if settings.alternate_tunes else None)

        stages = {}
        if self.enabled.coupling:
            coupling = self.coupling_correction
            stages['coupling'] = coupling, dict(
                gains=settings.coupling.gains, rescale_tunes=settings.coupling.rescale_tunes,
                min_iterations=0, orbit_tune_feedback=make_feedback(coupling.measurement))
        if self.enabled.optics:
            optics = self.optics_correction
            stages['optics'] = optics, dict(
                gains=settings.optics.gains, noise_margin_sigma=settings.optics.noise_margin_sigma,
                orbit_tune_feedback=make_feedback(optics.measurement))
        if self.enabled.chromaticity:
            stages['chromaticity'] = self.chromaticity_correction, dict(gains=settings.chromaticity.gains)
        return stages

    def _log_iteration(self, iteration, metrics):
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
