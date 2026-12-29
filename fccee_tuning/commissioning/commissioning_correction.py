"""Combined correction at one nominal optics setting, with optional Q' correction."""

import logging
from types import SimpleNamespace
from time import perf_counter

import numpy as np

from fccee_tuning.corrections import corr_coupling
from fccee_tuning.corrections import corr_chromaticity
from fccee_tuning.corrections import corr_optics
from fccee_tuning.corrections import corr_tune
from fccee_tuning.corrections import corr_orbit
from fccee_tuning.corrections.orbit_cleanup import OrbitCleanup
from fccee_tuning.corrections.orbit_tune_feedback import GlobalOrbitTuneFeedback
from fccee_tuning.corrections.measurement import DispersionMeasurement


logger = logging.getLogger(__name__)


class CommissioningCorrection:
    """Prepare and correct one nominal optics point, with optional Q' correction.

    Pass nominal optics including chromaticities. Build new responses on a
    clean line, or supply prepared responses to leave the live line untouched.
    Call correct() to alternate coupling/optics with inner orbit/tunes.
    Set enabled.chromaticity to correct Q' once on-momentum goals pass.
    """

    def __init__(self, line, reference_twiss, *, settings, measurement_rngs, responses=None):
        started = perf_counter()

        # Start with on-momentum correction. The workflow enables Q' when needed.
        self.line = line
        self.reference_twiss = reference_twiss
        self.enabled = SimpleNamespace(coupling=True, optics=True, chromaticity=False)

        # All stages share one nominal Twiss table, including the Q' targets.
        if not hasattr(reference_twiss, 'dqx') or not hasattr(reference_twiss, 'dqy'):
            raise ValueError('The nominal reference must include both chromaticities')

        # Pass each builder its saved response or None to compute it on the clean line.
        if responses is None:
            logger.info('Preparing correction responses and SVDs.')
        else:
            if reference_twiss is not responses.reference_twiss:
                responses.check_reference(reference_twiss)
            logger.info('Loading saved correction responses and SVDs from %s.', responses.directory)

        def response(name):
            return None if responses is None else responses[name]

        # Orbit cleanup and feedback share both orbit optimizers.
        self.orbit_correction = corr_orbit.build_orbit_correction(
            line=line, reference_twiss=reference_twiss, settings=settings.orbit, rng=measurement_rngs.orbit,
            responses=None if responses is None else {p: response('orbit_' + p) for p in 'xy'})
        self.orbit_cleanup = OrbitCleanup(self.orbit_correction)
        self.orbit_measurement = self.orbit_correction.measurement

        # Use one dispersion and one tune measurement per acquisition.
        self.dispersion_measurement = DispersionMeasurement(line=line, reference_twiss=reference_twiss)
        self.tune_measurement = corr_tune.TuneMeasurement(line=line, reference_twiss=reference_twiss)
        shared = dict(observation_names=self.orbit_measurement.bpm_names,
                      dispersion_measurement=self.dispersion_measurement,
                      tune_measurement=self.tune_measurement)

        # Coupling and optics use the same BPMs and readouts.
        self.coupling_correction = corr_coupling.build_coupling_correction(
            line=line, reference_twiss=reference_twiss, settings=settings.coupling, rng=measurement_rngs.coupling,
            response=response('coupling'), **shared)
        self.optics_correction = corr_optics.build_optics_correction(
            line=line, reference_twiss=reference_twiss, settings=settings.optics, rng=measurement_rngs.phase,
            response=response('optics'), **shared)

        # Prepare Q' for the final stage and tune correction for orbit/tune feedback.
        self.chromaticity_correction = corr_chromaticity.build_chromaticity_correction(
            line=line, reference_twiss=reference_twiss, settings=settings.chromaticity,
            response=response('chromaticity'))
        self.tune_correction = corr_tune.build_tune_correction(
            line=line, reference_twiss=reference_twiss, settings=settings.tunes, measurement=self.tune_measurement,
            response=response('tunes'))

        # Expose the measurements and optimizers owned by the individual corrections.
        self.coupling_measurement = self.coupling_correction.measurement
        self.phase_measurement = self.optics_correction.measurement
        self.coupling_optimizer = self.coupling_correction.optimizer
        self.optics_optimizer = self.optics_correction.optimizer
        self.tune_optimizer = self.tune_correction.optimizer
        self.chromaticity_optimizer = self.chromaticity_correction.optimizer

        # Access the SVD to ensure it is computed before the first correction iteration
        for optimizer in self.optimizers.values():
            _ = optimizer.response.svd

        logger.info('Correction responses and SVDs prepared in %.1f s.', perf_counter()-started)

    @property
    def optimizers(self):
        """Return the six optimizers keyed by their response cache names."""
        orbit_x, orbit_y = self.orbit_correction.optimizers
        return dict(
            orbit_x=orbit_x,
            orbit_y=orbit_y,
            coupling=self.coupling_optimizer,
            optics=self.optics_optimizer,
            tunes=self.tune_optimizer,
            chromaticity=self.chromaticity_optimizer,
        )

    @property
    def knob_names(self):
        """List each knob once, preserving its first occurrence across corrections."""
        corrections = (self.coupling_correction, self.orbit_correction, self.tune_correction,
                       self.optics_correction, self.chromaticity_correction)
        return list(dict.fromkeys(name for correction in corrections for name in correction.knob_names))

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

        # Coupling and optics share the correctors but use their own measurements for feedback.
        def make_feedback(measurement):
            return GlobalOrbitTuneFeedback(measurement=measurement, settings=settings.feedback,
                orbit_correction=self.orbit_correction,
                orbit_corrector_strength_weight=orbit_corrector_strength_weight,
                orbit_only_if_needed=orbit_only_if_needed,
                tune_correction=self.tune_correction if settings.alternate_tunes else None,
                tune_gains=settings.tunes.gains if settings.alternate_tunes else None)

        # Set the order for each pass through coupling, optics and optional Q'.
        stages = {}

        def add_stage(name, correction, *, requires_on_momentum=False, **options):
            stages[name] = correction, requires_on_momentum, options

        if self.enabled.coupling:
            coupling = self.coupling_correction
            add_stage('coupling', coupling, gains=settings.coupling.gains, min_iterations=0,
                      orbit_tune_feedback=make_feedback(coupling.measurement))
        if self.enabled.optics:
            optics = self.optics_correction
            add_stage('optics', optics, gains=settings.optics.gains,
                      noise_margin_sigma=settings.optics.noise_margin_sigma,
                      orbit_tune_feedback=make_feedback(optics.measurement))
        if self.enabled.chromaticity:
            add_stage('chromaticity', self.chromaticity_correction, gains=settings.chromaticity.gains,
                      requires_on_momentum=True)

        # Start from a single acquisition shared by all stages.
        phase_measurement = self.optics_correction.measurement
        initial_reading = optics_reading = phase_measurement.from_twiss(twiss=twiss)

        # Reset the failure count, timing and results for this call.
        orbit_failures = 0
        history = []
        stage_seconds = dict.fromkeys(stages, 0.)
        status = 'iteration_limit'
        stop_reason = None
        self.coupling_result = self.optics_result = self.chromaticity_result = None

        # Use the same knob order for every comparison in this correction run.
        knob_names = self.knob_names
        for iteration in range(1, max_iterations + 1):
            previous_values = np.array(line.get(knob_names))
            iteration_report = dict(iteration=iteration, stages={})
            history.append(iteration_report)
            checked_optics = None

            # Run at most one correction step per stage in this pass.
            for stage, (correction, requires_on_momentum, options) in stages.items():
                if requires_on_momentum:
                    checked_optics = optics_reading
                    metrics = self.check_goals(checked_optics)
                    if not metrics['on_momentum_ready']:
                        continue

                # Only stages with orbit feedback share the limit on failed corrections.
                feedback = options.get('orbit_tune_feedback')
                uses_orbit_feedback = feedback is not None and feedback.orbit_correction is not None
                limits = {}
                if uses_orbit_feedback:
                    remaining = None if max_orbit_failures is None else max_orbit_failures - orbit_failures
                    limits = dict(max_orbit_failures=remaining,
                                  max_consecutive_orbit_failures=max_consecutive_orbit_failures)

                # Read the stage observables from the latest acquisition and apply the step.
                logger.info('Correction stage: %s (iteration %d).', stage, iteration,
                            extra={'event': 'stage_started', 'progress': {'stage': stage, 'iteration': iteration}})
                stage_started = perf_counter()
                uses_phase_reading = correction.measurement is phase_measurement

                # Measure the required quantities for this correction stage.
                reading = (optics_reading if uses_phase_reading else
                            correction.measurement.read(acquisition=optics_reading.acquisition))

                # Apply correction based on the measured quantities.
                stage_result = correction.correct(reading=reading, max_iterations=1, **options, **limits)

                # Keep the latest result on the correction and every report in the history.
                setattr(self, f'{stage}_result', stage_result)
                stage_seconds[stage] += perf_counter() - stage_started
                stage_report = iteration_report['stages'][stage] = stage_result.report
                logger.info('%s correction: %s.', stage, stage_report['status'],
                            extra={'event': 'stage_finished', 'stage_name': stage, 'progress': stage_report})

                # Stop at the orbit failure limit before taking another reading.
                if uses_orbit_feedback:
                    orbit_failures += stage_report['orbit_failures']
                    if max_orbit_failures is not None and orbit_failures >= max_orbit_failures:
                        status, stop_reason = 'failed', 'orbit_failure_limit'
                        break

                # Reuse the phase reading until a stage changes the machine state.
                twiss = stage_result.twiss
                if uses_phase_reading:
                    optics_reading = stage_result.retained_reading
                elif optics_reading.twiss is not twiss:
                    optics_reading = phase_measurement.read(acquisition=stage_result.retained_reading.acquisition)
                if stage_report['status'] in ('failed', 'not_ready', 'interrupted'):
                    status = stage_report['status']
                    break

            # Reuse the pre-Q' goal checks if the reading is unchanged.
            if optics_reading is not checked_optics:
                metrics = self.check_goals(optics_reading)
            iteration_report.update(metrics)
            self._log_iteration(iteration, metrics)

            # End the loop on stage failure, convergence or unchanged knob settings.
            if status in ('failed', 'not_ready', 'interrupted'):
                break
            if metrics['all_targets_met']:
                status = 'converged'
                break
            if np.array_equal(line.get(knob_names), previous_values):
                status = 'stalled'
                break

        # Report the final machine state and the history of all iterations.
        report = dict(status=status, stop_reason=stop_reason, orbit_failures=orbit_failures,
            orbit_only_if_needed=orbit_only_if_needed,
            c_minus_tol=self.coupling_optimizer.c_minus_tol,
            history=history, iterations_attempted=len(history),
            orbit_corrector_strength_weight=orbit_corrector_strength_weight,
            correction_seconds=perf_counter()-started, stage_seconds=stage_seconds, **metrics)
        logger.info('Combined correction %s after %d iterations in %.1f s.',
                    status, len(history), report['correction_seconds'],
                    extra={'event': 'correction_finished', 'progress': report})
        self.result = SimpleNamespace(initial_reading=initial_reading,
                                      retained_reading=optics_reading, twiss=twiss, metrics=metrics, report=report)
        return self.result

    def check_goals(self, optics_reading):
        """Return correction metrics and readiness for one measured machine state.

        optics_reading is a PhaseOpticsMeasurement result containing BPM phase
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
        acquisition = optics_reading.acquisition
        coupling, optics, tunes = self.coupling_optimizer, self.optics_optimizer, self.tune_optimizer
        coupling_reading = self.coupling_correction.measurement.read(acquisition=acquisition)
        tune_reading = self.tune_correction.measurement.read(acquisition=acquisition)

        # Collect coupling and phase-optics metrics for the report.
        coupling_metrics = coupling.compute_metrics(coupling_reading)
        coupling_metrics = dict(c_minus=coupling_metrics['c_minus'], dy_rms=coupling_metrics['dy_rms'],
                                coupling_rms=coupling_metrics['coupling_rms'].tolist())
        optics_metrics = optics.compute_metrics(optics_reading)

        # Check the full orbit, then report the monitors selected for each plane.
        orbit_reading = self.orbit_correction.measurement.read(acquisition=acquisition)
        orbit_ready = corr_orbit.full_orbit_ready(orbit_reading, self.orbit_correction.settings)
        orbit_metrics = {}
        for opt in self.orbit_correction.optimizers:
            readings, kicks = corr_orbit.plane_values(opt, orbit_reading)
            orbit_metrics[opt.plane] = corr_orbit.plane_metrics(readings, kicks)

        # Readiness for Q' requires every on-momentum goal, even for disabled stages.
        coupling_target_met = coupling.goal(coupling_reading, metrics=coupling_metrics)
        optics_target_met = optics.goal(optics_reading, metrics=optics_metrics)
        tune_target_met = tunes.goal(tune_reading)
        on_momentum_ready = orbit_ready and coupling_target_met and optics_target_met and tune_target_met

        # Defer the chromatic Twiss until Q' is enabled and the machine is ready.
        chromaticity_metrics = None
        chromaticity_target_met = None
        if self.enabled.chromaticity and on_momentum_ready:
            chromaticity_reading = self.chromaticity_correction.measurement.read(acquisition=acquisition)
            chromaticity_metrics = {key: np.asarray(value).tolist() for key, value in
                self.chromaticity_optimizer.compute_metrics(chromaticity_reading).items()}
            chromaticity_target_met = self.chromaticity_optimizer.goal(
                chromaticity_reading, metrics=chromaticity_metrics)

        # Convergence requires orbit and tunes plus the goals of the enabled stages.
        all_targets_met = (orbit_ready and tune_target_met
            and (not self.enabled.coupling or coupling_target_met)
            and (not self.enabled.optics or optics_target_met)
            and (not self.enabled.chromaticity or chromaticity_target_met))

        # Return the measured metrics alongside the individual and combined decisions.
        return dict(orbit=orbit_metrics, coupling=coupling_metrics,
            phase_optics={key: np.asarray(value).tolist() for key, value in optics_metrics.items()},
            orbit_ready=orbit_ready, coupling_target_met=coupling_target_met,
            optics_target_met=optics_target_met, tune_target_met=tune_target_met,
            on_momentum_ready=on_momentum_ready, all_targets_met=bool(all_targets_met),
            chromaticity=chromaticity_metrics, chromaticity_target_met=chromaticity_target_met)

    def _log_iteration(self, iteration, metrics):
        # Publish the iteration metrics to the progress viewer with the active C- tolerance.
        logger.info(f'Outer iteration {iteration}: C-={metrics["coupling"]["c_minus"]:.3g}, '
                    f'Dy RMS={metrics["coupling"]["dy_rms"]:.3g} m, '
                    f'phase RMS={metrics["phase_optics"]["phase_rms"]}, '
                    f'Dx RMS={metrics["phase_optics"]["dx_rms"]:.3g} m, '
                    f'tune errors={metrics["phase_optics"]["tune_error"]}',
                    extra={'event': 'iteration', 'progress': dict(iteration=iteration,
                           c_minus_tol=self.coupling_optimizer.c_minus_tol, **metrics)})

        # Include the Q' errors only for iterations with a chromaticity reading.
        if metrics['chromaticity'] is not None:
            logger.info('  Chromaticity errors=%s; all goals met: %s',
                metrics['chromaticity']['chromaticity_error'], metrics['all_targets_met'])
