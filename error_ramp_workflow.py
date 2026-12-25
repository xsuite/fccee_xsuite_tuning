"""Ramp errors and nonlinear strengths at fixed optics, then polish with Q'."""

import logging
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from commissioning_correction import CommissioningCorrection
from global_workflow import GlobalWorkflow
from machine_preparation import nominal_reference


logger = logging.getLogger(__name__)


class ErrorRampWorkflow(GlobalWorkflow):
    """Use the commissioning correction engine along an adaptive error ramp.

    The caller installs nominal optics on the seeded machine.
    Responses are built once at full nominal nonlinear strength. Trials ramp
    errors and nonlinear strengths together; Q' is enabled only for polishing.
    """

    def __init__(self, line, *, measurement_rngs, settings):
        super().__init__(line, measurement_rngs=measurement_rngs, settings=settings)
        circuits = line.metadata['correction_knobs']
        # Q' family trims already scale through on_nonlinear.
        self.extrapolated_knob_names = [name for name in self.correction_knob_names
                                       if name not in circuits['chromaticity']['knobs']]
        self.machine_knob_names = self.correction_knob_names + ['on_errors', 'on_nonlinear']

    def _destination_twiss(self, co_guess):
        return self.line.twiss4d(chrom=False, co_guess=co_guess)

    def run(self, *, initial_increment=.0125, min_increment=1e-5, max_increment=.10):
        """Ramp from zero to full strength, rolling back unsuccessful trials.

        Expected correction failures halve the increment. Exhausting the minimum
        raises with the last accepted machine restored. Unexpected errors and
        interrupts also restore the accepted machine before propagating.
        Final polishing retains its endpoint, as in the beta-squeeze workflow.
        """
        if not 0 < min_increment <= initial_increment <= max_increment <= 1:
            raise ValueError('Require 0 < min_increment <= initial_increment <= max_increment <= 1')
        started = perf_counter()
        line, settings = self.line, self.settings
        self.error_fraction = 0.
        self.next_increment = initial_increment
        self.status = 'running'
        self.ramp_history = []
        self.polishing_result = None
        self.report = dict(initial_error_fraction=0., initial={}, attempts=self.ramp_history)

        logger.info('Starting error ramp.', extra={'event': 'workflow_started',
                    'progress': {'value': self.error_fraction}})

        # Build clean responses at full nonlinear strength, then start at zero.
        line.set(self.correction_knob_names, np.zeros(len(self.correction_knob_names)))
        line.set({'on_errors': 0., 'on_nonlinear': 1.})
        with nominal_reference(line, delta_chrom=settings.chromaticity.delta_chrom) as reference:
            self.combined_correction = CommissioningCorrection(
                line, reference, measurement_rngs=self.measurement_rngs, settings=settings)
        line.set({'on_errors': 0., 'on_nonlinear': 0.})

        co_guess = self._clean_initial_orbit(reference.particle_on_co)
        self._retain_machine(self._destination_twiss(co_guess))
        self.report['initial']['orbit_cleanup'] = self.orbit_cleanup_result.report

        # Increase the error fraction, correcting and accepting one point at a time.
        while self.error_fraction < 1.:
            target_error_fraction = min(self.error_fraction + self.next_increment, 1.)
            increment = target_error_fraction - self.error_fraction
            step_report = dict(index=len(self.ramp_history)+1,
                from_fraction=self.error_fraction, to_fraction=target_error_fraction,
                increment=increment, accepted=False)
            self.ramp_history.append(step_report)
            logger.info('ERROR RAMP %d: %.8f -> %.8f', step_report['index'],
                        self.error_fraction, target_error_fraction,
                        extra={'event': 'trial_started', 'progress': step_report})
            with self._destination_trial(step_report):
                # Extrapolate accepted trims and set the proposed machine strengths.
                if self.error_fraction > 0.:
                    line.set(self.extrapolated_knob_names,
                        np.array(line.get(self.extrapolated_knob_names))
                        * (target_error_fraction / self.error_fraction))
                line.set({'on_errors': target_error_fraction,
                          'on_nonlinear': target_error_fraction})

                if self._correct_destination(step_report):
                    self.error_fraction = target_error_fraction

            # Keep the existing error-ramp adaptation: grow easy steps, halve failures.
            if step_report['accepted']:
                self.next_increment = increment
                if step_report['correction']['iterations_attempted'] <= 3:
                    self.next_increment = min(1.25 * increment, max_increment)
            elif increment / 2 < min_increment:
                self.status = self.report['status'] = 'failed'
                logger.error('Minimum error increment reached.', extra={'event': 'run_failed'})
                raise RuntimeError(f'Error ramp failed at fraction {self.error_fraction:g}: '
                                   'the next increment would be below the minimum allowed')
            else:
                self.next_increment = increment / 2

        self.polish()

        # Report the final retained endpoint, with the same metrics as commissioning.
        self.report.update(status=self.status, error_fraction=self.error_fraction,
            next_increment=self.next_increment, beta_factor=1., metrics=self.accepted_metrics,
            total_seconds=perf_counter()-started,
            chromaticity_checked=self.accepted_metrics['chromaticity_target_met'] is not None,
            accepted_steps=sum(step['accepted'] for step in self.ramp_history),
            orbit_corrector_strength_weight=self.orbit_corrector_strength_weight,
            settings=settings)
        logger.info('Error ramp %s: fraction %g, %.1f s.',
                    self.status, self.error_fraction, self.report['total_seconds'],
                    extra={'event': 'run_finished', 'progress': self.report})
        return SimpleNamespace(twiss=self.accepted_twiss, error_fraction=self.error_fraction,
                               beta_star_scale=1., report=self.report)
