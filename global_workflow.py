"""Global correction steps shared by the beta squeeze and the error ramp."""

from contextlib import contextmanager
import logging
from time import perf_counter

import numpy as np
import xtrack as xt


class GlobalWorkflow:
    """Keep the accepted machine while trying a new optics point or error fraction."""

    def __init__(self, line, *, measurement_rngs, settings):
        self.line = line
        self.measurement_rngs = measurement_rngs
        self.settings = settings
        self.logger = logging.getLogger(type(self).__module__)
        self.orbit_corrector_strength_weight = settings.orbit.corrector_strength_weight
        circuits = line.metadata['correction_knobs']
        self.correction_knob_names = list(dict.fromkeys(
            circuits['orbit']['x']['knobs'] + circuits['orbit']['y']['knobs']
            + [name for group in ('coupling', 'optics', 'tunes', 'chromaticity')
               for name in circuits[group]['knobs']]))

    def _retain_machine(self, twiss, metrics=None):
        """Keep the optics, metrics and rollback settings from the same machine."""
        self.accepted_knob_values = np.array(self.line.get(self.machine_knob_names))
        self.accepted_twiss = twiss
        self.accepted_metrics = metrics

    def _clean_initial_orbit(self, co_guess):
        """Select the fixed weight for subsequent corrections."""
        self.orbit_cleanup_result = self.combined_correction.orbit_cleanup.run(
            co_guess=co_guess, require_ready=True)
        weight = self.orbit_cleanup_result.corrector_strength_weight
        if weight is not None:
            self.orbit_corrector_strength_weight = weight
        return self.orbit_cleanup_result.orbit.particle_on_co

    @contextmanager
    def _destination_trial(self, step):
        """Restore the retained machine even if preparation fails or the user interrupts."""
        started = perf_counter()
        try:
            yield
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
            step['error'] = str(error)
            self.logger.info('Destination failed: %s', error)
        finally:
            self.line.set(self.machine_knob_names, self.accepted_knob_values)
            step['seconds'] = perf_counter() - started
        self.logger.info('  %s in %.1f s', 'ACCEPTED' if step['accepted'] else 'REJECTED',
                         step['seconds'], extra={'event': 'trial_finished', 'progress': step})

    def _correct_destination(self, step):
        """Clean the orbit, compute periodic optics and require every enabled goal."""
        correction = self.combined_correction
        cleanup = correction.orbit_cleanup.correct_orbit_at_fixed_weight(
            co_guess=self.accepted_twiss.particle_on_co,
            corrector_strength_weight=self.orbit_corrector_strength_weight, require_ready=True)
        twiss = self._destination_twiss(cleanup.orbit.particle_on_co)
        result = correction.correct(twiss=twiss, settings=self.settings,
            max_iterations=self.settings.max_iterations,
            orbit_corrector_strength_weight=self.orbit_corrector_strength_weight,
            max_orbit_failures=self.settings.max_orbit_failures,
            max_consecutive_orbit_failures=self.settings.max_consecutive_orbit_failures)
        step['correction'] = result.report
        status = result.report['status']
        if status == 'interrupted':
            raise KeyboardInterrupt
        if status in ('failed', 'not_ready') or not result.report['all_targets_met']:
            return False
        self._retain_machine(result.twiss, result.metrics)
        step['accepted'] = True
        return True

    def polish(self):
        """Tighten coupling and enable Q'. Keep the endpoint even if a goal is missed."""
        self.logger.info('Polishing coupling with Q-prime correction.', extra={'event': 'polishing_started'})
        correction = self.combined_correction
        correction.enabled.chromaticity = True
        correction.coupling_optimizer.c_minus_tol = self.settings.polishing.c_minus_tol
        self.polishing_result = correction.correct(
            twiss=self.accepted_twiss, settings=self.settings,
            max_iterations=self.settings.polishing.max_iterations, orbit_only_if_needed=True,
            orbit_corrector_strength_weight=self.orbit_corrector_strength_weight)
        self.report['polishing'] = self.polishing_result.report
        self._retain_machine(self.polishing_result.twiss, self.polishing_result.metrics)
        status = self.polishing_result.report['status']
        if status == 'interrupted':
            raise KeyboardInterrupt
        self.status = 'completed' if status == 'converged' else 'polishing_incomplete'
