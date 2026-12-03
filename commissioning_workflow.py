"""Combined corrections for commissioning at fixed errors and nominal optics."""

from types import SimpleNamespace

import numpy as np
import xtrack as xt


class CouplingOrbitCorrection:
    """Own combined trial acceptance while reusing prepared correction objects.

    Construction stores the line, coupling optimizer, orbit-cleanup object and
    fixed orbit weight; it does not measure or change the machine. Configuration,
    model preparation and saving belong to the calling script.

    During correction, ``twiss`` and ``accepted_knob_values`` describe the accepted
    machine, in ``knob_names`` order. ``direction``, ``last_trial`` and ``report``
    expose the latest proposed direction, trial diagnostics and stage history.
    They are reset for each call. The coupling and orbit objects retain their
    response SVDs across calls at the same nominal optics.
    """

    def __init__(self, line, *, coupling, orbit_cleanup, corrector_strength_weight,
                 log=print):
        self.line = line
        self.coupling = coupling
        self.orbit_cleanup = orbit_cleanup
        self.corrector_strength_weight = corrector_strength_weight
        self.log = log
        self.skew_knobs = [vary.name for vary in coupling.vary]
        self.knob_names = self.skew_knobs + orbit_cleanup.knob_names
        self.twiss = self.accepted_knob_values = None
        self.direction = self.last_trial = self.report = None

    def correct_coupling(self, *, twiss, max_iterations, gains, c_minus_tol,
                         rescale_tunes):
        """Correct initial coupling, accepting skew and orbit changes together.

        Supply full Twiss for the current machine. Clean the baseline and every
        trial at the stored orbit weight. Try at least one direction before
        checking C-; a usable stall retains the endpoint for optics correction.
        Trial acceptance uses the unscaled RDT/Dy objective after orbit cleanup.

        Return initial/final Twiss and a report, leaving the accepted state
        installed. On interruption restore that state and return an interrupted
        report, allowing the script to save it. Unexpected exceptions propagate
        after restoring the accepted trims.
        """
        line, coupling = self.line, self.coupling
        input_twiss = twiss
        self.twiss = twiss
        self.accepted_knob_values = np.array(line.get(self.knob_names))
        self.direction = self.last_trial = None
        self.report = report = dict(
            status='not_ready', ready_for_optics=False, iterations_attempted=0,
            corrector_strength_weight=float(self.corrector_strength_weight),
            before=self._coupling_metrics(twiss), trials=[])
        try:
            initial_twiss, orbit_report = self._clean_orbit(twiss)
            initial_metrics = self._coupling_metrics(initial_twiss)
            if not np.isfinite(initial_metrics['objective']):
                raise ValueError('Non-finite baseline coupling objective')
            self.accepted_knob_values = np.array(line.get(self.knob_names))
            self.twiss = initial_twiss
            report.update(ready_for_optics=True, baseline=initial_metrics,
                          baseline_orbit=orbit_report, status='iteration_limit')

            for iteration in range(1, max_iterations + 1):
                report['iterations_attempted'] += 1
                objective_before = coupling.objective(self.twiss)
                self.direction = coupling.correction_direction(
                    self.twiss, rescale_tunes=rescale_tunes)
                if not np.all(np.isfinite(self.direction)):
                    raise ValueError('Non-finite coupling direction')
                accepted = False
                for gain in gains:
                    self.last_trial = trial = dict(iteration=iteration, gain=float(gain),
                        objective_before=objective_before, accepted=False)
                    try:
                        line.set(self.skew_knobs,
                            self.accepted_knob_values[:len(self.skew_knobs)] + gain * self.direction)
                        trial_twiss = line.twiss4d(chrom=False, co_guess=self.twiss.particle_on_co)
                        trial_twiss, orbit_report = self._clean_orbit(trial_twiss)
                        metrics = self._coupling_metrics(trial_twiss)
                        accepted = bool(np.isfinite(metrics['objective'])
                                        and metrics['objective'] < objective_before)
                        trial.update(after=metrics, orbit=orbit_report, accepted=accepted)
                        if accepted:
                            self.accepted_knob_values = np.array(line.get(self.knob_names))
                            self.twiss = trial_twiss
                    except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
                        accepted = False
                        trial.update(accepted=False, error=str(error))
                    finally:
                        line.set(self.knob_names, self.accepted_knob_values)
                    report['trials'].append(trial)
                    self.log(f'Coupling iteration {iteration}, gain {gain:g}: '
                        f'{"accepted" if accepted else "rejected"}; '
                        f'{trial.get("after", trial.get("error"))}')
                    if accepted:
                        break

                if abs(self.twiss.c_minus) < c_minus_tol:
                    report['status'] = 'converged'
                    break
                if not accepted:
                    report['status'] = 'stalled'
                    break
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
            report.update(status='failed' if report['ready_for_optics'] else 'not_ready',
                          error=str(error))
        except KeyboardInterrupt:
            report['status'] = 'interrupted'
        finally:
            line.set(self.knob_names, self.accepted_knob_values)

        report['after'] = self._coupling_metrics(self.twiss)
        report['coupling_target_met'] = bool(abs(self.twiss.c_minus) < c_minus_tol)
        self.log('Initial coupling:', report['status'], report['after'])
        return SimpleNamespace(initial_twiss=input_twiss, twiss=self.twiss, report=report)

    def _clean_orbit(self, twiss):
        """Run fixed-weight orbit correction and validate full periodic optics."""
        cleanup = self.orbit_cleanup
        orbit = cleanup.measurement.from_twiss(twiss)
        result = cleanup.correct_orbit_at_fixed_weight(
            orbit=orbit, corrector_strength_weight=self.corrector_strength_weight)
        if not result.report['ready']:
            raise ValueError('Orbit correction endpoint is outside the BPM bounds')
        twiss = self.line.twiss4d(chrom=False, co_guess=result.orbit.particle_on_co)
        orbit = cleanup.measurement.from_twiss(twiss)
        readings = np.array([orbit.bx, orbit.by])
        if (np.any(np.sqrt(np.mean(readings**2, axis=1)) > cleanup.settings.max_bpm_rms)
                or np.max(np.abs(readings)) > cleanup.settings.max_bpm_abs):
            raise ValueError('Full-Twiss orbit is outside the BPM bounds')
        if not np.all(np.isfinite([twiss.qx, twiss.qy, twiss.c_minus])):
            raise ValueError('Non-finite tunes or coupling')
        return twiss, result.report

    def _coupling_metrics(self, twiss):
        """Coupling/dispersion diagnostics for the report, without IP targets."""
        metrics = self.coupling.compute_metrics(twiss)
        return dict(c_minus=metrics['c_minus'], dy_rms=metrics['dy_rms'],
                    coupling_rms=metrics['coupling_rms'].tolist(),
                    qx=float(twiss.qx), qy=float(twiss.qy), objective=self.coupling.objective(twiss))
