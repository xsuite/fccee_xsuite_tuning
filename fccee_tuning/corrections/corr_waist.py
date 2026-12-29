"""IP waist correction and the nominal response for the same Target and Vary lists."""
import re

import numpy as np
import xtrack as xt

from fccee_tuning.corrections.correction import Correction, IP_GAINS, IP_KNOB_REGULARIZATION_WEIGHT
from fccee_tuning.corrections.correction_optimizer import CorrectionOptimizer
from fccee_tuning.commissioning.correction_quality import ip_metrics
from fccee_tuning.corrections.measurement import Acquisition, IPOpticsMeasurement
from fccee_tuning.corrections.orbit_tune_feedback import check_inner_feedback


__all__ = ['build_waist_correction', 'WaistCorrection']


def build_waist_correction(line, reference, feedback, incoming_twiss, *, settings,
                           response=None, response_spec=None, nominal=False, columns=slice(None)):
    """Declare the same waist fit for nominal probes and live correction."""
    if nominal and (response is not None or response_spec is not None):
        raise ValueError('Nominal waist probes cannot use a prepared response')
    if not nominal and (response is None or response_spec is None):
        raise ValueError('Live waist correction requires a prepared response and specification')

    # Vary final-focus quadrupoles, with probe steps scaled by length and beta.
    reference_twiss = reference.twiss
    circuits = line.metadata['correction_knobs']['optics']
    vary = []
    for knob, magnet in zip(circuits['knobs'], circuits['quadrupoles'], strict=True):
        if re.match(r'(qd0[ab]|qf1[abcd])[lr]\.', magnet):
            beta = max(reference_twiss['betx', magnet], reference_twiss['bety', magnet])
            scale = 1e-3 / (float(line[magnet].length) * beta)
            vary.append(xt.Vary(knob, step=.25 * scale, weight=scale))
    vary = vary[columns]

    # Read the incoming machine once for all preservation targets.
    measurement = WaistMeasurement(line=line, reference=reference, feedback=feedback, knobs=[v.name for v in vary])
    acquisition = Acquisition(twiss=incoming_twiss, ideal=nominal)
    acquisition.capture_settings(line=line, knobs=measurement.knobs, feedback=feedback, feedback_history=())
    initial_reading = measurement.read(acquisition=acquisition)
    targets = build_waist_targets(measurement=measurement, reference=reference, initial_reading=initial_reading)
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference_twiss, settings=settings, name='IP waist',
        vary=vary, targets=targets, default_tol=1e-15, action_results={measurement: initial_reading},
        compute_metrics=lambda opt, reading: waist_metrics(
            reference=reference, initial_reading=initial_reading, reading=reading),
        goal=waist_goal)
    optimizer.rcond = 0.

    # Nominal workers probe their assigned knobs. Live fits use the prepared response.
    if not nominal:
        if ([v.step for v in optimizer.vary] != response_spec['steps']
                or line.metadata['commissioning']['fixed_taper_sha256'] != response_spec['taper']
                or reference.twiss_kwargs['delta0'] != response_spec['delta0']
                or reference.twiss_kwargs['radiation_method'] != response_spec['radiation_method']):
            raise ValueError('Actual waist probe settings differ from the cache')
        optimizer.set_response(response)

    correction = WaistCorrection(line=line, measurement=measurement, optimizer=optimizer)
    correction.orbit_tune_feedback = feedback
    correction.reference = reference
    correction.response_spec = response_spec
    correction.retain_initial(reading=initial_reading)
    return correction


def build_waist_targets(measurement, reference, initial_reading):
    """Center the nominal waist while preserving the incoming tunes and BPM optics."""
    target = measurement.target
    reference_twiss = reference.twiss
    ip = reference.ip_indices
    ips = reference_twiss.name[ip].tolist()
    bpms = reference_twiss.name[reference.bpm_indices].tolist()
    norm = reference.bpm_norm

    return [
        target('qx', value=initial_reading.qx, weight=1/1e-4),
        target('qy', value=initial_reading.qy, weight=1/1e-4),
        target('x', at=bpms, value=initial_reading['x', bpms], weight=1/(2e-6*norm), tag='bpm_x'),
        target('y', at=bpms, value=initial_reading['y', bpms], weight=1/(2e-6*norm), tag='bpm_y'),

        # Adjacent BPM phase advances include the pair across the ring boundary.
        target('dmux', at=bpms, value=initial_reading['dmux', bpms], weight=1/(1e-3*norm), tag='bpm_dmux'),
        target('dmuy', at=bpms, value=initial_reading['dmuy', bpms], weight=1/(1e-3*norm), tag='bpm_dmuy'),

        # Match alpha and the natural logarithm of beta star in both planes.
        target('alfx', at=ips, value=0., weight=1/.01, tag='ip_alfx'),
        target('alfy', at=ips, value=0., weight=1/.01, tag='ip_alfy'),
        target(lambda reading: np.log(reading.betx[ip]), value=np.log(reference_twiss.betx[ip]),
               weight=1/.005, labels=ips, tag='ip_log_betx'),
        target(lambda reading: np.log(reading.bety[ip]), value=np.log(reference_twiss.bety[ip]),
               weight=1/.005, labels=ips, tag='ip_log_bety'),

        target('dx', at=bpms, value=initial_reading['dx', bpms], weight=1/(1e-4*norm), tag='bpm_dx'),
        target('dy', at=bpms, value=initial_reading['dy', bpms], weight=1/(1e-4*norm), tag='bpm_dy'),
    ]


class WaistCorrection(Correction):
    """Fit the IP waist while preserving the incoming orbit, tunes and BPM optics."""

    stage = 'waist'
    default_gains = IP_GAINS
    knob_regularization_weight = IP_KNOB_REGULARIZATION_WEIGHT
    trial_errors = (ValueError, RuntimeError)
    retry_set_errors = False

    def measure_response(self):
        """Use centered Xdeps probes in target order, with the declared knob steps."""
        try:
            with self.measurement.ideal_probes():
                return self.optimizer.build_response().matrix
        finally:
            self.feedback.reset()

    def set(self, values):
        self.line.set(self.knobs, values)

    def measure(self, *, ideal=False) -> xt.Table:
        return self.measurement.measure(ideal=ideal)

    def correct(self, *, report=None):
        """Fit the waist until the physical tolerances are met or improvement stalls."""
        if self.optimizer.settings.max_iterations < 1:
            raise ValueError('IP max_iterations must be positive')
        self._reset_iterations()
        self.set(self.retained_knobs)
        reading = self.measure()
        cost = self.objective(reading)
        self.retain(reading)
        result = self._iterate(max_iterations=self.optimizer.settings.max_iterations,
                               initial_objective=cost, report=report)
        result.update(metrics=self.retained_metrics,
                      target_met=result['stop_reason'] == 'targets_met')
        return result

    def _scan_options(self, dk, current_cost):
        return {} if current_cost is None else dict(current_cost=current_cost)

    def _finish_step(self, row, solver, previous):
        reached = self.optimizer.goal(self.retained_reading, metrics=row['metrics'])
        row.update(target_met=bool(reached), inner_feedback=self.last_feedback)
        if reached:
            return 'targets_met'
        threshold = self.optimizer.settings.minimum_relative_improvement * max(previous, 1.)
        if row['accepted'] and previous - row['objective'] < threshold:
            return 'small_improvement'

    def _direction(self, reading):
        dk = super()._direction(reading)
        # Limit the largest change to 20 Vary weights without rotating the step.
        peak = self.optimizer.max_scaled_step(dk)
        if peak > 20.:
            dk = dk * (20. / peak)
        return dk

    def is_accepted(self, candidate_reading, reading, *, current_cost=None, return_info=False):
        """Keep a waist trial when it lowers the objective."""
        if current_cost is None:
            current_cost = self.objective(reading)
        cost, residual = self.objective(candidate_reading, return_residual=True)
        accepted = cost < current_cost
        if return_info:
            # Only retained waist points need full optics diagnostics.
            metrics = self.optimizer.compute_metrics(candidate_reading) if accepted else None
            return accepted, dict(objective=cost, metrics=metrics, residual=residual)
        return accepted

    @property
    def last_feedback(self):
        rows = self.retained_reading.acquisition.feedback_history
        return rows[-1] if rows else None


def waist_metrics(reference, initial_reading, reading):
    """BPM beta change is diagnostic and always relative to the incoming machine."""
    metrics = ip_metrics(reading_or_twiss=reading, reference=reference)
    bpms = reference.bpm_indices
    metrics['bpm_beta_change_rms'] = {
        k: float(np.sqrt(np.mean((reading[k][bpms] / initial_reading[k][bpms] - 1.)**2)))
        for k in ('betx', 'bety')}
    return metrics


def waist_goal(optimizer, reading, *, metrics=None):
    if metrics is None:
        metrics = optimizer.compute_metrics(reading)
    return optimizer.settings.targets_met(stage='waist', metrics=metrics)


class WaistMeasurement(IPOpticsMeasurement):
    """Acquire the physical IP optics after restoring orbit and tunes."""

    stage = 'waist'

    def __init__(self, line, reference, feedback, *, knobs):
        super().__init__(line=line, reference_twiss=reference.twiss,
                         observation_names=reference.twiss.name[reference.bpm_indices])
        self.feedback = feedback
        self.knobs = knobs

    def measure(self, *, ideal=False) -> xt.Table:
        # Reset before each trial and each +/- probe, including knobs set directly by Xdeps.
        self.feedback.reset()
        twiss, feedback_history = self.feedback.correct()
        check_inner_feedback(feedback_history)
        acquisition = Acquisition(twiss=twiss, ideal=ideal)
        acquisition.capture_settings(
            line=self.line, knobs=self.knobs, feedback=self.feedback, feedback_history=feedback_history)
        return self.read(acquisition=acquisition)

    def run(self, allow_failure=False):
        """Xdeps action entry point, including ideal finite-difference probes."""
        return self.measure(ideal=self._probe_kwargs is not None)


def waist_probe_sources():
    """Identify the waist declarations and measurements used by nominal probes."""
    return (WaistMeasurement, WaistCorrection.measure_response, check_inner_feedback,
            build_waist_correction, build_waist_targets)
