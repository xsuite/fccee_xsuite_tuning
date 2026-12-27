"""IP waist correction and the nominal response for the same Target and Vary lists."""
import re

import numpy as np
import xtrack as xt

from correction import Correction, IP_GAINS, IP_KNOB_REGULARIZATION_WEIGHT
from correction_optimizer import CorrectionOptimizer
from correction_quality import ip_metrics
from measurement import Acquisition, IPOpticsMeasurement
from orbit_tune_feedback import check_inner_feedback


__all__ = ['build_waist_correction', 'WaistCorrection']


def build_waist_correction(line, reference, feedback, initial, *, settings,
                           response=None, spec=None, nominal=False, columns=slice(None)):
    """Declare the same waist fit for nominal probes and live correction."""
    if nominal and (response is not None or spec is not None):
        raise ValueError('Nominal waist probes cannot use a prepared response')
    if not nominal and (response is None or spec is None):
        raise ValueError('Live waist correction requires a prepared response and specification')

    # Vary final-focus quadrupoles, with probe steps scaled by length and beta.
    twiss = reference.twiss
    circuits = line.metadata['correction_knobs']['optics']
    vary = []
    for knob, magnet in zip(circuits['knobs'], circuits['quadrupoles'], strict=True):
        if re.match(r'(qd0[ab]|qf1[abcd])[lr]\.', magnet):
            beta = max(twiss['betx', magnet], twiss['bety', magnet])
            scale = 1e-3 / (float(line[magnet].length) * beta)
            vary.append(xt.Vary(knob, step=.25 * scale, weight=scale))
    vary = vary[columns]

    # Read the incoming machine once for all preservation targets.
    measurement = WaistMeasurement(line, reference, feedback, knobs=[v.name for v in vary])
    acquisition = Acquisition(initial, ideal=nominal)
    acquisition.capture_settings(line, measurement.knobs, feedback, ())
    incoming = measurement.read(acquisition)
    targets = build_waist_targets(measurement, reference, incoming)
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=twiss, settings=settings, name='IP waist',
        vary=vary, targets=targets, default_tol=1e-15, action_results={measurement: incoming},
        compute_metrics=lambda opt, measured: waist_metrics(reference, incoming, measured),
        goal=waist_goal)
    optimizer.rcond = 0.

    # Nominal workers probe their assigned knobs. Live fits use the prepared response.
    if not nominal:
        if ([v.step for v in optimizer.vary] != spec['steps']
                or line.metadata['commissioning']['fixed_taper_sha256'] != spec['taper']
                or reference.twiss_kwargs['delta0'] != spec['delta0']
                or reference.twiss_kwargs['radiation_method'] != spec['radiation_method']):
            raise ValueError('Actual waist probe settings differ from the cache')
        optimizer.set_response(response)

    correction = WaistCorrection(line, measurement=measurement, optimizer=optimizer)
    correction.orbit_tune_feedback = feedback
    correction.reference = reference
    correction.spec = spec
    correction.retain_initial(incoming)
    return correction


def build_waist_targets(measurement, reference, incoming):
    """Center the nominal waist while preserving the incoming tunes and BPM optics."""
    target = measurement.target
    twiss = reference.twiss
    ip = reference.ip_indices
    ips = twiss.name[ip].tolist()
    bpms = twiss.name[reference.bpm_indices].tolist()
    norm = reference.bpm_norm

    return [
        target('qx', value=incoming.qx, weight=1/1e-4),
        target('qy', value=incoming.qy, weight=1/1e-4),
        target('x', at=bpms, value=incoming['x', bpms], weight=1/(2e-6*norm), tag='bpm_x'),
        target('y', at=bpms, value=incoming['y', bpms], weight=1/(2e-6*norm), tag='bpm_y'),

        # Adjacent BPM phase advances include the pair across the ring boundary.
        target('dmux', at=bpms, value=incoming['dmux', bpms], weight=1/(1e-3*norm), tag='bpm_dmux'),
        target('dmuy', at=bpms, value=incoming['dmuy', bpms], weight=1/(1e-3*norm), tag='bpm_dmuy'),

        # Match alpha and the natural logarithm of beta star in both planes.
        target('alfx', at=ips, value=0., weight=1/.01, tag='ip_alfx'),
        target('alfy', at=ips, value=0., weight=1/.01, tag='ip_alfy'),
        target(lambda m: np.log(m.betx[ip]), value=np.log(twiss.betx[ip]),
               weight=1/.005, labels=ips, tag='ip_log_betx'),
        target(lambda m: np.log(m.bety[ip]), value=np.log(twiss.bety[ip]),
               weight=1/.005, labels=ips, tag='ip_log_bety'),

        target('dx', at=bpms, value=incoming['dx', bpms], weight=1/(1e-4*norm), tag='bpm_dx'),
        target('dy', at=bpms, value=incoming['dy', bpms], weight=1/(1e-4*norm), tag='bpm_dy'),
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

    def measure(self, *, ideal=False):
        return self.measurement.measure(ideal=ideal)

    def correct(self, *, report=None):
        """Fit the waist until the physical tolerances are met or improvement stalls."""
        if self.optimizer.settings.max_iterations < 1:
            raise ValueError('IP max_iterations must be positive')
        self._reset_iterations()
        self.set(self.retained_knobs)
        snapshot = self.measure()
        cost = self.objective(snapshot)
        self.retain(snapshot)
        result = self._iterate(max_iterations=self.optimizer.settings.max_iterations,
                               initial_objective=cost, report=report)
        result.update(metrics=self.retained_metrics,
                      target_met=result['stop_reason'] == 'targets_met')
        return result

    def _scan_options(self, dk, current_cost):
        return {} if current_cost is None else dict(current_cost=current_cost)

    def _finish_step(self, row, solver, previous):
        reached = self.optimizer.goal(self.measured, metrics=row['metrics'])
        row.update(target_met=bool(reached), inner_feedback=self.last_feedback)
        if reached:
            return 'targets_met'
        threshold = self.optimizer.settings.minimum_relative_improvement * max(previous, 1.)
        if row['accepted'] and previous - row['objective'] < threshold:
            return 'small_improvement'

    def _direction(self, measured):
        dk = super()._direction(measured)
        # Limit the largest change to 20 Vary weights without rotating the step.
        peak = self.optimizer.max_scaled_step(dk)
        if peak > 20.:
            dk = dk * (20. / peak)
        return dk

    def is_accepted(self, candidate, measured, *, current_cost=None, return_info=False):
        """Keep a waist trial when it lowers the objective."""
        if current_cost is None:
            current_cost = self.objective(measured)
        cost, residual = self.objective(candidate, return_residual=True)
        accepted = cost < current_cost
        if return_info:
            # Only retained waist points need full optics diagnostics.
            metrics = self.optimizer.compute_metrics(candidate) if accepted else None
            return accepted, dict(objective=cost, metrics=metrics, residual=residual)
        return accepted

    @property
    def last_feedback(self):
        rows = self.measured.acquisition.iterations
        return rows[-1] if rows else None


def waist_metrics(reference, incoming, measured):
    """BPM beta change is diagnostic and always relative to the incoming machine."""
    metrics = ip_metrics(measured, reference)
    bpms = reference.bpm_indices
    metrics['bpm_beta_change_rms'] = {
        k: float(np.sqrt(np.mean((measured[k][bpms] / incoming[k][bpms] - 1.)**2)))
        for k in ('betx', 'bety')}
    return metrics


def waist_goal(optimizer, measured, *, metrics=None):
    if metrics is None:
        metrics = optimizer.compute_metrics(measured)
    return optimizer.settings.targets_met('waist', metrics)


class WaistMeasurement(IPOpticsMeasurement):
    """Acquire the physical IP optics after restoring orbit and tunes."""

    stage = 'waist'

    def __init__(self, line, reference, feedback, *, knobs):
        super().__init__(line, reference.twiss,
                         observation_names=reference.twiss.name[reference.bpm_indices])
        self.feedback = feedback
        self.knobs = knobs

    def measure(self, *, ideal=False):
        # Reset before each trial and each +/- probe, including knobs set directly by Xdeps.
        self.feedback.reset()
        twiss, iterations = self.feedback.correct()
        check_inner_feedback(iterations)
        acquisition = Acquisition(twiss, ideal=ideal)
        acquisition.capture_settings(self.line, self.knobs, self.feedback, iterations)
        return self.read(acquisition)

    def run(self, allow_failure=False):
        """Xdeps action entry point, including ideal finite-difference probes."""
        return self.measure(ideal=self._probe_kwargs is not None)


def waist_probe_sources():
    """Identify the waist declarations and measurements used by nominal probes."""
    return (WaistMeasurement, WaistCorrection.measure_response, check_inner_feedback,
            build_waist_correction, build_waist_targets)
