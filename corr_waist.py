"""IP waist correction and the nominal response for the same Target and Vary lists."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import re

import numpy as np
import xtrack as xt

from correction import Correction
from correction_optimizer import CorrectionOptimizer
from correction_quality import ip_metrics
from ip_acquisition import IP_GAINS, IP_KNOB_REGULARIZATION_WEIGHT, IPOpticsMeasurement, check_inner_feedback
from measurement import Acquisition, Measurement


__all__ = ['build_waist_correction', 'WaistCorrection']


def build_waist_correction(line, reference, feedback, initial, *, settings, response, spec):
    """Bind the nominal response to the incoming waist and check the probe settings."""
    optimizer = build_waist_corr_optimizer(line, reference, feedback, initial, settings=settings)
    optimizer.set_response(response)
    if ([v.step for v in optimizer.vary] != spec['steps']
            or line.metadata['commissioning']['fixed_taper_sha256'] != spec['taper']
            or reference.twiss_kwargs['delta0'] != spec['delta0']
            or reference.twiss_kwargs['radiation_method'] != spec['radiation_method']):
        raise ValueError('Actual waist probe settings differ from the cache')
    optimizer.correction.spec = spec
    return optimizer.correction


class WaistCorrection(Correction):
    """Own the feedback and acquire one machine state for each trial."""

    stage = 'waist'
    default_gains = IP_GAINS
    knob_regularization_weight = IP_KNOB_REGULARIZATION_WEIGHT
    trial_errors = (ValueError, RuntimeError)
    retry_set_errors = False

    def __init__(self, measurement):
        self.measurement = measurement
        self.reference = measurement.reference
        self.line = measurement.line
        self.orbit_tune_feedback = measurement.feedback
        self.knobs = measurement.knobs

    def acquire(self, *, ideal=False):
        # This reset must also happen for each of Xdeps' +/- response probes.
        self.feedback.reset()
        tw, iterations = self.feedback.correct()
        check_inner_feedback(iterations)
        return self.capture_settings(Acquisition(tw, ideal=ideal), iterations=iterations)

    def set(self, values):
        self.line.set(self.knobs, values)

    def measure(self, *, ideal=False):
        return self.measurement.read(self.acquire(ideal=ideal))

    def correct(self, *, report=None):
        """Fit the waist until the physical tolerances are met or improvement stalls."""
        if self.optimizer.settings.max_iterations < 1:
            raise ValueError('IP max_iterations must be positive')
        self._reset_iterations()
        self.set(self.retained_knobs)
        snapshot = self.measure()
        cost, snapshot['residual'] = self.objective(snapshot, return_residual=True)
        self.retain(snapshot)
        result = self._iterate(max_iterations=self.optimizer.settings.max_iterations,
                               initial_objective=cost, report=report)
        result.update(metrics=self.retained_metrics,
                      target_met=result['stop_reason'] == 'targets_met')
        return result

    def _scan_options(self, dk, current_cost):
        return {} if current_cost is None else dict(current_cost=current_cost)

    def _finish_step(self, row, solver, previous):
        if row['accepted']:
            self.measured['residual'] = row['trials'][-1]['residual']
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

    def retain(self, measured):
        super().retain(measured)
        rows = measured.acquisition.iterations
        self.last_feedback = rows[-1] if rows else None


def waist_goal(optimizer, measured, *, metrics=None):
    if metrics is None:
        metrics = optimizer.compute_metrics(measured)
    return optimizer.settings.targets_met('waist', metrics)


def waist_metrics(optimizer, measured):
    measurement = optimizer.correction.measurement
    optics = measurement.optics.read(measured.acquisition)
    metrics = ip_metrics(optics, measurement.reference)
    obs = measurement.reference.bpm_indices
    base = measurement.entrance
    metrics['bpm_beta_change_rms'] = {
        k: float(np.sqrt(np.mean((optics[k][obs] / base[k][obs] - 1.)**2)))
        for k in ('betx', 'bety')}
    return metrics


class WaistMeasurement(Measurement):
    """Project retained physical optics onto the rows requested by the fit."""

    stage = 'waist'

    def __init__(self, line, reference, feedback, *, optics=None):
        super().__init__(line, reference=reference.twiss)
        self.reference = reference
        self.feedback = feedback
        self.optics = optics or IPOpticsMeasurement(line, reference.twiss,
            observation_names=reference.twiss.name[reference.bpm_indices])
        self.groups = []
        self.names = []

    def targets(self, quantity, *, at=None, value, weight):
        """Declare a scalar or one target per observation, in physical units."""
        self.groups.append((quantity, at))
        if at is None:
            names = [quantity]
        else:
            prefix = 'ip_' if np.array_equal(at, self.reference.ip_indices) else (
                'bpm_' if np.array_equal(at, self.reference.bpm_indices) else '')
            names = [f'{prefix}{quantity}@{self.reference.twiss.name[i]}' for i in at]
        first = len(self.names)
        self.names.extend(names)
        values = np.broadcast_to(value, (len(names),))
        return [self.target('value', at=i, value=v, weight=weight, tol=1e-15, tag=name)
                for i, (name, v) in enumerate(zip(names, values), first)]

    def _extract(self, acquisition):
        optics = self.optics.read(acquisition)
        parts, errors = [], []
        for key, indices in self.groups:
            quantity = key.removeprefix('log_')
            if quantity in optics:
                values = optics[quantity]
                sigma = optics.uncertainty[quantity]
            else:
                # Additional Twiss columns without an instrument model are exact.
                values, sigma = acquisition.twiss[quantity], 0.
            if indices is None:
                part = np.array([values])
            else:
                part = values[indices]
                if np.ndim(sigma):
                    sigma = sigma[indices]
            if key.startswith('log_'):
                sigma = sigma / part
                part = np.log(part)
            parts.append(part)
            errors.append(np.broadcast_to(sigma, part.shape))
        data = dict(name=self.reference_measurement.name, value=np.concatenate(parts),
                    uncertainty=dict(value=np.concatenate(errors)))
        return xt.Table(data, col_names=['name', 'value'])

    def run(self, allow_failure=False):
        """Xdeps action entry point, including ideal finite-difference probes."""
        return self.correction.measure(ideal=self._probe_kwargs is not None)


def build_waist_corr_optimizer(line, reference, feedback, initial, *, settings, columns=slice(None),
                               optics=None, ideal=False):
    """Use identical targets and varies for clean probes and correction on a seed."""
    measurement = WaistMeasurement(line, reference, feedback, optics=optics)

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
    measurement.knobs = [v.name for v in vary]
    correction = WaistCorrection(measurement)
    entrance = correction.capture_settings(Acquisition(initial, ideal=ideal))
    incoming = measurement.entrance = measurement.optics.read(entrance)

    # Target the nominal waist while preserving the incoming BPM readings.
    ips, bpms, norm = reference.ip_indices, reference.bpm_indices, reference.bpm_norm
    rows = measurement.targets
    targets = [
        # Keep tunes and BPM orbit.
        *rows('qx', value=incoming.qx, weight=1/1e-4),
        *rows('qy', value=incoming.qy, weight=1/1e-4),
        *rows('x', at=bpms, value=incoming.x[bpms], weight=1/(2e-6*norm)),
        *rows('y', at=bpms, value=incoming.y[bpms], weight=1/(2e-6*norm)),

        # Keep adjacent phase advances, including the pair across the ring boundary.
        *rows('dmux', at=bpms, value=incoming.dmux[bpms], weight=1/(1e-3*norm)),
        *rows('dmuy', at=bpms, value=incoming.dmuy[bpms], weight=1/(1e-3*norm)),

        # Center the waist and restore nominal beta star in both planes.
        *rows('alfx', at=ips, value=0., weight=1/.01),
        *rows('alfy', at=ips, value=0., weight=1/.01),
        *rows('log_betx', at=ips, value=np.log(twiss.betx[ips]), weight=1/.005),
        *rows('log_bety', at=ips, value=np.log(twiss.bety[ips]), weight=1/.005),

        # Keep BPM dispersion.
        *rows('dx', at=bpms, value=incoming.dx[bpms], weight=1/(1e-4*norm)),
        *rows('dy', at=bpms, value=incoming.dy[bpms], weight=1/(1e-4*norm)),
    ]

    # Build the optimizer in the same row order as the projected readings.
    target_values = measurement.reference_measurement = xt.Table(dict(
        name=np.array(measurement.names), value=np.array([t.value for t in targets])))
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference.twiss, settings=settings, name='IP waist',
        vary=vary, targets=targets, action_results={measurement: target_values},
        compute_metrics=waist_metrics, goal=waist_goal)
    optimizer.reference_measurement = target_values
    optimizer.rcond = 0.
    measurement.correction = correction
    optimizer.correction = correction
    correction.optimizer = optimizer
    correction.retain_entrance(entrance)
    return optimizer


def measure_waist_response(optimizer):
    """Xdeps uses Target order and physical Vary.step for centered differences."""
    try:
        with optimizer.correction.measurement.ideal_probes():
            return optimizer.build_response().matrix
    finally:
        optimizer.correction.feedback.reset()


def _nominal_columns(reference_dir, settings, columns):
    from ip_references import nominal_ip_line, nominal_feedback
    line, reference = nominal_ip_line(reference_dir, settings)
    feedback = nominal_feedback(line, reference)
    opt = build_waist_corr_optimizer(line, reference, feedback, feedback.base,
                                     settings=settings, columns=columns, ideal=True)
    matrix = measure_waist_response(opt)
    return tuple(t.tag for t in opt.targets), [(v.name, v.step) for v in opt.vary], matrix


def prepare_waist_matrix(optimizer, settings, report):
    """Keep each set of response probes on an independent nominal line."""
    count = min(settings.response_workers, len(optimizer.vary))
    if count == 1:
        return measure_waist_response(optimizer)
    reference = optimizer.correction.reference
    rows = tuple(t.tag for t in optimizer.targets)
    probes = [(v.name, v.step) for v in optimizer.vary]
    matrix = np.empty((len(rows), len(probes)))
    with ProcessPoolExecutor(count, mp_context=get_context('spawn')) as pool:
        jobs = {pool.submit(_nominal_columns, reference.reference_dir, settings, slice(i, None, count)): i
                for i in range(count)}
        completed = 0
        for job in as_completed(jobs):
            i = jobs[job]
            worker_rows, worker_probes, data = job.result()
            if worker_rows != rows or worker_probes != probes[i::count]:
                raise ValueError('Waist worker targets or probes differ')
            matrix[:, i::count] = data
            completed += len(worker_probes)
            report(completed)
    return matrix


def waist_probe_sources():
    """Identify the waist declarations and measurements used by nominal probes."""
    return (WaistMeasurement, WaistCorrection.__init__, WaistCorrection.acquire,
            WaistCorrection.measure, WaistCorrection.set, check_inner_feedback,
            build_waist_corr_optimizer, measure_waist_response, _nominal_columns, prepare_waist_matrix)
