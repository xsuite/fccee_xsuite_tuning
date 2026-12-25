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
        return self.measurement.from_acquisition(self.acquire(ideal=ideal))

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


def build_waist_targets(measurement, initial, reference):
    """Match the four IPs and preserve the optics at entry to this pass."""
    ips = measurement.reference.ip_indices
    bpms = measurement.reference.bpm_indices
    norm = measurement.reference.bpm_norm
    targets = measurement.targets
    return [
        # Keep tunes and BPM orbit.
        *targets('qx', value=initial.qx, weight=1/1e-4),
        *targets('qy', value=initial.qy, weight=1/1e-4),
        *targets('x', at=bpms, value=initial.x[bpms], weight=1/(2e-6*norm)),
        *targets('y', at=bpms, value=initial.y[bpms], weight=1/(2e-6*norm)),

        # Keep adjacent phase advances, including the pair across the ring boundary.
        *targets('dmux', at=bpms, value=initial.dmux[bpms], weight=1/(1e-3*norm)),
        *targets('dmuy', at=bpms, value=initial.dmuy[bpms], weight=1/(1e-3*norm)),

        # Center the waist and restore nominal beta star in both planes.
        *targets('alfx', at=ips, value=0., weight=1/.01),
        *targets('alfy', at=ips, value=0., weight=1/.01),
        *targets('log_betx', at=ips, value=np.log(reference.betx[ips]), weight=1/.005),
        *targets('log_bety', at=ips, value=np.log(reference.bety[ips]), weight=1/.005),

        # Keep BPM dispersion.
        *targets('dx', at=bpms, value=initial.dx[bpms], weight=1/(1e-4*norm)),
        *targets('dy', at=bpms, value=initial.dy[bpms], weight=1/(1e-4*norm)),
    ]


def build_waist_vary(line, reference):
    """Select individual final-focus quadrupole trims and physical probe steps."""
    optics = line.metadata['correction_knobs']['optics']
    vary = []
    for knob, magnet in zip(optics['knobs'], optics['quadrupoles'], strict=True):
        if re.match(r'(qd0[ab]|qf1[abcd])[lr]\.', magnet):
            beta = max(reference['betx', magnet], reference['bety', magnet])
            scale = 1e-3 / (float(line[magnet].length) * beta)
            vary.append(xt.Vary(knob, step=.25 * scale, weight=scale))
    return vary


def waist_goal(optimizer, measured, *, metrics=None):
    if metrics is None:
        metrics = optimizer.compute_metrics(measured)
    return optimizer.settings.targets_met('waist', metrics)


def waist_metrics(optimizer, measured):
    measurement = optimizer.measurement
    optics = measured.acquisition.get(measurement.optics)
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
        optics = acquisition.get(self.optics)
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
        return self.optimizer.correction.measure(ideal=self._probe_kwargs is not None)


def build_waist_corr_optimizer(line, reference, feedback, initial, *, settings, columns=slice(None),
                               optics=None, ideal=False):
    """Use identical targets and varies for clean probes and correction on a seed."""
    measurement = WaistMeasurement(line, reference, feedback, optics=optics)
    vary = build_waist_vary(line, reference.twiss)[columns]
    measurement.knobs = [v.name for v in vary]
    correction = WaistCorrection(measurement)
    entrance = correction.capture_settings(Acquisition(initial, ideal=ideal))
    measurement.entrance = measurement.optics.from_acquisition(entrance)
    targets = build_waist_targets(measurement, measurement.entrance, reference.twiss)
    target_values = measurement.reference_measurement = xt.Table(dict(
        name=np.array(measurement.names), value=np.array([t.value for t in targets])))
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference.twiss, settings=settings, name='IP waist',
        vary=vary, targets=targets, action_results={measurement: target_values},
        compute_metrics=waist_metrics, goal=waist_goal)
    optimizer.measurement = measurement
    optimizer.reference_measurement = target_values
    optimizer.rcond = 0.
    measurement.optimizer = optimizer
    optimizer.correction = correction
    correction.optimizer = optimizer
    correction.retain_entrance(entrance)
    return optimizer


def measure_waist_response(optimizer):
    """Xdeps uses Target order and physical Vary.step for centered differences."""
    try:
        with optimizer.measurement.ideal_probes():
            return optimizer.build_response().matrix
    finally:
        optimizer.measurement.feedback.reset()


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
    reference = optimizer.measurement.reference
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
            build_waist_targets, build_waist_vary, build_waist_corr_optimizer,
            measure_waist_response, _nominal_columns, prepare_waist_matrix)
