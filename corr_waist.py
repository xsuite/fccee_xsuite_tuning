"""IP waist correction and the nominal response for the same Target and Vary lists."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import re

import numpy as np
import xtrack as xt

from beam_measurements import IPOpticsMeasurement
from correction_optimizer import CorrectionOptimizer
from ip_acquisition import IPCorrectionBase, check_inner_feedback
from measurement import Acquisition, Measurement


def build_waist_targets(measurement, initial, reference):
    """Match the four IPs and preserve the optics at entry to this pass."""
    ips = measurement.model.ii
    bpms = measurement.model.obs
    norm = np.sqrt(len(bpms))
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


def waist_targets_met(metrics, settings):
    return (metrics['max_ip_alpha'] <= settings.waist_alpha_tolerance
            and metrics['max_ip_beta_relative_error'] <= settings.waist_beta_relative_tolerance)


def waist_goal(optimizer, measured, *, metrics=None):
    if metrics is None:
        metrics = optimizer.compute_metrics(measured)
    return waist_targets_met(metrics, optimizer.settings)


def waist_metrics(optimizer, measured):
    measurement = optimizer.measurement
    optics = measured.acquisition.get(measurement.optics)
    metrics = measurement.model.metrics(optics)
    obs = measurement.model.obs
    base = measurement.entrance
    metrics['bpm_beta_change_rms'] = {
        k: float(np.sqrt(np.mean((optics[k][obs] / base[k][obs] - 1.)**2)))
        for k in ('betx', 'bety')}
    return metrics


class WaistMeasurement(Measurement):
    """Project retained physical optics onto the rows requested by the fit."""

    stage = 'waist'

    def __init__(self, model, feedback, *, optics=None):
        super().__init__(model.line, reference=model.ref)
        self.model = model
        self.feedback = feedback
        self.optics = optics or IPOpticsMeasurement(model.line, model.ref,
            observation_names=model.ref.name[model.obs])
        self.groups = []
        self.names = []

    def targets(self, quantity, *, at=None, value, weight):
        """Declare a scalar or one target per observation, in physical units."""
        self.groups.append((quantity, at))
        if at is None:
            names = [quantity]
        else:
            prefix = 'ip_' if np.array_equal(at, self.model.ii) else (
                'bpm_' if np.array_equal(at, self.model.obs) else '')
            names = [f'{prefix}{quantity}@{self.model.names[i]}' for i in at]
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
        return dict(name=self.reference.name, value=np.concatenate(parts),
                    uncertainty=dict(value=np.concatenate(errors))), ['name', 'value']

    def run(self, allow_failure=False):
        """Xdeps action entry point, including ideal finite-difference probes."""
        return self.optimizer.correction.measure(ideal=self._probe_kwargs is not None)


class WaistCorrection(IPCorrectionBase):
    """Own the feedback and acquire one machine state for each trial."""

    stage = 'waist'

    def __init__(self, measurement):
        self.measurement = measurement
        self.model = measurement.model
        self.line = self.model.line
        self.feedback = measurement.feedback
        self.knobs = measurement.knobs

    def acquire(self, *, ideal=False):
        # This reset must also happen for each of Xdeps' +/- response probes.
        self.feedback.reset()
        tw, iterations = self.feedback.correct()
        check_inner_feedback(iterations)
        return self.capture_settings(Acquisition(tw, ideal=ideal), iterations=iterations)

    error_format = staticmethod(str)

    def correct(self, *, report=None):
        """Fit the waist until the physical tolerances are met or improvement stalls."""
        if self.optimizer.settings.max_iterations < 1:
            raise ValueError('IP max_iterations must be positive')
        self.set(self.retained_knobs)
        snapshot = self.measure()
        cost, snapshot['residual'] = self.objective(snapshot, return_residual=True)
        self.retain(snapshot)
        result = self._run_iterations(cost, report)
        result.update(metrics=self.retained_metrics,
                      target_met=result['stop_reason'] == 'targets_met')
        return result

    def _finish_step(self, row, trials, solver, previous):
        if row['accepted']:
            self.measured['residual'] = trials[-1]['residual']
        reached = self.optimizer.goal(self.measured, metrics=row['metrics'])
        row.update(target_met=bool(reached), inner_feedback=self.last_feedback,
                   trial_errors=[trial for trial in trials if 'error' in trial])
        if reached:
            return 'targets_met'
        threshold = self.optimizer.settings.minimum_relative_improvement * max(previous, 1.)
        if row['accepted'] and previous - row['objective'] < threshold:
            return 'small_improvement'

    def _goal(self, measured):
        metrics = self.retained_metrics if measured is self.measured else None
        return self.optimizer.goal(measured, metrics=metrics)

    def correction_direction(self, measured, *, return_info=False):
        """Propose physical increments with the penalty anchored at stage entry."""
        dk = self.optimizer.correction_direction(measured,
            knob_values=measured.acquisition.knob_values,
            knob_regularization_weight=self.knob_regularization_weight,
            knob_regularization_target=self.entrance.acquisition.knob_values)
        # Limit the largest change to 20 Vary weights without rotating the step.
        peak = np.max(np.abs(dk / [v.weight for v in self.optimizer.vary]))
        if peak > 20.:
            dk = dk * (20. / peak)
        return (dk, None) if return_info else dk

    def is_accepted(self, candidate, measured, *, current_cost=None, return_info=False):
        """Keep a waist trial when it lowers the objective."""
        if current_cost is None:
            current_cost = self.objective(measured)
        cost, residual = self.objective(candidate, return_residual=True)
        accepted = cost < current_cost
        if return_info:
            return accepted, dict(objective=cost, residual=residual)
        return accepted

    def retain(self, measured):
        super().retain(measured)
        rows = measured.acquisition.iterations
        self.last_feedback = rows[-1] if rows else None


def build_waist_corr_optimizer(model, feedback, initial, *, settings, columns=slice(None),
                               optics=None, ideal=False):
    """Use identical targets and varies for clean probes and correction on a seed."""
    measurement = WaistMeasurement(model, feedback, optics=optics)
    vary = build_waist_vary(model.line, model.ref)[columns]
    measurement.knobs = [v.name for v in vary]
    correction = WaistCorrection(measurement)
    entrance = correction.capture_settings(Acquisition(initial, ideal=ideal))
    measurement.entrance = measurement.optics.from_acquisition(entrance)
    targets = build_waist_targets(measurement, measurement.entrance, model.ref)
    reference = measurement.reference = xt.Table(dict(
        name=np.array(measurement.names), value=np.array([t.value for t in targets])))
    optimizer = CorrectionOptimizer(
        line=model.line, reference_twiss=model.ref, settings=settings, name='IP waist',
        vary=vary, targets=targets, action_results={measurement: reference},
        compute_metrics=waist_metrics, goal=waist_goal)
    optimizer.measurement = measurement
    optimizer.reference_measurement = reference
    optimizer.rcond = 0.
    measurement.optimizer = optimizer
    optimizer.correction = correction
    correction.optimizer = optimizer
    correction.retain_entrance(entrance)
    return optimizer


def build_waist_correction(model, feedback, initial, *, settings, response, spec):
    """Bind the nominal response to the incoming waist and check the probe settings."""
    optimizer = build_waist_corr_optimizer(model, feedback, initial, settings=settings)
    optimizer.set_response(response)
    if ([v.step for v in optimizer.vary] != spec['steps']
            or model.line.metadata['commissioning']['fixed_taper_sha256'] != spec['taper']
            or model.kw['delta0'] != spec['delta0']
            or model.kw['radiation_method'] != spec['radiation_method']):
        raise ValueError('Actual waist probe settings differ from the cache')
    optimizer.correction.spec = spec
    return optimizer.correction


def measure_waist_response(optimizer):
    """Xdeps uses Target order and physical Vary.step for centered differences."""
    try:
        with optimizer.measurement.ideal_probes():
            return optimizer.build_response().matrix
    finally:
        optimizer.measurement.feedback.reset()


def _nominal_columns(reference_dir, settings, columns):
    from corr_ip import IPOrbitTuneFeedback, nominal_model, orbit_response_data
    model = nominal_model(reference_dir, settings)
    initial = model.twiss()
    feedback = IPOrbitTuneFeedback(model, initial, orbit_response_data(reference_dir))
    opt = build_waist_corr_optimizer(model, feedback, initial, settings=settings, columns=columns, ideal=True)
    matrix = measure_waist_response(opt)
    return tuple(t.tag for t in opt.targets), [(v.name, v.step) for v in opt.vary], matrix


def prepare_waist_matrix(optimizer, settings, report):
    """Keep each set of response probes on an independent nominal line."""
    count = min(settings.response_workers, len(optimizer.vary))
    if count == 1:
        return measure_waist_response(optimizer)
    model = optimizer.measurement.model
    rows = tuple(t.tag for t in optimizer.targets)
    probes = [(v.name, v.step) for v in optimizer.vary]
    matrix = np.empty((len(rows), len(probes)))
    with ProcessPoolExecutor(count, mp_context=get_context('spawn')) as pool:
        jobs = {pool.submit(_nominal_columns, model.reference_dir, settings, slice(i, None, count)): i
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
