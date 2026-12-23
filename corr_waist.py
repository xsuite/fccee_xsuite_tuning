"""IP waist correction and the nominal response for the same Target and Vary lists."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import re

import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer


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
        *targets('dmux', at=bpms, value=phase_advances(initial, bpms, 'x'), weight=1/(1e-3*norm)),
        *targets('dmuy', at=bpms, value=phase_advances(initial, bpms, 'y'), weight=1/(1e-3*norm)),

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
    tw = measured.twiss
    metrics = measurement.model.metrics(tw)
    obs = measurement.model.obs
    base = measurement.feedback.base
    metrics['bpm_beta_change_rms'] = {
        k: float(np.sqrt(np.mean((tw[k][obs] / base[k][obs] - 1.)**2)))
        for k in ('betx', 'bety')}
    return metrics


def phase_advances(tw, indices, plane):
    mu = tw['mu' + plane][indices]
    return np.diff(mu, append=mu[0] + tw['q' + plane])


class WaistMeasurement(xt.Action):
    """Read the requested Twiss quantities after orbit and tune feedback."""

    stage = 'waist'

    def __init__(self, model, feedback):
        self.model = model
        self.feedback = feedback
        self.groups = []
        self.names = []
        self.last_twiss = self.last_feedback = None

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

    def read(self, tw):
        parts = []
        for key, indices in self.groups:
            if indices is None:
                part = [tw[key]]
            elif key in ('dmux', 'dmuy'):
                part = phase_advances(tw, indices, key[-1])
            elif key in ('log_betx', 'log_bety'):
                part = np.log(tw[key[4:]][indices])
            else:
                part = tw[key][indices]
            parts.append(part)
        return np.concatenate(parts)

    def set(self, values):
        self.model.line.set(self.knobs, values)

    def evaluate(self):
        """Return physical readings for optional directional checks."""
        return self.run().value

    def run(self, allow_failure=False):
        # This reset must also happen for each of Xdeps' +/- response probes.
        self.feedback.reset()
        tw, iterations = self.feedback.both()
        final = iterations[-1]
        orbit_error = max(final['orbit']['after'].values())
        tune_error = max(abs(v) for v in final['tune_error'])
        if orbit_error > 1e-9 or tune_error > 1e-7:
            raise RuntimeError(f'Inner correction failed: orbit RMS={orbit_error:g}, tune error={tune_error:g}')
        self.last_twiss, self.last_feedback = tw, final
        values = self.read(tw)
        return xt.Table(dict(name=self.reference.name, value=values, twiss=tw),
                        col_names=['name', 'value'])


def build_waist_corr_optimizer(model, feedback, initial, *, settings, columns=slice(None)):
    """Use identical targets and varies for clean probes and correction on a seed."""
    measurement = WaistMeasurement(model, feedback)
    targets = build_waist_targets(measurement, initial, model.ref)
    vary = build_waist_vary(model.line, model.ref)[columns]
    measurement.knobs = [v.name for v in vary]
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
    return optimizer


def measure_waist_response(optimizer):
    """Xdeps uses Target order and physical Vary.step for centered differences."""
    try:
        return optimizer.build_response().matrix
    finally:
        optimizer.measurement.feedback.reset()


def _nominal_columns(reference_dir, settings, columns):
    from corr_ip import Feedback, nominal_model, orbit_response_data
    model = nominal_model(reference_dir, settings)
    initial = model.twiss()
    feedback = Feedback(model, initial, orbit_response_data(reference_dir))
    opt = build_waist_corr_optimizer(model, feedback, initial, settings=settings, columns=columns)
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
