"""Normal-optics correction using BPM phase advances, tunes and BPM Dx.

Beta/alpha and IP dispersion appear only in diagnostic metrics. Response
construction uses the clean model, including its beta functions. No measured
beta/alpha values enter the least-squares objective or its stopping criteria.
Phase advances have independent Gaussian readout errors, in turns. This is
a measurement model, not a reconstruction from turn-by-turn signals.
"""
from copy import copy, deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import xtrack as xt

import corr_optics
import corr_tune
from correction_optimizer import CorrectionOptimizer
from twiss_settings import twiss_settings

DEFAULT_PHASE_CORR_SETTINGS = copy(corr_optics.DEFAULT_OPTICS_CORR_SETTINGS)
DEFAULT_PHASE_CORR_SETTINGS.phase_rms_tol = 3e-4  # turns; three times readout RMS
DEFAULT_PHASE_CORR_SETTINGS.phase_max_tol = 1e-3
DEFAULT_PHASE_CORR_SETTINGS.phase_scale = 1e-4  # fit normalization, independent of stopping goal
DEFAULT_PHASE_CORR_SETTINGS.phase_weight = 1.
DEFAULT_PHASE_CORR_SETTINGS.dispersion_weight = 3.
DEFAULT_PHASE_CORR_SETTINGS.ir_phase_weight = 5.
DEFAULT_PHASE_CORR_SETTINGS.rcond = 1e-5
DEFAULT_PHASE_CORR_SETTINGS.phase_noise_rms = 1e-4  # per advance, per plane, turns
DEFAULT_PHASE_CORR_SETTINGS.phase_noise_seed = 20261128
DEFAULT_PHASE_CORR_SETTINGS.acceptance_nsigma = 3.


def configure_phase_measurements(line, *, rms=None, seed=None):
    """CLI overrides start a new reproducible stream; otherwise resume saved state."""
    if rms is None and seed is None:
        return
    previous = line.metadata.get('phase_measurements', {})
    rms = previous.get('rms', DEFAULT_PHASE_CORR_SETTINGS.phase_noise_rms) if rms is None else rms
    seed = previous.get('seed', DEFAULT_PHASE_CORR_SETTINGS.phase_noise_seed) if seed is None else seed
    if not np.isfinite(rms) or rms < 0:
        raise ValueError('Phase noise RMS must be finite and nonnegative')
    line.metadata['phase_measurements'] = dict(rms=float(rms), seed=int(seed))


class PhaseMeasurements:
    """One independent draw per Twiss measurement, reused by all its consumers.

    The clean reference and response are exact. Noise is stored separately from
    the physical Twiss columns. RNG state is persisted with the machine, so
    rebuilding responses or restarting does not restart the random sequence.
    The independent advance errors are not constrained to sum to the tune.
    """

    def __init__(self, line, reference, names, settings):
        self.reference = reference
        self.names = list(names)
        self.indices = {name: i for i, name in enumerate(names)}
        record = line.metadata.setdefault('phase_measurements', dict(
            rms=settings.phase_noise_rms, seed=settings.phase_noise_seed))
        self.rms, self.seed = float(record['rms']), int(record['seed'])
        if not np.isfinite(self.rms) or self.rms < 0:
            raise ValueError('Phase noise RMS must be finite and nonnegative')
        settings.phase_noise_rms, settings.phase_noise_seed = self.rms, self.seed
        self.signature = (self.rms, self.seed, tuple(self.names))
        self.zero_errors = np.zeros((2, len(self.names)))
        self.record = record
        record.update(units='turns', observable='adjacent BPM phase advance',
                      distribution='independent Gaussian per advance and plane')
        self.rng = np.random.default_rng(self.seed)
        if 'rng_state' in record:
            self.rng.bit_generator.state = deepcopy(record['rng_state'])

    def errors(self, tw):
        if tw is self.reference or self.rms == 0:
            return self.zero_errors
        key = '_phase_advance_measurement'
        sample = tw._data.get(key)
        if sample is None or sample['signature'] != self.signature:
            # Another response builder may have advanced the shared stream.
            if 'rng_state' in self.record:
                self.rng.bit_generator.state = deepcopy(self.record['rng_state'])
            sample = dict(signature=self.signature,
                          errors=self.rng.normal(0., self.rms, (2, len(self.names))))
            tw._data[key] = sample
            self.record['rng_state'] = deepcopy(self.rng.bit_generator.state)
            self.record['draws'] = self.record.get('draws', 0) + 1
        return sample['errors']


@dataclass(frozen=True)
class PhaseAdvance:
    plane: str
    start: str
    end: str
    wrap: bool = False
    measurements: object = None

    def __call__(self, tw):
        value = (tw['mu'+self.plane, self.end]-tw['mu'+self.plane, self.start]
                 + self.wrap*tw['q'+self.plane])
        if self.measurements is not None:
            value += self.measurements.errors(tw)[
                'xy'.index(self.plane), self.measurements.indices[self.start]]
        return value


def phase_advances(optimizer, tw, plane, *, measured=True):
    mu = tw['mu'+plane][optimizer.monitor_indices]
    out = np.roll(mu, -1)-mu
    out[-1] += tw['q'+plane]
    if measured:
        out += optimizer.phase_measurements.errors(tw)['xy'.index(plane)]
    return out


def phase_objective_noise_variance(optimizer, tw):
    """Estimate Var(J) from noisy readout and the actual phase-target weights.

    For independent Gaussian noise the variance is the sum of
    w**4 * (4 * true_residual**2 * sigma**2 + 2 * sigma**4).
    Estimate the weighted true squared residual with measured e**2-sigma**2,
    clipping its aggregate at zero. No noise-free diagnostic enters this rule.
    Dispersion and tune readouts have no noise in the current measurement model.
    """
    sigma = optimizer.phase_measurements.rms
    if sigma == 0:
        return 0.
    targets = [t for t in optimizer.targets
               if isinstance(t.tar, PhaseAdvance) and t.active]
    residuals = np.array([t.eval({t.action: tw}) - t.value for t in targets])
    weights = np.array([t.weight if t.weight is not None else 1. for t in targets])
    w4 = weights**4
    signal_squared = max(float(np.sum(w4 * (residuals**2 - sigma**2))), 0.)
    return float(4*sigma**2*signal_squared + 2*sigma**4*np.sum(w4))


def phase_improvement_margin(optimizer, before, after):
    """Estimated margin for independent baseline/trial readouts."""
    variance = (phase_objective_noise_variance(optimizer, before)
                + phase_objective_noise_variance(optimizer, after))
    return optimizer.settings.acceptance_nsigma * np.sqrt(variance)


def build_phase_corr_optimizer(line, reference, *, knobs, observation_names,
                               interaction_points, ip_names, settings=None, **twiss_kwargs):
    settings = copy(DEFAULT_PHASE_CORR_SETTINGS if settings is None else settings)
    indices = reference.rows.indices[observation_names]
    names = [observation_names[i] for i in np.argsort(indices)]
    if len(names) < 2 or len(names) != len(set(names)):
        raise ValueError('Need at least two distinct BPMs')
    n = len(names)
    measurements = PhaseMeasurements(line, reference, names, settings)
    # The temporary ordinary targets let the shared builder discover compound
    # knobs and compute physical derivatives. No action or SVD is evaluated.
    raw_targets = [xt.Target('mu'+p, at=name) for p in 'xy' for name in names]
    raw_targets += [xt.Target('dx', at=name) for name in names]
    raw_targets += [xt.Target('qx'), xt.Target('qy')]
    varies = [xt.Vary(name, container=line.vars, step=1e-7, max_step=.5, weight=1.) for name in knobs]
    raw = corr_optics.build_normal_quad_optics_response_matrix(
        SimpleNamespace(line=line, targets=raw_targets, vary=varies), reference)
    targets, rows = [], []
    ip_s = reference['s', interaction_points]
    for pindex, plane in enumerate('xy'):
        for i, start in enumerate(names):
            end = names[(i+1) % n]
            observable = PhaseAdvance(plane, start, end, i == n-1, measurements)
            s0, s1 = reference['s', start], reference['s', end]
            length = (s1-s0) % reference.line_length
            near_ip = np.any((ip_s-s0) % reference.line_length <= length)
            distances = np.abs(ip_s-s0)
            near_ip |= np.any(np.minimum(distances, reference.line_length-distances) < settings.ir_half_length)
            weight = settings.phase_weight/(settings.phase_scale*np.sqrt(n))
            if near_ip:
                weight *= settings.ir_phase_weight
            targets.append(xt.Target(observable, value=observable(reference), weight=weight,
                                     tol=1e-15, tag=f'dmu{plane}@{start}->{end}'))
            row = raw[pindex*n+(i+1)%n]-raw[pindex*n+i]
            if i == n-1:
                row = row+raw[3*n+pindex]
            rows.append(row)
    for i, name in enumerate(names):
        targets.append(xt.Target('dx', at=name, value=reference['dx',name], tol=1e-15,
                                 weight=settings.dispersion_weight/(settings.horizontal_dispersion_rms_tol*np.sqrt(n)),
                                 tag=f'dx@{name}'))
        rows.append(raw[2*n+i])
    for i, plane in enumerate('xy'):
        targets.append(xt.Target('q'+plane, value=reference['q'+plane], weight=1/settings.tune_tol, tol=1e-15))
        rows.append(raw[3*n+i])
    optimizer = CorrectionOptimizer(line=line, reference_twiss=reference, settings=settings,
        chrom=False, radiation_integrals=False, allow_twiss_failure=False,
        co_guess=dict(x=0,px=0,y=0,py=0,zeta=0,delta=0), **twiss_settings(twiss_kwargs),
        compute_metrics=compute_metrics, goal=goal, print_metrics=print_metrics,
        name='BPM phase advances and horizontal dispersion', vary=varies, targets=targets)
    optimizer.monitor_indices = reference.rows.indices[names]
    optimizer.phase_measurements = measurements
    optimizer.monitor_names = names
    optimizer.dispersion_indices = optimizer.monitor_indices
    optimizer.ip_indices = reference.rows.indices[ip_names]
    optimizer.set_response(np.array(rows))
    optimizer.rcond = settings.rcond
    for name in ('beta_err_rms_tol','beta_err_max_tol','tune_tol','alpha_ip_tol','phase_rms_tol','phase_max_tol'):
        setattr(optimizer, name, getattr(settings, name))
    optimizer.dx_err_rms_tol = settings.horizontal_dispersion_rms_tol
    optimizer.dx_err_ip_tol = settings.horizontal_dispersion_ip_tol  # diagnostic only
    return optimizer


def compute_metrics(optimizer, tw):
    metrics = corr_optics.compute_metrics(optimizer, tw)
    errors = np.array([phase_advances(optimizer, tw, p)-phase_advances(optimizer, optimizer.reference, p)
                       for p in 'xy'])
    metrics.update(phase_err_rms=np.sqrt(np.mean(errors**2, axis=1)),
                   phase_err_max=np.max(np.abs(errors), axis=1),
                   beta_err_ip=np.array([np.max(np.abs(
                       (tw['bet'+p]/optimizer.reference['bet'+p]-1)[optimizer.ip_indices])) for p in 'xy']))
    true_errors = np.array([phase_advances(optimizer, tw, p, measured=False)
                           - phase_advances(optimizer, optimizer.reference, p, measured=False)
                           for p in 'xy'])
    metrics['phase_true_err_rms_diagnostic'] = np.sqrt(np.mean(true_errors**2, axis=1))
    return metrics


def phase_dispersion_goal(optimizer, tw, *, require_max=True):
    """Measured phase/Dx criteria; tune polishing can use only their RMS limits."""
    # Deliberately do not read beta, alpha or IP dispersion, even for stopping.
    errors = np.array([phase_advances(optimizer, tw, p)-phase_advances(optimizer, optimizer.reference, p)
                       for p in 'xy'])
    dx = (tw.dx-optimizer.reference.dx)[optimizer.monitor_indices]
    return bool(np.all(np.sqrt(np.mean(errors**2, axis=1)) < optimizer.phase_rms_tol)
                and (not require_max or np.all(np.max(np.abs(errors), axis=1) < optimizer.phase_max_tol))
                and np.sqrt(np.mean(dx**2)) < optimizer.dx_err_rms_tol)


def goal(optimizer, tw):
    return (phase_dispersion_goal(optimizer, tw)
            and corr_tune.tune_goal(tw, optimizer.reference, tolerance=optimizer.tune_tol))


def print_metrics(optimizer, tw, *, log=print):
    metrics = compute_metrics(optimizer, tw)
    log('Measured BPM phase-advance error RMS/max [turns]', metrics['phase_err_rms'], metrics['phase_err_max'],
        'Dx RMS [mm]', metrics['dx_err_rms']*1e3)
    log('Diagnostics only: beta RMS [%]', metrics['beta_err_rms']*100,
        'IP alpha error', metrics['alpha_err_ip'], 'IP Dx error [mm]', metrics['dx_err_ip']*1e3)
