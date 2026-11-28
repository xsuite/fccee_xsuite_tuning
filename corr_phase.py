"""Normal-optics correction using BPM phase advances, tunes and BPM Dx.

Beta/alpha and IP dispersion appear only in diagnostic metrics. Response
construction uses the clean model, including its beta functions. No measured
beta/alpha values enter the least-squares objective or its stopping criteria.
This feasibility test uses ideal unwrapped BPM phases, without measurement
noise or reconstruction from turn-by-turn signals.
"""
from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import xtrack as xt

import corr_optics
import corr_tune
from correction_optimizer import CorrectionOptimizer
from twiss_settings import twiss_settings

DEFAULT_PHASE_CORR_SETTINGS = copy(corr_optics.DEFAULT_OPTICS_CORR_SETTINGS)
DEFAULT_PHASE_CORR_SETTINGS.phase_rms_tol = 2e-4  # turns, relaxed commissioning goal
DEFAULT_PHASE_CORR_SETTINGS.phase_max_tol = 1e-3
DEFAULT_PHASE_CORR_SETTINGS.phase_scale = 1e-4  # fit normalization, independent of stopping goal
DEFAULT_PHASE_CORR_SETTINGS.phase_weight = 1.
DEFAULT_PHASE_CORR_SETTINGS.dispersion_weight = 1.
DEFAULT_PHASE_CORR_SETTINGS.ir_phase_weight = 5.
DEFAULT_PHASE_CORR_SETTINGS.rcond = 1e-5


@dataclass(frozen=True)
class PhaseAdvance:
    plane: str
    start: str
    end: str
    wrap: bool = False

    def __call__(self, tw):
        return (tw['mu'+self.plane, self.end]-tw['mu'+self.plane, self.start]
                + self.wrap*tw['q'+self.plane])


def phase_advances(optimizer, tw, plane):
    mu = tw['mu'+plane][optimizer.monitor_indices]
    out = np.roll(mu, -1)-mu
    out[-1] += tw['q'+plane]
    return out


def build_phase_corr_optimizer(line, reference, *, knobs, observation_names,
                               interaction_points, ip_names, settings=None, **twiss_kwargs):
    settings = copy(DEFAULT_PHASE_CORR_SETTINGS) if settings is None else settings
    indices = reference.rows.indices[observation_names]
    names = [observation_names[i] for i in np.argsort(indices)]
    if len(names) < 2 or len(names) != len(set(names)):
        raise ValueError('Need at least two distinct BPMs')
    n = len(names)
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
            observable = PhaseAdvance(plane, start, end, i == n-1)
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
    return metrics


def goal(optimizer, tw):
    # Deliberately do not read beta, alpha or IP dispersion, even for stopping.
    errors = np.array([phase_advances(optimizer, tw, p)-phase_advances(optimizer, optimizer.reference, p)
                       for p in 'xy'])
    dx = (tw.dx-optimizer.reference.dx)[optimizer.monitor_indices]
    return bool(np.all(np.sqrt(np.mean(errors**2, axis=1)) < optimizer.phase_rms_tol)
                and np.all(np.max(np.abs(errors), axis=1) < optimizer.phase_max_tol)
                and np.sqrt(np.mean(dx**2)) < optimizer.dx_err_rms_tol
                and corr_tune.tune_goal(tw, optimizer.reference, tolerance=optimizer.tune_tol))


def print_metrics(optimizer, tw, *, log=print):
    metrics = compute_metrics(optimizer, tw)
    log('BPM phase error RMS/max [turns]', metrics['phase_err_rms'], metrics['phase_err_max'],
        'Dx RMS [mm]', metrics['dx_err_rms']*1e3)
    log('Diagnostics only: beta RMS [%]', metrics['beta_err_rms']*100,
        'IP alpha error', metrics['alpha_err_ip'], 'IP Dx error [mm]', metrics['dx_err_ip']*1e3)
