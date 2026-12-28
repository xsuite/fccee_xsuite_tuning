"""Targets and physical IP limits shared by the two chromatic fits."""

import numpy as np

from constraints import Constraint


def coupling_targets(measurement, delta, ip_scale, bpm_scale, value):
    """Keep the real and imaginary parts separate for phase-sensitive predictions."""
    reference = measurement.reference
    prefix = f'off_{delta:+.4f}_' if delta else ''
    for key in ('f1001', 'f1010'):
        for part in ('real', 'imag'):
            for at, indices, scale in [('ip', reference.ip_indices, ip_scale),
                                       ('bpm', reference.bpm_indices, bpm_scale)]:
                def read(reading, key=key, part=part, indices=indices):
                    return getattr(reading[delta][key], part)[indices]
                yield measurement.target(read, value=value, weight=1/scale, tag=f'{prefix}{at}_{key}_{part}')


def on_momentum_targets(measurement, *, match_ip):
    """Preserve incoming optics or restore the design waist and zero IP coupling."""
    reference = measurement.reference
    ip, bpm, norm = reference.ip_indices, reference.bpm_indices, reference.bpm_norm
    target = measurement.target
    goal = 0. if match_ip else 'preserve'
    return [
        target(lambda reading: [reading[0.].qx, reading[0.].qy], value='preserve', weight=1/1e-4, tag='tunes'),
        target(lambda reading: reading[0.].x[bpm], value='preserve', weight=1/(2e-6*norm), tag='bpm_x'),
        target(lambda reading: reading[0.].y[bpm], value='preserve', weight=1/(2e-6*norm), tag='bpm_y'),
        target(lambda reading: np.log(reading[0.].betx[bpm]), value='preserve', weight=1/(.01*norm), tag='bpm_log_betx'),
        target(lambda reading: np.log(reading[0.].bety[bpm]), value='preserve', weight=1/(.01*norm), tag='bpm_log_bety'),
        target(lambda reading: reading[0.].mux[bpm], value='preserve', weight=1/(1e-3*norm), tag='bpm_mux'),
        target(lambda reading: reading[0.].muy[bpm], value='preserve', weight=1/(1e-3*norm), tag='bpm_muy'),
        target(lambda reading: reading[0.].alfx[ip], value=goal, weight=1/.01, tag='ip_alfx'),
        target(lambda reading: reading[0.].alfy[ip], value=goal, weight=1/.01, tag='ip_alfy'),
        target(lambda reading: np.log(reading[0.].betx[ip]),
               value=np.log(reference.twiss.betx[ip]) if match_ip else 'preserve',
               weight=1/.005, tag='ip_log_betx'),
        target(lambda reading: np.log(reading[0.].bety[ip]),
               value=np.log(reference.twiss.bety[ip]) if match_ip else 'preserve',
               weight=1/.005, tag='ip_log_bety'),
        *coupling_targets(measurement=measurement, delta=0., ip_scale=3e-4, bpm_scale=2e-3*norm, value=goal),
        target(lambda reading: reading[0.].dy[ip], value=goal, weight=1/1e-6, tag='ip_dy'),
        target(lambda reading: reading[0.].dpy[ip], value=goal, weight=1/1e-4, tag='ip_dpy'),
        target(lambda reading: reading[0.].dy[bpm], value='preserve', weight=1/(1e-4*norm), tag='bpm_dy'),
    ]


def ip_constraints(reference, targets, ip_settings, *, optics_settings=None, on_momentum_reading=None):
    """Reuse the fitted targets for physical bounds at the IPs."""
    limits = ip_settings.limits()
    alpha = limits['max_ip_alpha']
    bounds = [Constraint.bounds(targets=targets[name], lower=-alpha, upper=alpha, tag=name)
              for name in ('ip_alfx', 'ip_alfy')]
    tol = limits['max_ip_beta_relative_error']
    for key in ('betx', 'bety'):
        name = 'ip_log_'+key
        beta = reference.twiss[key][reference.ip_indices]
        # A large incoming waist error can leave no positive lower bound.
        lower = np.log(beta) + np.log1p(-tol) if tol < 1 else np.log(np.finfo(float).tiny)
        upper = np.log(beta) + np.log1p(tol)
        bounds.append(Constraint.bounds(targets=targets[name], lower=lower, upper=upper, tag=name))
        if optics_settings is not None:
            name = 'bpm_log_'+key
            bounds.append(Constraint.rms(
                targets=targets[name], center=np.log(on_momentum_reading[key][reference.bpm_indices]),
                limit=optics_settings.on_beta_change_rms, tag=name))

    dy = limits['max_ip_dy_m']
    bounds.append(Constraint.bounds(targets=targets['ip_dy'], lower=-dy, upper=dy, tag='ip_dy'))
    if optics_settings is not None:
        bounds.append(Constraint.norm(
            targets=targets['global_cminus'], limit=limits['c_minus'], tag='global_cminus'))
    for key in ('f1001', 'f1010'):
        pair = [targets['ip_'+key+'_real'], targets['ip_'+key+'_imag']]
        bounds.append(Constraint.norm(targets=pair, limit=limits['max_ip_'+key], per_component=True, tag=key))
    return bounds
