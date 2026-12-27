"""Targets and physical IP limits shared by the two chromatic fits."""

import numpy as np

from constraints import Constraint


def coupling_targets(measurement, delta, ip_scale, bpm_scale, value):
    """Keep the real and imaginary parts separate for phase-sensitive predictions."""
    ref = measurement.reference
    prefix = f'off_{delta:+.4f}_' if delta else ''
    for key in ('f1001', 'f1010'):
        for part in ('real', 'imag'):
            for at, indices, scale in [('ip', ref.ip_indices, ip_scale), ('bpm', ref.bpm_indices, bpm_scale)]:
                def read(m, key=key, part=part, indices=indices):
                    return getattr(m[delta][key], part)[indices]
                yield measurement.target(read, value=value, weight=1/scale, tag=f'{prefix}{at}_{key}_{part}')


def on_momentum_targets(measurement, *, match_ip):
    """Preserve incoming optics or restore the design waist and zero IP coupling."""
    ref = measurement.reference
    ip, bpm, norm = ref.ip_indices, ref.bpm_indices, ref.bpm_norm
    target = measurement.target
    goal = 0. if match_ip else 'preserve'
    return [
        target(lambda m: [m[0.].qx, m[0.].qy], 'preserve', weight=1/1e-4, tag='tunes'),
        target(lambda m: m[0.].x[bpm], 'preserve', weight=1/(2e-6*norm), tag='bpm_x'),
        target(lambda m: m[0.].y[bpm], 'preserve', weight=1/(2e-6*norm), tag='bpm_y'),
        target(lambda m: np.log(m[0.].betx[bpm]), 'preserve', weight=1/(.01*norm), tag='bpm_log_betx'),
        target(lambda m: np.log(m[0.].bety[bpm]), 'preserve', weight=1/(.01*norm), tag='bpm_log_bety'),
        target(lambda m: m[0.].mux[bpm], 'preserve', weight=1/(1e-3*norm), tag='bpm_mux'),
        target(lambda m: m[0.].muy[bpm], 'preserve', weight=1/(1e-3*norm), tag='bpm_muy'),
        target(lambda m: m[0.].alfx[ip], goal, weight=1/.01, tag='ip_alfx'),
        target(lambda m: m[0.].alfy[ip], goal, weight=1/.01, tag='ip_alfy'),
        target(lambda m: np.log(m[0.].betx[ip]), np.log(ref.twiss.betx[ip]) if match_ip else 'preserve',
               weight=1/.005, tag='ip_log_betx'),
        target(lambda m: np.log(m[0.].bety[ip]), np.log(ref.twiss.bety[ip]) if match_ip else 'preserve',
               weight=1/.005, tag='ip_log_bety'),
        *coupling_targets(measurement, 0., 3e-4, 2e-3*norm, goal),
        target(lambda m: m[0.].dy[ip], goal, weight=1/1e-6, tag='ip_dy'),
        target(lambda m: m[0.].dpy[ip], goal, weight=1/1e-4, tag='ip_dpy'),
        target(lambda m: m[0.].dy[bpm], 'preserve', weight=1/(1e-4*norm), tag='bpm_dy'),
    ]


def ip_constraints(measurement, targets, ip, *, optics=None):
    """Reuse the fitted targets for physical bounds at the IPs."""
    ref, limits = measurement.reference, ip.limits()
    alpha = limits['max_ip_alpha']
    bounds = [Constraint.bounds(targets[name], lower=-alpha, upper=alpha, tag=name)
              for name in ('ip_alfx', 'ip_alfy')]
    tol = limits['max_ip_beta_relative_error']
    for key in ('betx', 'bety'):
        name = 'ip_log_'+key
        beta = ref.twiss[key][ref.ip_indices]
        # A large incoming waist error can leave no positive lower bound.
        lower = np.log(beta) + np.log1p(-tol) if tol < 1 else np.log(np.finfo(float).tiny)
        upper = np.log(beta) + np.log1p(tol)
        bounds.append(Constraint.bounds(targets[name], lower=lower, upper=upper, tag=name))
        if optics is not None:
            name = 'bpm_log_'+key
            bounds.append(Constraint.rms(targets[name], center=np.log(measurement.initial[0.][key][ref.bpm_indices]),
                                         limit=optics.on_beta_change_rms, tag=name))

    dy = limits['max_ip_dy_m']
    bounds.append(Constraint.bounds(targets['ip_dy'], lower=-dy, upper=dy, tag='ip_dy'))
    if optics is not None:
        bounds.append(Constraint.norm(targets['global_cminus'], limit=limits['c_minus'], tag='global_cminus'))
    for key in ('f1001', 'f1010'):
        pair = [targets['ip_'+key+'_real'], targets['ip_'+key+'_imag']]
        bounds.append(Constraint.norm(pair, limit=limits['max_ip_'+key], per_component=True, tag=key))
    return bounds
