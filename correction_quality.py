"""Quality of a finite, evaluated checkpoint, independent of execution status."""
from math import isfinite


def require_finite(value, name='optics'):
    if isinstance(value, dict):
        for key, item in value.items():
            require_finite(item, f'{name}.{key}')
    elif isinstance(value, (list, tuple)):
        for item in value:
            require_finite(item, name)
    elif value is None or not isfinite(value):
        raise ValueError(f'Invalid numerical result in {name}')


def warning_issues(issues):
    """Keep strict guards and ungraded diagnostics at their original severity."""
    return [issue for issue in issues if 'warning_limit' not in issue
            or issue['value'] > issue['warning_limit']]


def final_issues(ip_report, chromatic_optics_report):
    """Use the last retained optics, excluding warnings from earlier stages."""
    skew = ((ip_report or {}).get('history') or [{}])[-1]
    return (chromatic_optics_report or {}).get('issues', skew.get('issues', []))


def needs_coupling_recovery(warnings):
    observables = {'max_ip_f1001', 'max_ip_f1010', 'bpm_f1001_rms', 'bpm_f1010_rms',
                   'c_minus', 'max_ip_dy_m', 'dy_rms_m'}
    return any(issue.get('observable') in observables for issue in warnings)


def recovery_improves(before, after):
    """Require fewer final warnings and no new or worse warning at any offset."""
    return (len(after) < len(before)
            and all('observable' in issue for issue in [*before, *after])
            and not regressions(before, after))


def target_issues(stage, metrics, ip, fit=None, waist=None):
    """Score the absolute targets independently of the skew preservation bounds."""
    require_finite(metrics, stage)
    issues = []

    def check(name, value, limit, delta=0., *, rtol=0., relative=False):
        if value > limit * (1 + rtol):
            issues.append(dict(stage=stage, observable=name, delta=delta,
                               value=float(value), limit=float(limit),
                               warning_limit=float(limit if relative else 2 * limit),
                               relative_excess=float(value / limit - 1) if limit else None))

    if stage == 'waist':
        check('max_ip_alpha', metrics['max_ip_alpha'], ip.waist_alpha_tolerance)
        check('max_ip_beta_relative_error', metrics['max_ip_beta_relative_error'],
              ip.waist_beta_relative_tolerance)
        return issues
    for key, limit in ip.limits().items():
        check(key, metrics[key], limit, rtol=1e-7)
    for name, d, value, limit, rtol, _ in joint_limits(metrics, waist, ip, fit):
        # Off-momentum C- and beta error preserve the incoming waist.
        relative = d != 0 and name in ('c_minus', 'betx_error_rms', 'bety_error_rms')
        check(name, value, limit, d, rtol=rtol, relative=relative)
    return issues


def joint_limits(metrics, waist, ip, fit):
    """Yield the waist-relative and distributed constraints in physical units."""
    yield 'dy_rms_m', 0., metrics['dy_rms_m'], fit.dy_limit_m, 0., 'On-momentum BPM Dy'
    bounds = {d: (a, b) for d, a, b in fit.bpm_rdt_limits}
    for d in (0., *ip.momentum_offsets):
        key = f'{d:+.4f}'
        row = metrics['off_momentum'][key] if d else metrics
        for rdt, limit in zip(('f1001', 'f1010'), bounds[abs(d)]):
            yield (f'bpm_{rdt}_rms', d, row['bpm_rdt_rms'][rdt], limit, 1e-7,
                   f'BPM {rdt} {key}')
        if d:
            start = waist['off_momentum'][key]
            limit = max(ip.c_minus_tolerance, ip.off_coupling_growth * start['c_minus'])
            yield 'c_minus', d, row['c_minus'], limit, 0., f'Waist C- {key}'
            for plane in ('betx', 'bety'):
                limit = start['beta_error_rms'][plane] + ip.off_beta_rms_tolerance
                yield (plane + '_error_rms', d, row['beta_error_rms'][plane], limit, 0.,
                       f'Waist {plane} {key}')


def regressions(incoming, trial):
    """No new violation or growth of a pre-existing violation at any offset."""
    previous = {(i['observable'], i['delta']): i['value'] for i in incoming}
    return [i for i in trial if i['value'] > previous.get(
        (i['observable'], i['delta']), 0.) * (1 + 1e-10)]
