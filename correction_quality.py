"""Quality of a finite, evaluated checkpoint, independent of execution status."""
from math import isfinite

from corr_orbit import rms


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


def target_issues(stage, metrics, ip, skew_settings=None, waist=None, *, verify_c_minus=True):
    """Check the supplied IP limits and measure off-momentum changes from the waist."""
    require_finite(metrics, stage)
    issues = []

    def check(name, value, limit, delta=0., *, rtol=0., relative=False):
        if name == 'c_minus' and not verify_c_minus:
            return  # Gain trials use measured BPM RDTs. Verify C- on the retained point.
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
    check('dy_rms_m', metrics['dy_rms_m'], skew_settings.dy_limit_m)

    # BPM limits are absolute. Off-momentum C- and beta preserve the waist.
    bounds = {d: (a, b) for d, a, b in skew_settings.bpm_rdt_limits}
    for d in (0., *ip.momentum_offsets):
        key = f'{d:+.4f}'
        row = metrics['off_momentum'][key] if d else metrics
        for rdt, limit in zip(('f1001', 'f1010'), bounds[abs(d)]):
            check(f'bpm_{rdt}_rms', row['bpm_rdt_rms'][rdt], limit, d, rtol=1e-7)
        if d:
            start = waist['off_momentum'][key]
            limit = ip.off_c_minus_limit(start['c_minus'])
            check('c_minus', row['c_minus'], limit, d, relative=True)
            for plane in ('betx', 'bety'):
                limit = start['beta_error_rms'][plane] + ip.off_beta_rms_tolerance
                check(plane + '_error_rms', row['beta_error_rms'][plane], limit, d, relative=True)
    return issues


def regressions(incoming, trial):
    """No new violation or growth of a pre-existing violation at any offset."""
    previous = {(i['observable'], i['delta']): i['value'] for i in incoming}
    return [i for i in trial if i['value'] > previous.get(
        (i['observable'], i['delta']), 0.) * (1 + 1e-10)]


def ip_metrics(reading_or_twiss, reference):
    """Common IP diagnostics of a Twiss table or a measured optics reading."""
    ip = reference.ip_indices
    return dict(qx=float(reading_or_twiss.qx), qy=float(reading_or_twiss.qy),
                qs=float(reading_or_twiss.qs), c_minus=float(reading_or_twiss.c_minus),
                max_ip_f1001=float(max(abs(reading_or_twiss.f1001[ip]))),
                max_ip_f1010=float(max(abs(reading_or_twiss.f1010[ip]))),
                max_ip_dy_m=float(max(abs(reading_or_twiss.dy[ip]))),
                max_ip_alpha=float(max(max(abs(reading_or_twiss[k][ip])) for k in ('alfx', 'alfy'))),
                max_ip_beta_relative_error=float(max(
                    max(abs(reading_or_twiss[k][ip]/reference.twiss[k][ip]-1)) for k in ('betx', 'bety'))))


def chromatic_metrics(reading, reference, reference_reading):
    """Both fits check Dy, coupling and the off-momentum beta error against clean optics."""
    metrics = ip_metrics(reading[0.], reference)
    metrics['off_momentum'] = {}
    bpm = reference.bpm_indices
    for d, offset_reading in reading.items():
        row = metrics
        if d:
            reference_at_offset = reference_reading[d]
            row = metrics['off_momentum'][f'{d:+.4f}'] = dict(
                c_minus=float(offset_reading.c_minus),
                beta_error_rms={k: rms(offset_reading[k][bpm]/reference_at_offset[k][bpm]-1)
                                for k in ('betx', 'bety')})
        row['dy_rms_m'] = rms(offset_reading.dy[bpm])
        row['bpm_rdt_rms'] = {k: rms(abs(offset_reading[k][bpm])) for k in ('f1001', 'f1010')}
    return metrics


def reloaded_feedback_issues(skew):
    """Check both feedback loops on the independently loaded skew checkpoint."""
    if not skew.get('reload_checked'):
        raise ValueError('Chromatic Dy and coupling checkpoint was not verified after reload')
    require_finite(skew['reloaded_orbit_rms_m'], 'reloaded orbit')
    require_finite(skew['reloaded_tune_errors'], 'reloaded tunes')
    issues = []
    for name, value, limit in (
            ('orbit_rms_m', max(skew['reloaded_orbit_rms_m'].values()), skew.get('orbit_tolerance_m')),
            ('tune_error', max(map(abs, skew['reloaded_tune_errors'])), skew.get('tune_tolerance'))):
        if limit is not None and value > limit:
            issues.append(dict(stage='chromatic_dy_and_coupling', observable=name, delta=0.,
                value=value, limit=limit, relative_excess=value / limit - 1))
    return issues


def record_joint_quality(progress, ip_settings, skew_settings):
    """Only a successfully reloaded, finite checkpoint can continue with misses."""
    waist, skew = progress['history']
    feedback = reloaded_feedback_issues(skew)
    waist['issues'] = target_issues('waist', waist['metrics'], ip_settings)
    skew['issues'] = target_issues('chromatic_dy_and_coupling', skew['metrics'], ip_settings, skew_settings,
                                   progress.get('waist_reference', skew['before']))
    skew['issues'].extend(feedback)
    for row in (waist, skew):
        if not row['target_met'] and not row['issues']:
            row['issues'] = [dict(stage=row['stage'], message=reason)
                             for reason in row.get('acceptance_failures') or [row['stop_reason']]]
        row['warnings'] = warning_issues(row['issues'])
    progress['issues'] = waist['issues'] + skew['issues']
    progress['warnings'] = waist['warnings'] + skew['warnings']
