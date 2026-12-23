"""IP waist observables and the fixed-response quadrupole optimizer."""
import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer


def waist_fit_rows(data, blocks):
    """Project normalized waist residuals or response columns onto the same fit rows."""
    rows = {}
    scales = {}
    start = 0
    for block in blocks:
        end = start + block['length']
        rows[block['name']] = data[start:end]
        scales[block['name']] = block['scale']
        start = end
    if start != len(data):
        raise ValueError('Waist response layout does not match the data')

    # Keep the original RMS phase weight. At the ring boundary the advance
    # is mu(first) + Q - mu(last), with Q normalized separately in the cache.
    for plane, key in enumerate(('bpm_mux', 'bpm_muy')):
        mu = rows[key]
        tune = rows['tunes'][plane] * (scales['tunes'] / scales[key])
        rows[key] = np.diff(mu, axis=0, append=mu[:1] + tune)
    del rows['bpm_log_betx'], rows['bpm_log_bety']
    return np.concatenate(list(rows.values()), axis=0)


class WaistMeasurement(xt.Action):
    """Read the radiating optics after the existing inner orbit and tune feedback."""

    def __init__(self, evaluation, target):
        self.evaluation = evaluation
        self.blocks = evaluation.spec['blocks']
        self.normalized_target = target
        names, scales = [], []
        for block in self.blocks:
            name = block['name']
            if name in ('bpm_log_betx', 'bpm_log_bety'):
                continue
            if name == 'tunes':
                names.extend(['qx', 'qy'])
            else:
                locations = evaluation.spec['ips' if name.startswith('ip_') else 'bpm_names']
                quantity = name.replace('bpm_mu', 'bpm_dmu')
                names.extend(f'{quantity}@{location}' for location in locations)
            scales.extend([block['scale']] * block['length'])
        self.names = np.asarray(names)
        self.scales = np.asarray(scales)
        self.reference = xt.Table(dict(name=self.names,
            value=waist_fit_rows(target, self.blocks) * self.scales))

    def run(self, allow_failure=False):
        vector = self.evaluation.evaluate()
        # Difference before projecting to retain precision in the closing phase advance.
        residual = waist_fit_rows(vector - self.normalized_target, self.blocks)
        values = self.reference.value + residual * self.scales
        return xt.Table(dict(name=self.names, value=values, residual=residual,
                             twiss=self.evaluation.last_twiss),
                        col_names=['name', 'value', 'residual'])

    def physical_response(self, response, knob_scales):
        """Undo both cache normalizations before Xdeps applies Target and Vary weights."""
        matrix = waist_fit_rows(response['matrix'], self.blocks)
        return matrix * self.scales[:, None] / knob_scales


def waist_metrics(optimizer, measured):
    evaluation = optimizer.measurement.evaluation
    tw = measured.twiss
    metrics = evaluation.model.metrics(tw)
    obs = evaluation.model.obs
    base = evaluation.feedback.base
    metrics['bpm_beta_change_rms'] = {
        k: float(np.sqrt(np.mean((tw[k][obs] / base[k][obs] - 1.)**2)))
        for k in ('betx', 'bety')}
    return metrics


def build_waist_corr_optimizer(evaluation, response, scales, target, *, settings, target_met):
    """Bind the normalized cache to physical observables and individual k1 trims."""
    measurement = WaistMeasurement(evaluation, target)
    reference = measurement.reference
    targets = [measurement.target('value', at=i, value=value, weight=1. / scale,
                                  tol=1e-15, tag=name)
               for i, (name, value, scale) in enumerate(
                   zip(reference.name, reference.value, measurement.scales, strict=True))]
    vary = [xt.Vary(knob, weight=scale, step=.25 * scale)
            for knob, scale in zip(evaluation.spec['knobs'], scales, strict=True)]

    def waist_goal(optimizer, measured, *, metrics=None):
        if metrics is None:
            metrics = optimizer.compute_metrics(measured)
        return target_met(metrics)

    optimizer = CorrectionOptimizer(
        line=evaluation.model.line, reference_twiss=evaluation.model.ref,
        settings=settings, name='IP waist', vary=vary, targets=targets,
        action_results={measurement: reference}, compute_metrics=waist_metrics, goal=waist_goal)
    optimizer.measurement = measurement
    optimizer.reference_measurement = reference
    optimizer.rcond = 0.
    if 'optimizer_response' in response:
        optimizer.set_response(response['optimizer_response'])
    else:
        optimizer.set_response(measurement.physical_response(response, scales))
    return optimizer
