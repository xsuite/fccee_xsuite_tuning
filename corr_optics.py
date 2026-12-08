"""Phase optics: optimizer, response, metrics, goals and reporting."""

from functools import partial
import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction_with_orbit import CorrectionWithOrbit
from beam_measurements import PhaseOpticsMeasurement
from response_builders import normal_quadrupole_response


def build_phase_optics_corr_optimizer(line, reference, *, measurement,
                                      interaction_points, settings, response=None):
    """Build phase/Dx/tune correction for the installed individual k1 trims.

    response accepts a raw matrix or exported Xdeps response data, including SVD.

    Settings and noise configuration belong to the workflow. Model preparation
    uses analytic thick-quadrupole responses, without tracking, knob probes or
    noise draws. All evaluations take a retained measurement snapshot.
    """
    names = measurement.bpm_names
    target_values = measurement.from_twiss(reference, ideal=True)
    start_s = reference.s[measurement.indices]
    end_s = np.roll(start_s, -1).copy()
    end_s[-1] += reference.line_length
    ip_s = reference['s', list(interaction_points)]
    distance = np.abs(start_s[:, None] - ip_s[None, :])
    near_ip = np.any(np.minimum(distance, reference.line_length - distance)
                     < settings.ir_half_length, axis=1)
    spans_ip = np.any((ip_s[None, :] - start_s[:, None]) % reference.line_length
                      < (end_s - start_s)[:, None], axis=1)
    pair_weights = np.where(near_ip | spans_ip, settings.ir_phase_weight, 1.)
    targets = []
    for quantity in ('dmux', 'dmuy', 'dx'):
        weights = (pair_weights / settings.phase_scale if quantity != 'dx'
                   else np.full(len(names), settings.dispersion_weight)) / np.sqrt(len(names))
        targets.extend(measurement.target(quantity, at=name, value=target_values[quantity, name],
            weight=weight, tol=1e-15, tag=f'{quantity}@{name}')
            for name, weight in zip(names, weights))
    targets.extend(measurement.target(key, value=target_values[key],
        weight=1 / settings.tune_tol, tol=1e-15, tag=key) for key in ('qx', 'qy'))
    circuits = line.metadata['correction_knobs']['optics']
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        action_results={measurement: target_values},
        compute_metrics=phase_metrics, goal=phase_goal, print_metrics=print_phase_metrics,
        name='phase advances, horizontal dispersion and tunes',
        vary=[xt.Vary(knob, step=1e-7, weight=1.) for knob in circuits['knobs']], targets=targets)
    optimizer.measurement = measurement
    optimizer.reference_measurement = target_values
    if response is None:
        response, _ = normal_quadrupole_response(
            line, reference, circuits['quadrupoles'], [], [], names, phase_at=names)
    optimizer.rcond = settings.rcond
    optimizer.phase_rms_tol = settings.phase_rms_tol
    optimizer.phase_max_tol = settings.phase_max_tol
    optimizer.horizontal_dispersion_rms_tol = settings.horizontal_dispersion_rms_tol
    optimizer.tune_tol = settings.tune_tol
    optimizer.set_response(response)
    optimizer.correction_direction = partial(phase_correction_direction, optimizer)
    return optimizer


def phase_metrics(optimizer, measured):
    """Evaluate the fixed snapshot, including J and its estimated noise variance."""
    target = optimizer.reference_measurement
    phase_error = np.array([measured[key] - target[key] for key in ('dmux', 'dmuy')])
    dx_error = measured.dx - target.dx
    tune_error = np.array([measured[key] - target[key] for key in ('qx', 'qy')])
    residual = np.r_[phase_error.ravel(), dx_error, tune_error]
    weights = np.array([target.weight for target in optimizer.targets])
    phase_weights = weights[:phase_error.size].reshape(phase_error.shape)
    sigma = measured.noise_std
    variance = (4 * sigma**2 * max(np.sum(phase_weights**4 * (phase_error**2 - sigma**2)), 0.)
                + 2 * sigma**4 * np.sum(phase_weights**4))
    return dict(phase_rms=np.sqrt(np.mean(phase_error**2, axis=1)),
        phase_max=np.max(np.abs(phase_error), axis=1),
        dx_rms=float(np.sqrt(np.mean(dx_error**2))), tune_error=tune_error,
        objective=float(np.sum((weights * residual)**2)), objective_variance=float(variance))


def phase_goal(optimizer, measured):
    metrics = optimizer.compute_metrics(measured)
    return bool(np.all(metrics['phase_rms'] < optimizer.phase_rms_tol)
                and np.all(metrics['phase_max'] < optimizer.phase_max_tol)
                and metrics['dx_rms'] < optimizer.horizontal_dispersion_rms_tol
                and np.all(np.abs(metrics['tune_error']) < optimizer.tune_tol))


def print_phase_metrics(optimizer, measured, *, log=print):
    metrics = optimizer.compute_metrics(measured)
    log('Optics: phase RMS/max [turns]', metrics['phase_rms'], metrics['phase_max'],
        'Dx RMS [mm]', 1e3 * metrics['dx_rms'], 'tune errors', metrics['tune_error'])


def phase_correction_direction(optimizer, measured):
    """Return physical dk1 increments, scaling the whole direction to its bound."""
    reference = optimizer.reference_measurement
    residual = np.concatenate([np.atleast_1d(measured[key] - reference[key])
                               for key in ('dmux', 'dmuy', 'dx', 'qx', 'qy')])
    weights = np.array([target.weight for target in optimizer.targets])
    scales = np.array([vary.weight for vary in optimizer.vary])
    outputs = np.array([target.active for target in optimizer.targets])
    inputs = np.array([vary.active for vary in optimizer.vary])
    direction = np.zeros(len(optimizer.vary))
    direction[inputs] = -scales[inputs] * optimizer.response.svd.lstsq(
        (weights * residual)[outputs], rcond=optimizer.rcond)
    largest = np.max(np.abs(direction))
    if largest > optimizer.settings.max_trim_change:
        direction *= optimizer.settings.max_trim_change / largest
    return direction


def install_optics_knobs(line):
    """Install new optics trims initialized to zero, preserving k1 family expressions."""
    table = line.get_table()
    quadrupoles = list(dict.fromkeys(table.rows.match(element_type='Quadrupole').env_name))
    knobs = [f'dk1_corr_optimics_{name}' for name in quadrupoles]
    switch = 'on_corr_optics'
    assert all(knob not in line.vars for knob in knobs), 'Optics correction knobs already exist'
    line[switch] = 1.
    for name, knob in zip(quadrupoles, knobs):
        line[knob] = 0.
        line.ref[name].k1 += line.ref[switch] * line.ref[knob]

    line.metadata.setdefault('correction_knobs', {})['optics'] = dict(
        knobs=knobs, quadrupoles=quadrupoles, units='m^-2')
    return knobs


class OpticsCorrection(CorrectionWithOrbit):
    """Correct phase/Dx/tunes with optional fixed-weight orbit cleanup."""

    def __init__(self, line, *, optics_optimizer, orbit_correction=None, tune_correction=None):
        super().__init__(line, optimizer=optics_optimizer, orbit_correction=orbit_correction,
                         tune_correction=tune_correction)
        self.optics_optimizer = optics_optimizer

    def correct(self, *, measured, max_iterations, gains, noise_margin_sigma,
                alternate_orbit=False, orbit_corrector_strength_weight=None,
                orbit_only_if_needed=False,
                alternate_tunes=False, tune_gains=None,
                max_orbit_failures=None, max_consecutive_orbit_failures=None):
        """Accept noise-significant improvements after optional orbit cleanup."""
        self.noise_margin_sigma = noise_margin_sigma
        result = super().correct(measured=measured, max_iterations=max_iterations, gains=gains,
            alternate_orbit=alternate_orbit, orbit_corrector_strength_weight=orbit_corrector_strength_weight,
            orbit_only_if_needed=orbit_only_if_needed,
            alternate_tunes=alternate_tunes, tune_gains=tune_gains,
            max_orbit_failures=max_orbit_failures,
            max_consecutive_orbit_failures=max_consecutive_orbit_failures)
        result.report['optics_target_met'] = result.report['target_met']
        return result

    def _validate_input(self, measured):
        self._validate(measured)

    def _accept(self, before, after):
        margin = self.noise_margin_sigma * np.sqrt(
            before['objective_variance'] + after['objective_variance'])
        return dict(noise_margin=float(margin), accepted=bool(np.isfinite(margin)
            and before['objective'] - after['objective'] > margin))
