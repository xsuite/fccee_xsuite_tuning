"""Phase optics: optimizer, response, metrics, goals and reporting."""

import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction import Correction
from measurement import DispersionMeasurement, Measurement
from corr_tune import TuneMeasurement
from response_builders import normal_quadrupole_response


__all__ = ['install_optics_knobs', 'build_optics_correction', 'OpticsCorrection']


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


def build_optics_correction(line, reference, *, settings, observation_names, rng,
                            dispersion_measurement, tune_measurement, response=None):
    """Build the phase and Dx correction with the shared dispersion and tune readouts."""
    measurement = PhaseOpticsMeasurement(
        line=line, reference=reference, observation_names=observation_names,
        noise_std=settings.phase_noise_std, rng=rng,
        dispersion_measurement=dispersion_measurement, tune_measurement=tune_measurement)
    optimizer = build_phase_optics_corr_optimizer(
        line=line, reference=reference, measurement=measurement, settings=settings,
        interaction_points=settings.interaction_points, response=response)
    return OpticsCorrection(line, optimizer=optimizer)


class OpticsCorrection(Correction):
    """Correct phase/Dx/tunes with optional fixed-weight orbit cleanup."""

    def _direction(self, measured):
        """Limit the largest physical trim change without rotating the step."""
        direction = super()._direction(measured)
        largest = np.max(np.abs(direction))
        limit = self.optimizer.settings.max_trim_change
        if largest > limit:
            direction *= limit / largest
        return direction

    def correct(self, *, measured, max_iterations, gains, noise_margin_sigma, **kwargs):
        """Accept noise-significant improvements after optional orbit cleanup."""
        self.noise_margin_sigma = noise_margin_sigma
        return super().correct(measured=measured, max_iterations=max_iterations, gains=gains, **kwargs)

    def _validate_input(self, measured, metrics):
        self._validate(measured, metrics)

    def _accept(self, before, after):
        margin = self.noise_margin_sigma * np.sqrt(
            before['objective_variance'] + after['objective_variance'])
        return dict(noise_margin=float(margin), accepted=bool(np.isfinite(margin)
            and before['objective'] - after['objective'] > margin))


def phase_advances(tw, indices, plane):
    """Adjacent phase advances, including the pair across the ring boundary."""
    mu = tw['mu' + plane][indices]
    return np.diff(mu, append=mu[0] + tw['q' + plane])


class PhaseMeasurement(Measurement):
    """Adjacent-BPM phase advances, with the existing independent pair noise."""

    def __init__(self, line, reference, *, observation_names, noise_std, rng):
        super().__init__(line, reference=reference, rng=rng)
        self.indices = np.sort(reference.rows.indices[list(observation_names)])
        self.bpm_names = list(reference.name[self.indices])
        self.noise_std = noise_std

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        advances = [phase_advances(twiss, self.indices, plane) for plane in 'xy']
        data = dict(name=np.array(self.bpm_names), dmux=advances[0], dmuy=advances[1], noise_std=0.)
        return xt.Table(data, col_names=['name', 'dmux', 'dmuy'])

    def _apply_noise(self, measured):
        # Preserve the existing draw shape/order, including the closing BPM pair.
        sigma = self.noise_std
        if sigma:
            noise = self.rng.normal(scale=sigma, size=(2, len(self.bpm_names)))
            measured.dmux += noise[0]
            measured.dmuy += noise[1]
        measured.noise_std = sigma
        measured.uncertainty.update(dmux=sigma, dmuy=sigma)


class PhaseOpticsMeasurement(Measurement):
    """Compose phase advances, horizontal dispersion and shared tune readings."""

    def __init__(self, line, reference, *, observation_names, noise_std, rng,
                 dispersion_measurement=None, tune_measurement=None):
        super().__init__(line, reference=reference, rng=rng)
        self.phase_measurement = PhaseMeasurement(line, reference,
            observation_names=observation_names, noise_std=noise_std, rng=rng)
        self.dispersion_measurement = dispersion_measurement or DispersionMeasurement(line, reference=reference)
        self.tune_measurement = tune_measurement or TuneMeasurement(line, reference=reference)
        self.indices = self.phase_measurement.indices
        self.bpm_names = self.phase_measurement.bpm_names

    @property
    def noise_std(self):
        return self.phase_measurement.noise_std

    @noise_std.setter
    def noise_std(self, value):
        self.phase_measurement.noise_std = value

    def _extract(self, acquisition):
        phases = self.phase_measurement.read(acquisition)
        dispersion = self.dispersion_measurement.read(acquisition)
        tunes = self.tune_measurement.read(acquisition)
        data = dict(name=phases.name.copy(), dmux=phases.dmux.copy(), dmuy=phases.dmuy.copy(),
            dx=dispersion.dx[self.indices].copy(), qx=tunes.qx, qy=tunes.qy, noise_std=phases.noise_std,
            uncertainty=dict(phases.uncertainty, dx=dispersion.uncertainty['dx'],
                             qx=tunes.uncertainty['qx'], qy=tunes.uncertainty['qy']))
        return xt.Table(data, col_names=['name', 'dmux', 'dmuy', 'dx'])


def phase_pair_weights(measurement, interaction_points, settings):
    """Emphasize pairs near or across an IP, including the closing pair."""
    reference = measurement.reference_twiss
    start_s = reference.s[measurement.indices]
    end_s = np.roll(start_s, -1).copy()
    end_s[-1] += reference.line_length
    ip_s = reference['s', list(interaction_points)]
    distance = np.abs(start_s[:, None] - ip_s[None, :])
    near_ip = np.any(np.minimum(distance, reference.line_length - distance)
                     < settings.ir_half_length, axis=1)
    spans_ip = np.any((ip_s[None, :] - start_s[:, None]) % reference.line_length
                      < (end_s - start_s)[:, None], axis=1)
    return np.where(near_ip | spans_ip, settings.ir_phase_weight, 1.)


def build_phase_optics_targets(measurement, reference, interaction_points, settings):
    """Match ideal adjacent-BPM advances, horizontal dispersion and tunes."""
    names = measurement.bpm_names
    norm = np.sqrt(len(names))
    phase_weights = phase_pair_weights(measurement, interaction_points, settings) / settings.phase_scale

    def at_bpms(key, weights):
        return [measurement.target(key, at=name, value=reference[key, name],
                                   weight=w / norm, tol=1e-15, tag=f'{key}@{name}')
                for name, w in zip(names, np.broadcast_to(weights, len(names)), strict=True)]

    return [
        *at_bpms('dmux', phase_weights),
        *at_bpms('dmuy', phase_weights),
        *at_bpms('dx', settings.dispersion_weight),
        measurement.target('qx', value=reference.qx, weight=1/settings.tune_tol, tol=1e-15, tag='qx'),
        measurement.target('qy', value=reference.qy, weight=1/settings.tune_tol, tol=1e-15, tag='qy'),
    ]


def build_phase_optics_vary(line):
    knobs = line.metadata['correction_knobs']['optics']['knobs']
    return [xt.Vary(knob, step=1e-7, weight=1.) for knob in knobs]


def phase_optics_response(optimizer):
    """Calculate the physical derivatives in the optimizer's row and column order."""
    measurement = optimizer.measurement
    line = measurement.line
    circuits = line.metadata['correction_knobs']['optics']
    magnets = dict(zip(circuits['knobs'], circuits['quadrupoles'], strict=True))
    quadrupoles = [magnets[v.name] for v in optimizer.vary]
    matrix, _ = normal_quadrupole_response(
        line, optimizer.reference, quadrupoles, phase_at=measurement.bpm_names,
        targets=optimizer.targets)
    return matrix


def build_phase_optics_corr_optimizer(line, reference, *, measurement,
                                      interaction_points, settings, response=None):
    """Use a prepared response or integrate the clean thick-quadrupole model."""
    measurement.reference_twiss = reference
    target_values = measurement.from_twiss(reference, ideal=True)
    targets = build_phase_optics_targets(measurement, target_values, interaction_points, settings)
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        action_results={measurement: target_values},
        compute_metrics=phase_metrics, goal=phase_goal, print_metrics=print_phase_metrics,
        name='phase advances, horizontal dispersion and tunes',
        vary=build_phase_optics_vary(line), targets=targets)
    optimizer.measurement = measurement
    optimizer.reference_measurement = target_values
    if response is None:
        response = phase_optics_response(optimizer)
    optimizer.rcond = settings.rcond
    optimizer.phase_rms_tol = settings.phase_rms_tol
    optimizer.phase_max_tol = settings.phase_max_tol
    optimizer.horizontal_dispersion_rms_tol = settings.horizontal_dispersion_rms_tol
    optimizer.tune_tol = settings.tune_tol
    optimizer.set_response(response)
    return optimizer


def phase_diagnostics(optimizer, measured):
    """Report physical errors at all BPMs, independently of the fitted rows."""
    target = optimizer.reference_measurement
    phase_error = np.array([measured[key] - target[key] for key in ('dmux', 'dmuy')])
    dx_error = measured.dx - target.dx
    tune_error = np.array([measured[key] - target[key] for key in ('qx', 'qy')])
    return dict(phase_rms=np.sqrt(np.mean(phase_error**2, axis=1)),
        phase_max=np.max(np.abs(phase_error), axis=1),
        dx_rms=float(np.sqrt(np.mean(dx_error**2))), tune_error=tune_error)


def phase_objective_variance(targets, measured, residual):
    """Estimate the variance of the objective for independent Gaussian readings."""
    uncertainty = measured.uncertainty
    readings = {}
    linear = np.zeros(len(targets))
    quadratic = np.zeros(len(targets))
    for target, error in zip(targets, residual, strict=True):
        if not target.active:
            continue
        key = target.tar[0] if isinstance(target.tar, tuple) else target.tar
        sigma = uncertainty[key]
        if not sigma:
            continue
        # Targets using the same reading share one noise draw. Collect the
        # coefficients of (error + weight * sigma * z)**2 before taking variances.
        i = readings.setdefault(target.tar, len(readings))
        weighted_sigma = target.weight * sigma
        linear[i] += 2 * error * weighted_sigma
        quadratic[i] += weighted_sigma**2
    # Remove the expected noise contribution to the observed linear term.
    signal = np.sum(linear**2 - 4 * quadratic**2)
    return float(max(signal, 0.) + 2 * np.sum(quadratic**2))


def phase_metrics(optimizer, measured, **fit_options):
    """Evaluate the fit and physical diagnostics without drawing new noise."""
    cost, residual = optimizer.objective(measured, return_residual=True, **fit_options)
    return dict(phase_diagnostics(optimizer, measured), objective=cost,
                objective_variance=phase_objective_variance(optimizer.targets, measured, residual))


def phase_goal(optimizer, measured, *, metrics=None):
    if metrics is None:
        metrics = phase_diagnostics(optimizer, measured)
    return bool(np.all(np.asarray(metrics['phase_rms']) < optimizer.phase_rms_tol)
                and np.all(np.asarray(metrics['phase_max']) < optimizer.phase_max_tol)
                and metrics['dx_rms'] < optimizer.horizontal_dispersion_rms_tol
                and np.all(np.abs(metrics['tune_error']) < optimizer.tune_tol))


def print_phase_metrics(optimizer, measured, *, log=print):
    metrics = optimizer.compute_metrics(measured)
    log('Optics: phase RMS/max [turns]', metrics['phase_rms'], metrics['phase_max'],
        'Dx RMS [mm]', 1e3 * metrics['dx_rms'], 'tune errors', metrics['tune_error'])
