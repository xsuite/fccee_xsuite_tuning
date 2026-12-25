"""Coupling and vertical dispersion: setup, metrics, goals and reporting."""

from copy import copy
from types import SimpleNamespace
import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction import Correction
from measurement import DispersionMeasurement, Measurement
from corr_tune import TuneMeasurement
from machine_layout import sextupole_groups
from response_builders import skew_quadrupole_derivatives, skew_quadrupole_optics


__all__ = ['install_coupling_knobs', 'build_coupling_correction', 'CouplingCorrection']


DEFAULT_COUPLING_CORR_SETTINGS = SimpleNamespace(
    rcond=1e-6,
    c_minus_tol=0.0003,
    dispersion_rms_tol=0.001,
    dispersion_weight=1.,
)


def install_coupling_knobs(line, *, groups=None):
    """Install new integrated skew trims, preserving existing sextupole expressions.

    The lattice inventory groups pieces belonging to the same physical
    magnet. A sextupole can have several pieces, so each group gets one knob
    for the total integrated skew-quadrupole strength, rather than one knob per
    piece. Each piece receives a fraction of that ksl[1] trim proportional to
    its length; summing over the group recovers the full trim. The contribution
    is outside on_nonlinear, so the skew trim remains active when k2 is off.
    """
    if groups is None:
        groups = sextupole_groups(line)
    knobs = [f'dk1sl_coupling_{names[0]}' for names in groups]
    switch = 'on_coupling_corr'
    assert all(knob not in line.vars for knob in knobs), 'Coupling correction knobs already exist'
    line[switch] = 1.
    for names, knob in zip(groups, knobs):
        line[knob] = 0.
        length = sum(line.get(name).length for name in names)
        for name in names:
            line.ref[name].ksl[1] += (line.ref[switch] * line.ref[knob]
                                      * line.get(name).length / length)

    line.metadata.setdefault('correction_knobs', {})['coupling'] = dict(
        knobs=knobs, magnet_groups=groups, units='m^-1')
    return knobs


def build_coupling_correction(line, reference, *, settings, observation_names, rng,
                              dispersion_measurement, tune_measurement, response=None):
    """Build the RDT and Dy correction with the shared dispersion and tune readouts."""
    measurement = CouplingMeasurement(
        line, rdt_noise_std=settings.rdt_noise_std, rng=rng,
        dispersion_measurement=dispersion_measurement, tune_measurement=tune_measurement)
    optimizer = build_coupling_corr_optimizer(
        line=line, reference=reference, measurement=measurement, settings=settings,
        observation_names=observation_names, response=response)
    return CouplingCorrection(line, optimizer=optimizer)


class CouplingCorrection(Correction):
    """Correct RDTs/Dy, optionally alternating with fixed-weight orbit cleanup."""

    rescale_tunes = False

    def correct(self, *, measured, max_iterations, gains, rescale_tunes, min_iterations=1, **kwargs):
        """Startup requires one attempt by default, even if the incoming reading meets the goal."""
        self.rescale_tunes = rescale_tunes
        result = super().correct(measured=measured, max_iterations=max_iterations, gains=gains,
                                 min_iterations=min_iterations, **kwargs)
        if result.report['status'] == 'failed' and not result.report['ready']:
            result.report['status'] = 'not_ready'
        return result

    def _direction(self, measured):
        if self.rescale_tunes:
            measured = rescale_coupling_measurement(measured, self.optimizer.reference_measurement)
        return super()._direction(measured)

    def _metrics(self, measured):
        metrics = self.optimizer.compute_metrics(measured)
        return dict(c_minus=metrics['c_minus'], dy_rms=metrics['dy_rms'],
            coupling_rms=metrics['coupling_rms'].tolist(),
            qx=float(measured.qx), qy=float(measured.qy), objective=self.objective(measured))

    def _validate(self, measured, metrics):
        super()._validate(measured, metrics)
        if not np.all(np.isfinite([measured.qx, measured.qy, measured.c_minus])):
            raise ValueError('Non-finite tunes or coupling')


class CouplingMeasurement(Measurement):
    """RDT readout; c_minus is currently the exact simulated observable.

    rdt_noise_std is the RMS magnitude of each complex RDT error; independent
    real and imaginary components each have standard deviation rdt_noise_std / sqrt(2).
    A future measured c_minus estimator belongs here, alongside the RDT errors.
    Dispersion and tunes are shared with the other correction stages.
    """

    def __init__(self, line, *, dispersion_measurement=None, tune_measurement=None,
                 rdt_noise_std=0., rng=None):
        super().__init__(line, rng=rng)
        self.rdt_noise_std = rdt_noise_std
        self.dispersion_measurement = dispersion_measurement or DispersionMeasurement(line)
        self.tune_measurement = tune_measurement or TuneMeasurement(line)

    @staticmethod
    def add_rdt_views(data):
        """Expose NumPy views so Table need not evaluate a complex expression per BPM."""
        columns = []
        for key in ('f1001', 'f1010'):
            data[key + '.real'] = data[key].real
            data[key + '.imag'] = data[key].imag
            columns.extend([key + '.real', key + '.imag'])
        return columns

    def _read(self, acquisition):
        data, columns = super()._read(acquisition)
        # Use the final arrays after readout effects, including any replacements.
        return data, columns + self.add_rdt_views(data)

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        dispersion = acquisition.get(self.dispersion_measurement)
        tunes = acquisition.get(self.tune_measurement)
        data = dict(name=twiss.name.copy(), f1001=twiss.f1001.copy(), f1010=twiss.f1010.copy(),
            c_minus=float(twiss.c_minus), dy=dispersion.dy.copy(), qx=tunes.qx, qy=tunes.qy,
            uncertainty=dict(f1001=0., f1010=0., c_minus=0., dy=dispersion.uncertainty['dy'],
                             qx=tunes.uncertainty['qx'], qy=tunes.uncertainty['qy']))
        return data, ['name', 'f1001', 'f1010', 'dy']

    def _apply_noise(self, data):
        for name in ('f1001', 'f1010'):
            if self.rdt_noise_std:
                noise = self.rng.normal(scale=self.rdt_noise_std / np.sqrt(2),
                                        size=(2, len(data[name])))
                data[name] += noise[0] + 1j * noise[1]
            data['uncertainty'][name] = self.rdt_noise_std


def build_coupling_targets(measurement, reference, observation_names, settings):
    """Match both complex RDTs and vertical dispersion at the BPMs."""
    rdt_weight = 1 / np.sqrt(len(observation_names))
    dy_weight = settings.dispersion_weight / np.sqrt(len(observation_names))
    targets = []
    for name in observation_names:
        for key in ('f1001', 'f1010'):
            for part in ('real', 'imag'):
                quantity = f'{key}.{part}'
                targets.append(measurement.target(quantity, at=name,
                    value=reference[quantity, name], tol=1e-15,
                    weight=rdt_weight, tag=f'{part}_{key}@{name}'))
        targets.append(measurement.target('dy', at=name,
            value=reference['dy', name], tol=1e-15,
            weight=dy_weight, tag=f'dy@{name}'))
    return targets


def build_coupling_vary(knobs, scales):
    """One integrated skew trim per physical sextupole, scaled at its midpoint."""
    return [xt.Vary(knob, step=1e-7, weight=scale)
            for knob, scale in zip(knobs, scales, strict=True)]


def coupling_response(optimizer, optics):
    """Select analytical rows and magnet columns in the declared fit order."""
    knobs = optimizer.measurement.line.metadata['correction_knobs']['coupling']['knobs']
    magnet_index = {name: i for i, name in enumerate(knobs)}
    columns = [magnet_index[v.name] for v in optimizer.vary]
    sources = {key: values[columns] for key, values in optics.items()}

    observations = []
    for target in optimizer.targets:
        if not isinstance(target.tar, tuple) or target.optimize_log:
            raise ValueError(f'Expected a linear coupling target at a BPM, got {target.tar}')
        observations.append(target.tar[1])
    observations = list(dict.fromkeys(observations))
    derivatives = skew_quadrupole_derivatives(optimizer.reference, sources, observations)
    rows = {(key, name): row for key, block in derivatives.items()
            for name, row in zip(observations, block, strict=True)}
    try:
        return np.vstack([rows[t.tar] for t in optimizer.targets])
    except KeyError as exc:
        raise ValueError(f'No analytical skew quadrupole response for {exc}') from exc


def build_coupling_corr_optimizer(line, reference, *, observation_names,
                                 settings=None, measurement=None, response=None, **twiss_kwargs):
    """Build on the clean machine, using explicit reference optics.

    response accepts a raw matrix or exported Xdeps response data, including SVD.
    Knob scales are still derived from the supplied reference.

    The global coordinator supplies clean optics and BPM names.
    CouplingCorrection owns the gain trials and rollback.
    """
    if settings is None:
        settings = copy(DEFAULT_COUPLING_CORR_SETTINGS)
    if measurement is None:
        measurement = CouplingMeasurement(line)
        measurement.twiss_kwargs.update(twiss_kwargs)
    measurement.reference_twiss = reference
    target_values = measurement.from_twiss(reference, ideal=True)
    targets = build_coupling_targets(measurement, target_values, observation_names, settings)

    circuits = line.metadata['correction_knobs']['coupling']
    optics = skew_quadrupole_optics(line, reference, circuits['magnet_groups'])
    vary = build_coupling_vary(circuits['knobs'], optics['scale'])
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        action_results={measurement: target_values},
        compute_metrics=compute_metrics, goal=goal,
        print_metrics=print_metrics,
        name='coupling and vertical dispersion', vary=vary, targets=targets)
    optimizer.measurement = measurement
    optimizer.reference_measurement = target_values
    optimizer.coupling_indices = reference.rows.indices[observation_names]
    optimizer.rcond = settings.rcond
    if response is None:
        response = coupling_response(optimizer, optics)
    optimizer.set_response(response)

    optimizer.c_minus_tol = settings.c_minus_tol
    optimizer.dy_rms_tol = settings.dispersion_rms_tol

    return optimizer


def compute_metrics(optimizer, tw):
    """RDT and vertical dispersion errors at BPMs, and global c_minus."""
    reference = optimizer.reference
    coupling_indices = optimizer.coupling_indices
    f1001 = tw['f1001'] - reference['f1001']
    f1010 = tw['f1010'] - reference['f1010']
    dy = tw.dy - reference.dy
    return dict(
        coupling_rms=np.array([np.sqrt(np.mean(np.abs(f1001[coupling_indices])**2)),
                               np.sqrt(np.mean(np.abs(f1010[coupling_indices])**2))]),
        c_minus=float(tw.c_minus),
        dy_rms=float(np.sqrt(np.mean(dy[coupling_indices]**2))),
    )


def goal(optimizer, tw, *, metrics=None):
    if metrics is None:
        metrics = optimizer.compute_metrics(tw)
    return bool(abs(metrics['c_minus']) < optimizer.c_minus_tol
                and metrics['dy_rms'] < optimizer.dy_rms_tol)


def print_metrics(optimizer, tw, *, log=print):
    m = optimizer.compute_metrics(tw)
    log('Coupling: RDT RMS', m['coupling_rms'], '|C-|', abs(m['c_minus']),
        'Dy RMS [mm]', 1e3 * m['dy_rms'])


def rescale_coupling_measurement(measured, reference):
    """Rescale only RDT errors for the fit. Keep the original reading for acceptance."""
    # Assigning a column on a shallow Table copy writes into the original array.
    scaled = dict(measured.items())
    for key, sign in (('f1001', -1), ('f1010', 1)):
        current = 1 - np.exp(2j * np.pi * (measured.qx + sign * measured.qy))
        nominal = 1 - np.exp(2j * np.pi * (reference.qx + sign * reference.qy))
        scaled[key] = reference[key] + (current / nominal) * (measured[key] - reference[key])
    CouplingMeasurement.add_rdt_views(scaled)
    return xt.Table(scaled, col_names=measured.cols.names)
