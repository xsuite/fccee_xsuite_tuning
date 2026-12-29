"""Coupling and vertical dispersion: setup, metrics, goals and reporting."""

from types import SimpleNamespace
import numpy as np
import xtrack as xt

from fccee_tuning.corrections.correction_optimizer import CorrectionOptimizer
from fccee_tuning.corrections.correction import Correction
from fccee_tuning.corrections.measurement import DispersionMeasurement, Measurement
from fccee_tuning.corrections.corr_tune import TuneMeasurement
from fccee_tuning.machine.machine_layout import sextupole_groups
from fccee_tuning.responses.response_builders import skew_quadrupole_derivatives, skew_quadrupole_optics


__all__ = ['install_coupling_knobs', 'build_coupling_correction']


DEFAULT_COUPLING_CORR_SETTINGS = SimpleNamespace(
    rcond=1e-6,
    rescale_tunes=False,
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


def build_coupling_correction(line, reference_twiss, *, settings, observation_names, rng,
                              dispersion_measurement, tune_measurement, response=None):
    """Build the RDT and Dy correction with the shared dispersion and tune readouts."""

    # Measure the ideal reference without drawing coupling noise.
    measurement = CouplingMeasurement(
        line=line, rdt_noise_std=settings.rdt_noise_std, rng=rng,
        dispersion_measurement=dispersion_measurement, tune_measurement=tune_measurement)
    measurement.reference_twiss = reference_twiss
    reference_reading = measurement.from_twiss(twiss=reference_twiss, ideal=True)

    # Target both components of each resonance driving term and vertical dispersion.
    norm = np.sqrt(len(observation_names))
    observables = [
        ('f1001.real', 'real_f1001', 1.),
        ('f1001.imag', 'imag_f1001', 1.),
        ('f1010.real', 'real_f1010', 1.),
        ('f1010.imag', 'imag_f1010', 1.),
        ('dy', 'dy', settings.dispersion_weight),
    ]
    targets = [
        measurement.target(key, at=name, value=reference_reading[key, name],
                           weight=weight / norm, tol=1e-15, tag=f'{tag}@{name}')
        for name in observation_names
        for key, tag, weight in observables
    ]

    # Vary one integrated skew trim per sextupole, scaled at its midpoint.
    circuits = line.metadata['correction_knobs']['coupling']
    optics = skew_quadrupole_optics(line, reference_twiss, circuits['magnet_groups'])
    vary = [xt.Vary(knob, step=1e-7, weight=scale)
            for knob, scale in zip(circuits['knobs'], optics['scale'], strict=True)]

    # Build the optimizer and set the stopping tolerances.
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference_twiss, settings=settings,
        action_results={measurement: reference_reading},
        compute_metrics=compute_metrics, goal=goal,
        print_metrics=print_metrics,
        name='coupling and vertical dispersion', vary=vary, targets=targets)
    optimizer.reference_reading = reference_reading
    optimizer.coupling_indices = reference_twiss.rows.indices[observation_names]
    optimizer.rcond = settings.rcond
    optimizer.c_minus_tol = settings.c_minus_tol
    optimizer.dy_rms_tol = settings.dispersion_rms_tol

    # Use the saved response or calculate it in target and vary order.
    if response is None:
        response = coupling_response(optimizer, optics)
    optimizer.set_response(response)

    # Standalone correction attempts one direction. The combined loop can skip it.
    return Correction(line=line, measurement=measurement, optimizer=optimizer,
                      prepare_fit=prepare_fit, validate_reading=validate_reading,
                      min_iterations=1, baseline_failure_status='not_ready')


class CouplingMeasurement(Measurement):
    """RDT readout; c_minus is currently the exact simulated observable.

    rdt_noise_std is the RMS magnitude of each complex RDT error; independent
    real and imaginary components each have standard deviation rdt_noise_std / sqrt(2).
    A future measured c_minus estimator belongs here, alongside the RDT errors.
    Dispersion and tunes are shared with the other correction stages.
    """

    def __init__(self, line, *, dispersion_measurement=None, tune_measurement=None,
                 rdt_noise_std=0., rng=None):
        super().__init__(line=line, rng=rng)
        self.rdt_noise_std = rdt_noise_std
        self.dispersion_measurement = dispersion_measurement or DispersionMeasurement(line=line)
        self.tune_measurement = tune_measurement or TuneMeasurement(line=line)

    @staticmethod
    def add_rdt_views(data):
        """Expose NumPy views so Table need not evaluate a complex expression per BPM."""
        columns = []
        for key in ('f1001', 'f1010'):
            data[key + '.real'] = data[key].real
            data[key + '.imag'] = data[key].imag
            columns.extend([key + '.real', key + '.imag'])
        return columns

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        dispersion_reading = self.dispersion_measurement.read(acquisition=acquisition)
        tune_reading = self.tune_measurement.read(acquisition=acquisition)
        data = dict(name=twiss.name.copy(), f1001=twiss.f1001.copy(), f1010=twiss.f1010.copy(),
            c_minus=float(twiss.c_minus), dy=dispersion_reading.dy.copy(), qx=tune_reading.qx, qy=tune_reading.qy,
            uncertainty=dict(f1001=0., f1010=0., c_minus=0., dy=dispersion_reading.uncertainty['dy'],
                             qx=tune_reading.uncertainty['qx'], qy=tune_reading.uncertainty['qy']))
        # The hooks update the complex columns in place, so these views follow the noise.
        columns = ['name', 'f1001', 'f1010', 'dy'] + self.add_rdt_views(data)
        return xt.Table(data, col_names=columns)

    def _apply_noise(self, reading):
        for name in ('f1001', 'f1010'):
            if self.rdt_noise_std:
                noise = self.rng.normal(scale=self.rdt_noise_std / np.sqrt(2),
                                        size=(2, len(reading[name])))
                reading[name] += noise[0] + 1j * noise[1]
            reading.uncertainty[name] = self.rdt_noise_std


def coupling_response(optimizer, optics):
    """Select analytical rows and magnet columns in the declared fit order."""
    knobs = optimizer.line.metadata['correction_knobs']['coupling']['knobs']
    magnet_index = {name: i for i, name in enumerate(knobs)}
    columns = [magnet_index[v.name] for v in optimizer.vary]
    sources = {key: values[columns] for key, values in optics.items()}

    observations = []
    for target in optimizer.targets:
        if not isinstance(target.tar, tuple) or target.optimize_log:
            raise ValueError(f'Expected a linear coupling target at a BPM, got {target.tar}')
        observations.append(target.tar[1])
    observations = list(dict.fromkeys(observations))
    derivatives = skew_quadrupole_derivatives(optimizer.reference_twiss, sources, observations)
    rows = {(key, name): row for key, block in derivatives.items()
            for name, row in zip(observations, block, strict=True)}
    try:
        return np.vstack([rows[t.tar] for t in optimizer.targets])
    except KeyError as exc:
        raise ValueError(f'No analytical skew quadrupole response for {exc}') from exc


def compute_metrics(optimizer, reading, **fit_options):
    """Report physical errors, adding the fit score for a correction trial."""
    reference_twiss = optimizer.reference_twiss
    coupling_indices = optimizer.coupling_indices
    f1001 = reading['f1001'] - reference_twiss['f1001']
    f1010 = reading['f1010'] - reference_twiss['f1010']
    dy = reading.dy - reference_twiss.dy
    metrics = dict(
        coupling_rms=np.array([np.sqrt(np.mean(np.abs(f1001[coupling_indices])**2)),
                               np.sqrt(np.mean(np.abs(f1010[coupling_indices])**2))]),
        c_minus=float(reading.c_minus),
        dy_rms=float(np.sqrt(np.mean(dy[coupling_indices]**2))),
    )
    # The combined goal only needs diagnostics and can skip the Xdeps evaluation.
    if fit_options:
        metrics.update(qx=float(reading.qx), qy=float(reading.qy),
                       objective=optimizer.objective(reading, **fit_options))
    return metrics


def goal(optimizer, reading, *, metrics=None):
    if metrics is None:
        metrics = optimizer.compute_metrics(reading)
    return bool(abs(metrics['c_minus']) < optimizer.c_minus_tol
                and metrics['dy_rms'] < optimizer.dy_rms_tol)


def print_metrics(optimizer, reading, *, log=print):
    m = optimizer.compute_metrics(reading)
    log('Coupling: RDT RMS', m['coupling_rms'], '|C-|', abs(m['c_minus']),
        'Dy RMS [mm]', 1e3 * m['dy_rms'])


def validate_reading(reading):
    if not np.all(np.isfinite([reading.qx, reading.qy, reading.c_minus])):
        raise ValueError('Non-finite tunes or coupling')


def prepare_fit(optimizer, reading):
    """Rescale only RDT errors for the fit. Keep the original reading for acceptance."""
    if not optimizer.settings.rescale_tunes:
        return reading
    reference_reading = optimizer.reference_reading
    # Assigning a column on a shallow Table copy writes into the original array.
    scaled = dict(reading.items())
    for key, sign in (('f1001', -1), ('f1010', 1)):
        current = 1 - np.exp(2j * np.pi * (reading.qx + sign * reading.qy))
        nominal = 1 - np.exp(2j * np.pi * (reference_reading.qx + sign * reference_reading.qy))
        scaled[key] = reference_reading[key] + (current / nominal) * (reading[key] - reference_reading[key])
    CouplingMeasurement.add_rdt_views(scaled)
    return xt.Table(scaled, col_names=reading.cols.names)
