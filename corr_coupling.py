"""Coupling and vertical dispersion: setup, metrics, goals and reporting."""

from copy import copy
from functools import partial
from types import SimpleNamespace
import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction_with_orbit import CorrectionWithOrbit
from beam_measurements import CouplingMeasurement
from machine_layout import sextupole_groups
from response_builders import skew_quadrupole_derivatives, skew_quadrupole_optics


DEFAULT_COUPLING_CORR_SETTINGS = SimpleNamespace(
    rcond=1e-6,
    c_minus_tol=0.0003,
    dispersion_rms_tol=0.001,
    dispersion_weight=1.,
)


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

    Supply workflow-defined settings and BPM observation_names. The workflow
    restores errors/trims after model preparation and owns
    all measurement, trial acceptance and rollback.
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
    optimizer.objective = partial(objective, optimizer)

    optimizer.c_minus_tol = settings.c_minus_tol
    optimizer.dy_rms_tol = settings.dispersion_rms_tol

    return optimizer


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


def objective(optimizer, tw):
    """Evaluate the active fit on the original reading, before tune rescaling."""
    residual = optimizer.weighted_residual(tw)
    return float(np.sum(residual**2))


def goal(optimizer, tw):
    m = optimizer.compute_metrics(tw)
    return bool(abs(m['c_minus']) < optimizer.c_minus_tol
                and m['dy_rms'] < optimizer.dy_rms_tol)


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


class CouplingCorrection(CorrectionWithOrbit):
    """Correct RDTs/Dy, optionally alternating with fixed-weight orbit cleanup."""

    def __init__(self, line, *, coupling_optimizer, orbit_correction=None, tune_correction=None):
        super().__init__(line, optimizer=coupling_optimizer, orbit_correction=orbit_correction,
                         tune_correction=tune_correction)
        self.coupling_optimizer = coupling_optimizer
        self.rescale_tunes = False

    def correct(self, *, measured, max_iterations, gains, rescale_tunes,
                alternate_orbit=False, orbit_corrector_strength_weight=None,
                orbit_only_if_needed=False,
                alternate_tunes=False, tune_gains=None, min_iterations=1,
                max_orbit_failures=None, max_consecutive_orbit_failures=None):
        """Use the optimizer's goal; startup requires one attempt by default."""
        self.rescale_tunes = rescale_tunes
        result = super().correct(measured=measured, max_iterations=max_iterations, gains=gains,
            alternate_orbit=alternate_orbit, orbit_corrector_strength_weight=orbit_corrector_strength_weight,
            orbit_only_if_needed=orbit_only_if_needed,
            alternate_tunes=alternate_tunes, tune_gains=tune_gains,
            min_iterations=min_iterations, max_orbit_failures=max_orbit_failures,
            max_consecutive_orbit_failures=max_consecutive_orbit_failures)
        result.initial_twiss = result.initial_measurement.twiss
        report = result.report
        report.update(ready_for_optics=report['ready'], coupling_target_met=report['target_met'])
        if report['status'] == 'failed' and not report['ready']:
            report['status'] = 'not_ready'
        return result

    def _direction(self, measured):
        if self.rescale_tunes:
            measured = rescale_coupling_measurement(measured, self.optimizer.reference_measurement)
        return self.optimizer.correction_direction(measured)

    def _metrics(self, measured):
        metrics = self.coupling_optimizer.compute_metrics(measured)
        return dict(c_minus=metrics['c_minus'], dy_rms=metrics['dy_rms'],
            coupling_rms=metrics['coupling_rms'].tolist(),
            qx=float(measured.qx), qy=float(measured.qy), objective=self.coupling_optimizer.objective(measured))

    def _validate(self, measured, metrics):
        super()._validate(measured, metrics)
        if not np.all(np.isfinite([measured.qx, measured.qy, measured.c_minus])):
            raise ValueError('Non-finite tunes or coupling')
