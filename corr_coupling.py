"""Coupling and vertical dispersion: setup, metrics, goals and reporting."""

from copy import copy
from functools import partial
from types import SimpleNamespace
import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction_with_orbit import CorrectionWithOrbit
from beam_measurements import CouplingMeasurement
from response_builders import skew_quadrupole_response


DEFAULT_COUPLING_CORR_SETTINGS = SimpleNamespace(
    rcond=1e-6,
    coupling_ip_weight=20.,
    coupling_rms_tol=0.003,
    coupling_ip_tol=0.002,
    c_minus_tol=0.0003,
    dispersion_rms_tol=0.001,
    dispersion_ip_tol=0.00002,
    intermediate_c_minus_tol=0.003,
    intermediate_coupling_rms_tol=0.03,
    intermediate_coupling_ip_tol=0.03,
    intermediate_dispersion_rms_tol=0.005,
    intermediate_dispersion_ip_tol=0.0001,
    dispersion_weight=1.,
    step_scale=0.5,
)


def build_coupling_corr_optimizer(line, reference, *, observation_names, ip_names=(),
                                 settings=None, measurement=None, response_matrix=None, **twiss_kwargs):
    """Build on the clean machine, using explicit reference optics.

    response_matrix optionally supplies raw derivatives in target/knob order.
    Knob scales are still derived from the supplied reference.

    For commissioning, supply script-defined settings and BPM-only
    observation_names, leaving ip_names empty. The workflow restores
    errors/trims after model preparation and owns
    all measurement, trial acceptance and rollback.
    """
    if settings is None:
        settings = copy(DEFAULT_COUPLING_CORR_SETTINGS)
    circuits = line.metadata['correction_knobs']['coupling']
    knobs = circuits['knobs']
    # Empty observations compute only knob scales when reusing a raw response.
    response, scales = skew_quadrupole_response(
        line, reference, circuits['magnet_groups'],
        observation_names if response_matrix is None else [])
    if response_matrix is None:
        # Analytical rows group by quantity; targets group by location.
        response = response.reshape(5, len(observation_names), len(knobs))
        response = response.transpose(1, 0, 2).reshape(5 * len(observation_names), len(knobs))
    else:
        response = response_matrix

    targets = []
    for name in observation_names:
        weight = 1 / np.sqrt(len(observation_names))
        if name in ip_names:
            weight *= settings.coupling_ip_weight
        target = xt.Target('f1001.real', at=name,
            value=reference['f1001', name].real, tol=1e-15,
            weight=weight, tag=f'real_f1001@{name}')
        targets.append(target)
        target = xt.Target('f1001.imag', at=name,
            value=reference['f1001', name].imag, tol=1e-15,
            weight=weight, tag=f'imag_f1001@{name}')
        targets.append(target)

        target = xt.Target('f1010.real', at=name,
            value=reference['f1010', name].real, tol=1e-15,
            weight=weight, tag=f'real_f1010@{name}')
        targets.append(target)
        target = xt.Target('f1010.imag', at=name,
            value=reference['f1010', name].imag, tol=1e-15,
            weight=weight, tag=f'imag_f1010@{name}')
        targets.append(target)

        weight = settings.dispersion_weight / np.sqrt(len(observation_names))
        if name in ip_names:
            weight *= (settings.coupling_ip_weight * settings.dispersion_rms_tol
                       / settings.dispersion_ip_tol)
        target = xt.Target('dy', at=name, value=reference['dy', name],
                           tol=1e-15, weight=weight, tag=f'dy@{name}')
        targets.append(target)

    vary = []
    for knob, scale in zip(knobs, scales):
        vary.append(xt.Vary(knob, step=1e-7, weight=scale))
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        method='4d', delta0=0., chrom=False, radiation_integrals=False,
        allow_twiss_failure=False,
        co_guess=dict(x=0, px=0, y=0, py=0, zeta=0, delta=0),
        **twiss_kwargs,
        compute_metrics=compute_metrics, goal=goal,
        print_metrics=print_metrics,
        name='coupling and vertical dispersion', vary=vary, targets=targets)
    optimizer.measurement = measurement or CouplingMeasurement(line)
    optimizer.coupling_indices = reference.rows.indices[observation_names]
    optimizer.ip_indices = reference.rows.indices[list(ip_names)]
    optimizer.rcond = settings.rcond
    optimizer.set_response(response)
    optimizer.correction_direction = partial(correction_direction, optimizer)
    optimizer.objective = partial(objective, optimizer)

    optimizer.step_scale = settings.step_scale
    optimizer.rdt_rms_tol = settings.intermediate_coupling_rms_tol
    optimizer.rdt_ip_tol = settings.intermediate_coupling_ip_tol
    optimizer.c_minus_tol = settings.intermediate_c_minus_tol
    optimizer.dy_rms_tol = settings.intermediate_dispersion_rms_tol
    optimizer.dy_ip_tol = settings.intermediate_dispersion_ip_tol

    return optimizer


def install_coupling_knobs(line):
    """Install new integrated skew trims, preserving existing sextupole expressions.

    The error metadata groups lattice elements belonging to the same physical
    magnet. A sextupole can have several pieces, so each group gets one knob
    for the total integrated skew-quadrupole strength, rather than one knob per
    piece. Each piece receives a fraction of that ksl[1] trim proportional to
    its length; summing over the group recovers the full trim. The contribution
    is outside on_nonlinear, so the skew trim remains active when k2 is off.
    """
    table = line.get_table()
    sextupoles = set(table.rows.match(element_type='Sextupole').env_name)
    groups = [record['names']
              for record in line.metadata['tuning_errors']['magnets'].values()
              if record['names'][0] in sextupoles]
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
    """RDT and vertical dispersion errors at BPMs/IPs, and global c_minus."""
    reference = optimizer.reference
    coupling_indices = optimizer.coupling_indices
    ip_indices = optimizer.ip_indices
    f1001 = tw['f1001'] - reference['f1001']
    f1010 = tw['f1010'] - reference['f1010']
    dy = tw.dy - reference.dy
    return dict(
        coupling_rms=np.array([np.sqrt(np.mean(np.abs(f1001[coupling_indices])**2)),
                               np.sqrt(np.mean(np.abs(f1010[coupling_indices])**2))]),
        coupling_ip=(max(np.max(np.abs(f1001[ip_indices])),
                         np.max(np.abs(f1010[ip_indices]))) if len(ip_indices) else np.nan),
        c_minus=float(tw.c_minus),
        dy_rms=float(np.sqrt(np.mean(dy[coupling_indices]**2))),
        dy_ip=float(np.max(np.abs(dy[ip_indices]))) if len(ip_indices) else np.nan,
    )


def objective(optimizer, tw):
    """Equal-observation RDT/Dy objective, without tune-dependent rescaling."""
    m = optimizer.compute_metrics(tw)
    return float(np.sum(m['coupling_rms']**2)
                 + optimizer.settings.dispersion_weight**2 * m['dy_rms']**2)


def correction_direction(optimizer, tw, *, rescale_tunes=False):
    """Return physical skew increments in vary order, without tracking or mutation.

    Use rescale_tunes=True for commissioning. Transform only the complex RDT
    residuals; reuse the weighted nominal response/SVD and its cutoff. The
    workflow applies gains and tests the unscaled objective after orbit cleanup.
    """
    residual = coupling_vector(tw, tw_ref=optimizer.reference,
        coupling_indices=optimizer.coupling_indices, rescale_tunes=rescale_tunes)
    # Match the builder's location-major target order.
    residual = residual.reshape(5, -1).T.ravel()
    weights = np.array([target.weight for target in optimizer.targets])
    scales = np.array([vary.weight for vary in optimizer.vary])
    outputs = np.array([target.active for target in optimizer.targets])
    inputs = np.array([vary.active for vary in optimizer.vary])
    direction = np.zeros(len(optimizer.vary))
    direction[inputs] = -scales[inputs] * optimizer.response.svd.lstsq(
        (weights * residual)[outputs], rcond=optimizer.rcond)
    return direction


def goal(optimizer, tw):
    m = optimizer.compute_metrics(tw)
    return bool(np.all(m['coupling_rms'] < optimizer.rdt_rms_tol)
                and (optimizer.rdt_ip_tol == np.inf or m['coupling_ip'] < optimizer.rdt_ip_tol)
                and abs(m['c_minus']) < optimizer.c_minus_tol
                and m['dy_rms'] < optimizer.dy_rms_tol
                and (optimizer.dy_ip_tol == np.inf or m['dy_ip'] < optimizer.dy_ip_tol))


def print_metrics(optimizer, tw, *, log=print):
    m = optimizer.compute_metrics(tw)
    if not len(optimizer.ip_indices):
        log('Coupling: RDT RMS', m['coupling_rms'], '|C-|', abs(m['c_minus']),
            'Dy RMS [mm]', 1e3 * m['dy_rms'])
        return
    log('Coupling: RDT RMS/IP', m['coupling_rms'], m['coupling_ip'],
        '|C-|', abs(m['c_minus']), 'Dy RMS/IP [mm]',
        1e3 * m['dy_rms'], 1e3 * m['dy_ip'])


def coupling_vector(tw, *, tw_ref, coupling_indices, rescale_tunes=False):
    """Quantity-major residuals, optionally rescaled by resonance denominators."""
    parts = []
    for key, sign in (('f1001', -1), ('f1010', 1)):
        residual = (tw[key] - tw_ref[key])[coupling_indices]
        if rescale_tunes:
            current = 1 - np.exp(2j * np.pi * (tw.qx + sign * tw.qy))
            nominal = 1 - np.exp(2j * np.pi * (tw_ref.qx + sign * tw_ref.qy))
            residual = current / nominal * residual
        parts.extend([residual.real, residual.imag])
    parts.append(dispersion_errors(tw, tw_ref=tw_ref, coupling_indices=coupling_indices))
    return np.concatenate(parts)


def dispersion_errors(tw, *, tw_ref, coupling_indices):
    # The supplied readout owns measurement effects; the reference stays ideal.
    return (tw.dy - tw_ref.dy)[coupling_indices]


class CouplingCorrection(CorrectionWithOrbit):
    """Correct RDTs/Dy, optionally alternating with fixed-weight orbit cleanup."""

    def __init__(self, line, *, coupling_optimizer, orbit_correction=None, tune_correction=None):
        super().__init__(line, optimizer=coupling_optimizer, orbit_correction=orbit_correction,
                         tune_correction=tune_correction)
        self.coupling_optimizer = coupling_optimizer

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
        return self.coupling_optimizer.correction_direction(measured, rescale_tunes=self.rescale_tunes)

    def _metrics(self, measured):
        metrics = self.coupling_optimizer.compute_metrics(measured)
        return dict(c_minus=metrics['c_minus'], dy_rms=metrics['dy_rms'],
            coupling_rms=metrics['coupling_rms'].tolist(),
            qx=float(measured.qx), qy=float(measured.qy), objective=self.coupling_optimizer.objective(measured))

    def _validate(self, measured):
        super()._validate(measured)
        if not np.all(np.isfinite([measured.qx, measured.qy, measured.c_minus])):
            raise ValueError('Non-finite tunes or coupling')
