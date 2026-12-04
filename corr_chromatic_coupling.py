"""Global chromatic coupling using direct measurements and arc skew sextupoles."""

import logging
from functools import partial
from time import perf_counter

import numpy as np
import xtrack as xt

from beam_measurements import ChromaticCouplingMeasurement
from correction_optimizer import CorrectionOptimizer
from correction_with_orbit import CorrectionWithOrbit


logger = logging.getLogger(__name__)


def install_chromatic_coupling_knobs(line):
    """Add one integrated skew-sextupole trim per arc to the existing SSXT magnets.

    Each magnet receives the same k2s*L in its arc. Preserve normal strengths,
    alignment/field errors and skew-quadrupole trims. The nonlinear master and
    a dedicated correction switch multiply the new contribution.
    """
    records = line.metadata['tuning_errors']['magnets'].values()
    groups = [[name for record in records if record['arc_index'] == arc
               for name in record['names'] if name.startswith('ssxt.')]
              for arc in range(8)]
    knobs = [f'dk2sl_chromatic_coupling_arc_{arc+1}' for arc in range(8)]
    assert all(groups), 'Expected SSXT magnets in each of the eight arcs'
    assert all(knob not in line.vars for knob in knobs), 'Chromatic coupling knobs already exist'
    switch = 'on_chromatic_coupling_corr'
    line[switch] = 1.
    for names, knob in zip(groups, knobs):
        line[knob] = 0.
        for name in names:
            line.ref[name].k2s += (line.ref[switch] * line.ref['on_nonlinear']
                                   * line.ref[knob] / line.get(name).length)
    circuits = line.metadata['correction_knobs']
    circuits['chromatic_coupling'] = dict(knobs=knobs, magnet_groups=groups, units='m^-2')
    circuits['switches']['chromatic_coupling'] = switch
    return knobs


def build_chromatic_coupling_response(line, reference, *, measurement, knobs, step):
    """Central differences on the corrected machine, without inner refinement.

    Return complex responses for both g-minus and g-plus. Every probe uses the
    input closed orbit as its search seed and restores the circuit on exit.
    """
    baseline = np.array(line.get(knobs))
    response = np.empty((2, len(knobs)), dtype=complex)
    try:
        for column, knob in enumerate(knobs):
            line[knob] = baseline[column] + step
            plus = measurement.from_twiss(reference)
            line[knob] = baseline[column] - step
            minus = measurement.from_twiss(reference)
            response[:, column] = np.array([plus.g_minus - minus.g_minus,
                                            plus.g_plus - minus.g_plus]) / (2*step)
            line[knob] = baseline[column]
    finally:
        line.set(knobs, baseline)
    return response


def build_chromatic_coupling_corr_optimizer(line, reference, *, settings, measurement):
    """Build and check the corrected-machine response; factorize g-minus only."""
    started = perf_counter()
    knobs = line.metadata['correction_knobs']['chromatic_coupling']['knobs']

    # Compare momentum steps without changing the configured measurement.
    momentum_checks = []
    for scale in (.5, 1., 2.):
        probe_measurement = ChromaticCouplingMeasurement(line,
            observation_name=measurement.observation_name, delta_step=scale*measurement.delta_step,
            **measurement.twiss_kwargs)
        measured = probe_measurement.from_twiss(reference)
        momentum_checks.append(dict(delta_step=probe_measurement.delta_step,
                                    **compute_metrics(None, measured)))
    for check in momentum_checks:
        difference = np.array(check['g_minus']) - momentum_checks[1]['g_minus']
        check['g_minus_difference'] = difference.tolist()
        check['g_plus_difference'] = (np.array(check['g_plus']) - momentum_checks[1]['g_plus']).tolist()
        logger.info('Chromatic coupling h=%g: g-=%s, difference=%s; g+=%s, difference=%s',
                    check['delta_step'], check['g_minus'], difference,
                    check['g_plus'], check['g_plus_difference'])

    # Probe both step sizes, retaining the response at the configured step.
    response = build_chromatic_coupling_response(line, reference, measurement=measurement,
        knobs=knobs, step=settings.response_step)
    half_response = build_chromatic_coupling_response(line, reference, measurement=measurement,
        knobs=knobs, step=settings.response_step/2)
    column_differences = np.abs(half_response - response)
    logger.info('Chromatic coupling response step comparison |delta R| (g-, g+): %s', column_differences)

    measured = measurement.from_twiss(reference)
    optimizer = CorrectionOptimizer(line=line, reference_twiss=reference, settings=settings,
        action_results={measurement: measured}, compute_metrics=compute_metrics, goal=goal,
        name='chromatic coupling',
        vary=[xt.Vary(knob, step=settings.response_step, weight=1.) for knob in knobs],
        targets=[measurement.target(lambda measured: measured.g_minus.real,
                    value=0., tol=1e-15, weight=1., tag='g_minus_real'),
                 measurement.target(lambda measured: measured.g_minus.imag,
                    value=0., tol=1e-15, weight=1., tag='g_minus_imag')])
    optimizer.measurement = measurement
    optimizer.g_minus_tol = settings.g_minus_tol
    optimizer.rcond = settings.rcond
    optimizer.set_response(np.array([response[0].real, response[0].imag]))
    optimizer.correction_direction = partial(correction_direction, optimizer)
    singular_values = optimizer.response.svd.s
    if np.count_nonzero(singular_values > settings.rcond*singular_values[0]) != 2:
        raise ValueError('Chromatic coupling response must have rank two')
    optimizer.preparation_report = dict(momentum_checks=momentum_checks,
        response_step=settings.response_step, response_real=response.real.tolist(),
        response_imag=response.imag.tolist(), half_response_real=half_response.real.tolist(),
        half_response_imag=half_response.imag.tolist(), column_differences=column_differences.tolist(),
        singular_values=singular_values.tolist(), seconds=perf_counter()-started)
    return optimizer


def compute_metrics(optimizer, measured):
    return dict(g_minus=[measured.g_minus.real, measured.g_minus.imag],
                g_plus=[measured.g_plus.real, measured.g_plus.imag],
                g_minus_abs=float(abs(measured.g_minus)), g_plus_abs=float(abs(measured.g_plus)),
                objective=float(abs(measured.g_minus)))


def goal(optimizer, measured):
    return bool(abs(measured.g_minus) < optimizer.g_minus_tol)


def correction_direction(optimizer, measured):
    residual = np.array([measured.g_minus.real, measured.g_minus.imag])
    return -optimizer.response.svd.lstsq(residual, rcond=optimizer.rcond)


class ChromaticCouplingCorrection(CorrectionWithOrbit):
    """Accept direct improvements in |g-minus|, without correcting other controls.

    Disabled by default in the combined loop. The first correct() call builds
    the response on its input machine; later calls reuse it. Ordinary correction
    belongs to the next outer iteration, not to these skew-sextupole trials.
    """

    def __init__(self, line, *, settings):
        self.line = line
        self.settings = settings
        self.enabled = False
        self.optimizer = None
        self.measurement = ChromaticCouplingMeasurement(line,
            observation_name=settings.observation_name, delta_step=settings.delta_step)
        self.knob_names = line.metadata['correction_knobs']['chromatic_coupling']['knobs']

    def correct(self, *, measured, max_iterations, gains):
        if self.optimizer is None:
            optimizer = build_chromatic_coupling_corr_optimizer(self.line, measured.twiss,
                settings=self.settings, measurement=self.measurement)
            super().__init__(self.line, optimizer=optimizer)
        return super().correct(measured=measured, max_iterations=max_iterations, gains=gains)

    def goal(self, measured):
        # Before the first correction, use the configured initial tolerance.
        return goal(self.optimizer if self.optimizer is not None else self.settings, measured)

    def _accept(self, before, after):
        return dict(accepted=bool(after['objective']
            < (1-self.settings.relative_improvement)*before['objective']))
