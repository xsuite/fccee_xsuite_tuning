"""Tune correction: targets, response, metrics, goals and reporting."""

from copy import copy
from functools import partial
from types import SimpleNamespace
import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction_with_orbit import CorrectionWithOrbit
from correction_knobs import install_correction_knob


DEFAULT_TUNE_CORR_SETTINGS = SimpleNamespace(
    tune_tol=1e-5,
)


def build_tune_corr_optimizer(line, reference, *, settings=None, **twiss_kwargs):
    """Build a correction optimizer with local targets, response and diagnostics."""
    if settings is None:
        settings = copy(DEFAULT_TUNE_CORR_SETTINGS)
    circuits = line.metadata['correction_knobs']['tunes']
    knobs = circuits['knobs']
    response = build_tune_response(
        reference, line=line, tune_knobs=knobs, **twiss_kwargs)
    targets = [
        xt.Target('qx', value=reference.qx,
                  tol=settings.tune_tol, tag='qx'),
        xt.Target('qy', value=reference.qy,
                  tol=settings.tune_tol, tag='qy')
    ]
    vary = []
    for knob in knobs:
        vary.append(xt.Vary(knob, step=1e-7))
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        method='4d', delta0=0., chrom=False, radiation_integrals=False,
        allow_twiss_failure=False,
        co_guess=dict(x=0, px=0, y=0, py=0, zeta=0, delta=0),
        **twiss_kwargs,
        compute_metrics=compute_metrics, goal=goal,
        print_metrics=print_metrics,
        name='tunes',
        nominal_knob_values=circuits['nominal_values'],
        vary=vary, targets=targets)
    optimizer.rcond = 0.
    optimizer.set_response(response)
    optimizer.tune_tol = settings.tune_tol
    optimizer.correction_direction = partial(correction_direction, optimizer)

    return optimizer


def correction_direction(optimizer, tw):
    """Return family-trim increments using the stored response, without tracking."""
    residual = optimizer.compute_metrics(tw)['tune_error']
    weights = np.array([target.weight for target in optimizer.targets])
    scales = np.array([vary.weight for vary in optimizer.vary])
    outputs = np.array([target.active for target in optimizer.targets])
    inputs = np.array([vary.active for vary in optimizer.vary])
    direction = np.zeros(len(optimizer.vary))
    direction[inputs] = -scales[inputs] * optimizer.response.svd.lstsq(
        (weights * residual)[outputs], rcond=optimizer.rcond)
    return direction


def install_tune_knobs(line, *, families=('kqf2', 'kqd1')):
    """Install new family trims initialized to zero and return their names.

    Keep family variables nominal; dependent magnets follow family.total,
    which includes the trims and survives loading new optics strengths.
    """
    knobs = [f'd{family}_tune' for family in families]
    switch = 'on_tune_corr'
    assert all(knob not in line.vars for knob in knobs), 'Tune correction knobs already exist'
    line[switch] = 1.
    for family, knob in zip(families, knobs):
        line[knob] = 0.
        install_correction_knob(line.env, family, line.ref[switch] * line.ref[knob])
    line.metadata.setdefault('correction_knobs', {})['tunes'] = dict(
        knobs=knobs, nominal_values=dict.fromkeys(knobs, 0.),
        family_knobs=list(families), units='m^-2')
    return knobs


def compute_metrics(optimizer, tw):
    reference = optimizer.reference
    tunes = np.array([tw.qx, tw.qy])
    return dict(tunes=tunes, tune_error=tunes - np.array([reference.qx, reference.qy]))


def tune_goal(tw, reference, *, tolerance):
    error = np.array([tw.qx - reference.qx, tw.qy - reference.qy])
    return bool(np.all(np.abs(error) < tolerance))


def goal(optimizer, tw):
    return tune_goal(tw, optimizer.reference, tolerance=optimizer.tune_tol)


def print_metrics(optimizer, tw, *, log=print):
    m = optimizer.compute_metrics(tw)
    log('Tunes:', m['tunes'], 'error', m['tune_error'])


def build_tune_response(tw, *, line, tune_knobs, **twiss_kwargs):
    """Numerical two-family tune response, with all probe settings restored."""
    baseline = np.array(line.get(tune_knobs))
    jac = np.empty((2, 2))
    try:
        for j in range(2):
            line[tune_knobs[j]] = baseline[j] + 1e-7
            probe = line.twiss4d(delta0=0., chrom=False, radiation_integrals=False,
                                 co_guess=tw.particle_on_co, **twiss_kwargs)
            jac[:, j] = (np.array([probe.qx, probe.qy]) - np.array([tw.qx, tw.qy])) / 1e-7
            line.set(tune_knobs, baseline)
    finally:
        line.set(tune_knobs, baseline)
    return jac


class TuneCorrection(CorrectionWithOrbit):
    """Correct the two tune families, optionally alternating with orbit cleanup."""

    def __init__(self, line, *, tune_optimizer, orbit_correction=None, log=print):
        super().__init__(line, optimizer=tune_optimizer, orbit_correction=orbit_correction, log=log)
        self.tune_optimizer = tune_optimizer

    def correct(self, *, twiss, max_iterations, gains, alternate_orbit=False,
                orbit_corrector_strength_weight=None):
        """Accept a strictly smaller squared tune error after optional orbit cleanup."""
        result = super().correct(measured=twiss, max_iterations=max_iterations, gains=gains,
            alternate_orbit=alternate_orbit, orbit_corrector_strength_weight=orbit_corrector_strength_weight)
        result.report['tune_target_met'] = result.report['target_met']
        return result

    def _metrics(self, measured):
        metrics = super()._metrics(measured)
        metrics['objective'] = float(np.sum(np.array(metrics['tune_error'])**2))
        return metrics
