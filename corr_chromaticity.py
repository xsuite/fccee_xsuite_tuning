"""Chromaticity correction using four sextupole family offsets."""

from copy import copy
from types import SimpleNamespace

import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction import Correction
from measurement import Measurement
from commissioning_radiation import correction_twiss
from correction_knobs import install_correction_knob, nominal_family_probes


__all__ = ['install_chromaticity_knobs', 'build_chromaticity_correction', 'ChromaticityCorrection']


DEFAULT_CHROMATICITY_CORR_SETTINGS = SimpleNamespace(
    chromaticity_tol=0.1,
    response_step=1e-4,
    rcond=1e-8,
)

SEXTUPOLE_FAMILY_KNOBS = ('ksf1', 'ksf2', 'ksd1', 'ksd2')


def install_chromaticity_knobs(line, *, families=SEXTUPOLE_FAMILY_KNOBS):
    """Install new family trims initialized to zero and return their names.

    Keep family variables nominal; dependent sextupoles follow family.total,
    including the trims and their existing on_nonlinear scaling.
    """
    knobs = [f'd{family}_chromaticity' for family in families]
    switch = 'on_chromaticity_corr'
    assert all(knob not in line.vars for knob in knobs), 'Chromaticity correction knobs already exist'
    line[switch] = 1.
    for family, knob in zip(families, knobs):
        line[knob] = 0.
        install_correction_knob(line.env, family, line.ref[switch] * line.ref[knob])
    line.metadata.setdefault('correction_knobs', {})['chromaticity'] = dict(
        knobs=knobs, family_knobs=list(families), units='m^-3')
    return knobs


def build_chromaticity_correction(line, reference, *, settings, response=None):
    """Build the Q-prime fit using the same momentum step for probes and readout."""
    with nominal_family_probes(line, 'chromaticity', response):
        optimizer = build_chromaticity_corr_optimizer(
            line=line, reference=reference, settings=settings, response=response,
            delta_chrom=settings.delta_chrom)
    return ChromaticityCorrection(line, optimizer=optimizer)


class ChromaticityCorrection(Correction):
    """Backtrack direct sextupole trials; the caller rechecks other observables."""


class ChromaticityMeasurement(Measurement):
    """Noise-free Q' readout, cached within the current machine acquisition.

    A supplied on-momentum Twiss seeds a chromatic Twiss on first access.
    Trials already computed with chrom=True reuse their chromaticities directly.
    """

    def __init__(self, line, *, delta_chrom=2e-4):
        super().__init__(line, delta_chrom=delta_chrom)
        self.twiss_kwargs['chrom'] = True

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        if not hasattr(twiss, 'dqx') or not hasattr(twiss, 'dqy'):
            twiss = correction_twiss(self.line, reference=self.reference_twiss,
                                     co_guess=twiss.particle_on_co, **self.twiss_kwargs)
        data = dict(name=np.array([], dtype=str), dqx=float(twiss.dqx), dqy=float(twiss.dqy),
                    uncertainty=dict(dqx=0., dqy=0.))
        return xt.Table(data, col_names=['name'])

    def _validate(self, measured):
        if not np.isfinite([measured.dqx, measured.dqy]).all():
            raise ValueError('Non-finite chromaticity measurement')


def build_chromaticity_targets(measurement, reference, settings):
    return [measurement.target(key, value=reference[key], tol=settings.chromaticity_tol, tag=key)
            for key in ('dqx', 'dqy')]


def build_chromaticity_corr_optimizer(line, reference, *, settings=None, measurement=None,
                                      response=None, knobs=None, **twiss_kwargs):
    """Build a fixed family response and target the aligned machine's chromaticities.

    The shared reference includes chromaticities at nominal nonlinear strength.
    The caller chooses when to apply the correction. response accepts a raw
    matrix or exported Xdeps response data, including SVD, bypassing knob probes.
    """
    if settings is None:
        settings = copy(DEFAULT_CHROMATICITY_CORR_SETTINGS)
    if knobs is None:
        knobs = line.metadata['correction_knobs']['chromaticity']['knobs']
    measurement = measurement or ChromaticityMeasurement(
        line, delta_chrom=twiss_kwargs.get('delta_chrom', 2e-4))
    measurement.reference_twiss = reference
    target_values = measurement.from_twiss(reference, ideal=True)
    targets = build_chromaticity_targets(measurement, target_values, settings)
    vary = [xt.Vary(knob, step=settings.response_step) for knob in knobs]
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        action_results={measurement: target_values},
        compute_metrics=compute_metrics, goal=goal, print_metrics=print_metrics,
        name='chromaticity',
        vary=vary, targets=targets)
    optimizer.measurement = measurement
    optimizer.reference_measurement = target_values
    optimizer.ideal_chromaticities = np.array([target_values.dqx, target_values.dqy])
    optimizer.chromaticity_tol = settings.chromaticity_tol
    optimizer.rcond = settings.rcond
    if response is None:
        with measurement.ideal_probes(**twiss_kwargs):
            response = optimizer.build_response()
    optimizer.set_response(response)
    return optimizer


def compute_metrics(optimizer, tw, **fit_options):
    if 'dqx' not in tw or 'dqy' not in tw:
        return dict(chromaticities=None, chromaticity_error=None, objective=None)
    values = np.array([tw.dqx, tw.dqy])
    error = values - optimizer.ideal_chromaticities
    return dict(chromaticities=values, chromaticity_error=error,
                objective=optimizer.objective(tw, **fit_options))


def goal(optimizer, tw, *, metrics=None):
    if metrics is None:
        metrics = optimizer.compute_metrics(tw)
    error = metrics['chromaticity_error']
    return error is not None and bool(np.all(np.abs(error) < optimizer.chromaticity_tol))


def print_metrics(optimizer, tw, *, log=print):
    metrics = optimizer.compute_metrics(tw)
    if metrics['chromaticities'] is not None:
        log('Chromaticities:', metrics['chromaticities'], 'error', metrics['chromaticity_error'])
