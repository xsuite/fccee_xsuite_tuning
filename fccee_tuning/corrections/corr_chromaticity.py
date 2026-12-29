"""Chromaticity correction using four sextupole family offsets."""

import numpy as np
import xtrack as xt

from fccee_tuning.corrections.correction_optimizer import CorrectionOptimizer
from fccee_tuning.corrections.correction import Correction
from fccee_tuning.corrections.measurement import Measurement
from fccee_tuning.machine.optics import correction_twiss
from fccee_tuning.machine.correction_knobs import install_correction_knob, nominal_family_probes


__all__ = ['install_chromaticity_knobs', 'build_chromaticity_correction']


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


def build_chromaticity_correction(line, reference_twiss, *, settings, response=None):
    """Build the Q-prime fit using the same momentum step for probes and readout."""
    measurement = ChromaticityMeasurement(line=line, delta_chrom=settings.delta_chrom)
    measurement.reference_twiss = reference_twiss
    with nominal_family_probes(line, 'chromaticity', response):
        # Target the nominal chromaticities in both planes.
        reference_reading = measurement.from_twiss(twiss=reference_twiss, ideal=True)
        targets = [measurement.target(key, value=reference_reading[key], tol=settings.chromaticity_tol, tag=key)
                   for key in ('dqx', 'dqy')]

        # Vary the sextupole family trims.
        knobs = line.metadata['correction_knobs']['chromaticity']['knobs']
        vary = [xt.Vary(knob, step=settings.response_step) for knob in knobs]

        # Build the optimizer and bind the saved or measured response.
        optimizer = CorrectionOptimizer(
            line=line, reference_twiss=reference_twiss, settings=settings,
            action_results={measurement: reference_reading},
            compute_metrics=compute_metrics, goal=goal, print_metrics=print_metrics,
            name='chromaticity',
            vary=vary, targets=targets)
        optimizer.reference_reading = reference_reading
        optimizer.ideal_chromaticities = np.array([reference_reading.dqx, reference_reading.dqy])
        optimizer.chromaticity_tol = settings.chromaticity_tol
        optimizer.rcond = settings.rcond

        if response is None:
            with measurement.ideal_probes():
                response = optimizer.build_response()
        optimizer.set_response(response)
    return Correction(line=line, measurement=measurement, optimizer=optimizer)


class ChromaticityMeasurement(Measurement):
    """Noise-free Q' readout, cached within the current machine acquisition.

    A supplied on-momentum Twiss seeds a chromatic Twiss on first access.
    Trials already computed with chrom=True reuse their chromaticities directly.
    """

    def __init__(self, line, *, delta_chrom=2e-4):
        super().__init__(line=line, delta_chrom=delta_chrom)
        self.twiss_kwargs['chrom'] = True

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        if not hasattr(twiss, 'dqx') or not hasattr(twiss, 'dqy'):
            twiss = correction_twiss(line=self.line, reference_twiss=self.reference_twiss,
                                     co_guess=twiss.particle_on_co, **self.twiss_kwargs)
        data = dict(name=np.array([], dtype=str), dqx=float(twiss.dqx), dqy=float(twiss.dqy),
                    uncertainty=dict(dqx=0., dqy=0.))
        return xt.Table(data, col_names=['name'])

    def _validate(self, reading):
        if not np.isfinite([reading.dqx, reading.dqy]).all():
            raise ValueError('Non-finite chromaticity measurement')


def compute_metrics(optimizer, reading, **fit_options):
    if 'dqx' not in reading or 'dqy' not in reading:
        return dict(chromaticities=None, chromaticity_error=None, objective=None)
    values = np.array([reading.dqx, reading.dqy])
    error = values - optimizer.ideal_chromaticities
    return dict(chromaticities=values, chromaticity_error=error,
                objective=optimizer.objective(reading, **fit_options))


def goal(optimizer, reading, *, metrics=None):
    if metrics is None:
        metrics = optimizer.compute_metrics(reading)
    error = metrics['chromaticity_error']
    return error is not None and bool(np.all(np.abs(error) < optimizer.chromaticity_tol))


def print_metrics(optimizer, reading, *, log=print):
    metrics = optimizer.compute_metrics(reading)
    if metrics['chromaticities'] is not None:
        log('Chromaticities:', metrics['chromaticities'], 'error', metrics['chromaticity_error'])
