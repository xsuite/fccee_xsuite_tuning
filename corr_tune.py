"""Tune correction: targets, response, metrics, goals and reporting."""

import logging
from time import perf_counter
from copy import copy
from functools import partial
from itertools import product
from types import SimpleNamespace
import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction_with_orbit import CorrectionWithOrbit
from beam_measurements import TuneMeasurement
from correction_knobs import install_correction_knob


logger = logging.getLogger(__name__)


DEFAULT_TUNE_CORR_SETTINGS = SimpleNamespace(
    tune_tol=1e-5,
)


def build_tune_corr_optimizer(line, reference, *, settings=None, measurement=None, response_matrix=None, **twiss_kwargs):
    """Build tune correction; response_matrix optionally bypasses knob probes."""
    if settings is None:
        settings = copy(DEFAULT_TUNE_CORR_SETTINGS)
    circuits = line.metadata['correction_knobs']['tunes']
    knobs = circuits['knobs']
    response = response_matrix
    if response is None:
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
    optimizer.measurement = measurement or TuneMeasurement(line)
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

    def __init__(self, line, *, tune_optimizer, orbit_correction=None):
        super().__init__(line, optimizer=tune_optimizer, orbit_correction=orbit_correction)
        self.tune_optimizer = tune_optimizer

    def correct(self, *, measured, max_iterations, gains, alternate_orbit=False,
                orbit_corrector_strength_weight=None, max_orbit_failures=None,
                max_consecutive_orbit_failures=None):
        """Accept a strictly smaller squared tune error after optional orbit cleanup."""
        result = super().correct(measured=measured, max_iterations=max_iterations, gains=gains,
            alternate_orbit=alternate_orbit, orbit_corrector_strength_weight=orbit_corrector_strength_weight,
            max_orbit_failures=max_orbit_failures,
            max_consecutive_orbit_failures=max_consecutive_orbit_failures)
        result.report['tune_target_met'] = result.report['target_met']
        return result

    def find_stable_twiss(self, *, co_guess, tune_step=.05, require_stable=False):
        """Use current optics or scan; optionally raise if no stable point exists.

        With ``require_stable=True``, raise ValueError after an unsuccessful
        scan restores its input trims. Otherwise return a result with twiss=None.
        """
        started = perf_counter()
        logger.info('Finding full optics, scanning tune trims if needed.')
        try:
            twiss = self.line.twiss4d(chrom=False, co_guess=co_guess)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
            logger.info(f'Initial full Twiss failed: {error}. Scanning tune trims.')
            result = self.scan(co_guess=co_guess, tune_step=tune_step)
            result.report['initial_error'] = str(error)
        else:
            result = SimpleNamespace(twiss=twiss, report=dict(status='already_stable',
                qx=float(twiss.qx), qy=float(twiss.qy)))
        result.report['seconds'] = perf_counter() - started
        logger.info('Full optics search: %s in %.1f s.', result.report['status'], result.report['seconds'])
        if require_stable and result.twiss is None:
            raise ValueError('No stable full Twiss found in the tune scan')
        return result

    def scan(self, *, co_guess, tune_step=.05):
        """Try nine tune offsets; retain the successful Twiss closest to nominal.

        Offsets in each plane are zero and +/- tune_step, converted to family
        trims with the prepared response. Every point starts from the original
        trims and orbit guess. No orbit correction is performed during the scan.
        If all points fail, return twiss=None and restore the original trims.
        Interruption or an unexpected exception also restores the original state.
        """
        optimizer = self.optimizer
        original = np.array(self.line.get(self.correction_knobs))
        retained = original.copy()
        weights = np.array([target.weight for target in optimizer.targets])
        scales = np.array([vary.weight for vary in optimizer.vary])
        best_twiss, best_distance = None, np.inf
        report = dict(status='failed', tune_step=tune_step, trials=[], selected=None)
        self.report, self.measured = report, None
        try:
            for offset in product((0., -tune_step, tune_step), repeat=2):
                delta = scales * optimizer.response.svd.lstsq(
                    weights * np.array(offset), rcond=optimizer.rcond)
                self.line.set(self.correction_knobs, original + delta)
                trial = dict(tune_offset=list(offset), trim_change=delta.tolist(), success=False)
                try:
                    candidate_measurement = self.measurement.run(co_guess=co_guess)
                    error = optimizer.compute_metrics(candidate_measurement)['tune_error']
                    distance = float(np.sum(np.asarray(error)**2))
                    trial.update(success=True, tunes=[float(candidate_measurement.qx),
                        float(candidate_measurement.qy)], tune_distance_squared=distance)
                    if distance < best_distance:
                        best_twiss, best_distance = candidate_measurement.twiss, distance
                        best_measurement = candidate_measurement
                        best_values = original + delta
                        report['selected'] = len(report['trials'])
                except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
                    trial['error'] = str(error)
                report['trials'].append(trial)
                logger.debug('Tune scan %s: %s', offset, trial.get('tunes', trial.get('error')))
            if best_twiss is not None:
                retained = best_values
                self.measured = best_measurement
                report['status'] = 'selected'
            else:
                report['status'] = 'no_stable_point'
        finally:
            self.line.set(self.correction_knobs, retained)
            self.accepted_knob_values = np.array(self.line.get(self.knob_names))
        return SimpleNamespace(twiss=best_twiss, report=report)

    def _metrics(self, measured):
        metrics = super()._metrics(measured)
        metrics['objective'] = float(np.sum(np.array(metrics['tune_error'])**2))
        return metrics
