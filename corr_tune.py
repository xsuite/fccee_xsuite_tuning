"""Tune correction: targets, response, metrics, goals and reporting."""

import logging
from time import perf_counter
from copy import copy
from itertools import product
from types import SimpleNamespace
import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction import Correction
from measurement import Measurement
from correction_knobs import install_correction_knob, nominal_family_probes
from commissioning_radiation import correction_twiss


__all__ = ['install_tune_knobs', 'build_tune_correction', 'TuneCorrection']


logger = logging.getLogger(__name__)


DEFAULT_TUNE_CORR_SETTINGS = SimpleNamespace(
    tune_tol=1e-5,
)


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


def build_tune_correction(line, reference, *, settings, measurement=None, response=None):
    """Build the tune fit from a prepared response or probe the nominal families."""
    if measurement is None:
        measurement = TuneMeasurement(line, reference=reference)
    with nominal_family_probes(line, 'tunes', response):
        optimizer = build_tune_corr_optimizer(
            line=line, reference=reference, settings=settings, measurement=measurement, response=response)
    return TuneCorrection(line, measurement=measurement, optimizer=optimizer)


class TuneCorrection(Correction):
    """Correct the two tune families, optionally alternating with orbit cleanup."""

    def find_stable_twiss(self, *, co_guess, tune_step=.05, require_stable=False):
        """Use current optics or scan; optionally raise if no stable point exists.

        With ``require_stable=True``, raise ValueError after an unsuccessful
        scan restores its input trims. Otherwise return a result with twiss=None.
        """
        started = perf_counter()
        logger.info('Finding full optics, scanning tune trims if needed.')
        try:
            twiss = correction_twiss(self.line, reference=self.measurement.reference_twiss,
                                     chrom=False, co_guess=co_guess)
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
        original = np.array(self.line.get(self.knobs))
        retained = original.copy()
        # Request physical tune offsets, preserving any other fitted readings.
        targets = [t for t in optimizer.targets if t.active]
        inputs = np.array([v.active for v in optimizer.vary])
        scales = np.array([v.weight for v in optimizer.vary])[inputs]
        best_twiss, best_distance = None, np.inf
        report = dict(status='failed', tune_step=tune_step, trials=[], selected=None)
        self._reset_iterations()
        self.report, self.measured = report, None
        self.retained_metrics = self.retained_objective = None
        self.orbit_tune_feedback = self._feedback_state = None
        self.accepted_knob_values = original
        try:
            for offset in product((0., -tune_step, tune_step), repeat=2):
                requested = dict(qx=offset[0], qy=offset[1])
                rhs = np.array([t.weight * requested.get(t.tag, 0.) for t in targets])
                delta = np.zeros(len(original))
                delta[inputs] = scales * optimizer.response.svd.lstsq(rhs, rcond=optimizer.rcond)
                self.line.set(self.knobs, original + delta)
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
                report['status'] = 'selected'
            else:
                report['status'] = 'no_stable_point'
        finally:
            self.line.set(self.knobs, retained)
        if best_twiss is not None:
            self.retain(best_measurement)
        return SimpleNamespace(twiss=best_twiss, report=report)


class TuneMeasurement(Measurement):
    def _extract(self, acquisition):
        twiss = acquisition.twiss
        data = dict(name=np.array([], dtype=str), qx=float(twiss.qx), qy=float(twiss.qy),
                    uncertainty=dict(qx=0., qy=0.))
        return xt.Table(data, col_names=['name'])


def build_tune_targets(measurement, reference, settings):
    return build_tune_preservation_targets(measurement, reference, settings)


def build_tune_preservation_targets(measurement, reference, settings):
    """IP feedback restores just the two tunes even if the global fit adds rows."""
    return [measurement.target(key, value=reference[key], tol=settings.tune_tol, tag=key)
            for key in ('qx', 'qy')]


def build_tune_corr_optimizer(line, reference, *, measurement, settings=None,
                              response=None, tune_knobs=None, tunes_only=False, **twiss_kwargs):
    """Build tune correction; response accepts a raw matrix or exported Xdeps data."""
    if settings is None:
        settings = copy(DEFAULT_TUNE_CORR_SETTINGS)
    if tune_knobs is None:
        tune_knobs = line.metadata['correction_knobs']['tunes']['knobs']
    measurement.reference_twiss = reference
    target_values = measurement.from_twiss(reference, ideal=True)
    builder = build_tune_preservation_targets if tunes_only else build_tune_targets
    targets = builder(measurement, target_values, settings)
    vary = [xt.Vary(knob, step=1e-7) for knob in tune_knobs]
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        action_results={measurement: target_values},
        compute_metrics=compute_metrics, goal=goal,
        print_metrics=print_metrics,
        name='tunes',
        vary=vary, targets=targets)
    optimizer.reference_measurement = target_values
    optimizer.rcond = 0.
    if response is None:
        with measurement.ideal_probes(**twiss_kwargs):
            response = optimizer.build_response()
    elif tunes_only and isinstance(response, dict):
        # Reuse the cached SVD for the usual layout. For an extended fit,
        # select the physical tune rows and installed families by name.
        layout = response['layout']
        rows, columns = layout['rows'], layout['columns']
        tunes = [target.tag for target in targets]
        if rows != tunes or columns != list(tune_knobs):
            if (any(rows.count(key) != 1 for key in tunes)
                    or any(columns.count(key) != 1 for key in tune_knobs)):
                raise ValueError('IP feedback requires qx, qy and each installed tune family exactly once')
            response = response['matrix'][np.ix_([rows.index(key) for key in tunes],
                                                 [columns.index(key) for key in tune_knobs])]
    optimizer.set_response(response)
    optimizer.tune_tol = settings.tune_tol

    return optimizer


def compute_metrics(optimizer, tw, **fit_options):
    reference = optimizer.reference
    tunes = np.array([tw.qx, tw.qy])
    return dict(tunes=tunes, tune_error=tunes - np.array([reference.qx, reference.qy]),
                objective=optimizer.objective(tw, **fit_options))


def tune_goal(tw, reference, *, tolerance, metrics=None):
    if metrics is None:
        error = np.array([tw.qx - reference.qx, tw.qy - reference.qy])
    else:
        error = metrics['tune_error']
    return bool(np.all(np.abs(error) < tolerance))


def goal(optimizer, tw, *, metrics=None):
    return tune_goal(tw, optimizer.reference, tolerance=optimizer.tune_tol, metrics=metrics)


def print_metrics(optimizer, tw, *, log=print):
    m = optimizer.compute_metrics(tw)
    log('Tunes:', m['tunes'], 'error', m['tune_error'])
