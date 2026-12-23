"""Commissioning path from a finite waist checkpoint to a joint skew fit."""
from copy import copy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import xtrack as xt

from corr_ip import IPSettings, Model
from correction_quality import require_finite
from ip_response_cache import fingerprint
from joint_ip_skew import (JointFitSettings, JointOrbitTuneFeedback, JointSkewEvaluation,
                           correct_skew)
from radiation_tools import save_json


def commissioning_ip_settings(*, joint=True):
    return IPSettings(waist_alpha_tolerance=.03, c_minus_tolerance=5e-4,
                      cached_restart=not joint, allow_measured_fallback=False)


def commissioning_joint_fit(settings):
    return JointFitSettings(
        check_after_tune=True, joint_repair=True, phase_margin=.03,
        dy_limit_m=settings.coupling.dispersion_rms_tol,
        bpm_rdt_limits=((0., .003, .003), (.003, .004, .004), (.006, .008, .008)))


def skew_preservation_settings(settings, incoming):
    """Freeze the skew guard at the measured waist, keeping the 101 targets intact."""
    alpha = incoming['max_ip_alpha']
    beta = incoming['max_ip_beta_relative_error']
    require_finite([alpha, beta], 'incoming waist')
    return replace(settings,
        waist_alpha_tolerance=max(settings.waist_alpha_tolerance, alpha) + .001,
        waist_beta_relative_tolerance=max(settings.waist_beta_relative_tolerance, beta) + .0001)


def load_radiating_checkpoint(path, clean):
    """Keep the taper, cycling and RF settings written by the preceding stage."""
    line = xt.load(path, with_progress=False)
    line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    line.configure_radiation(model='mean')
    return Model(line, clean.ref, clean.kw, clean.reference_dir)


def run_joint_skew(waist, output, clean, orbit, response, spec, settings, fit, report,
                   correction=None):
    """Apply the nominal response once, then check the serialized machine independently."""
    started = perf_counter()
    model = correction.model if correction is not None else load_radiating_checkpoint(waist, clean)
    baseline = model.twiss()
    feedback = JointOrbitTuneFeedback(model, baseline, orbit)
    guard = skew_preservation_settings(settings, model.metrics(baseline))
    ev = JointSkewEvaluation(model, feedback, guard, response['clean_off'], fit)
    if correction is not None:
        correction.joint_skew_correction = ev
    if ev.spec != spec:
        keys = sorted(k for k in set(spec) | set(ev.spec) if ev.spec.get(k) != spec.get(k))
        raise ValueError(f'Joint skew response metadata mismatch: {keys}')
    before = ev.metrics()
    values = np.array(model.line.get(ev.knobs), float)
    result = correct_skew(ev, response, report)
    u = result.pop('u')
    candidate = Path(output) / 'after_joint_skew.json.gz'
    model.line.to_json(candidate)
    save_json(output/'joint_skew_trims.json', {
        k: dict(before=float(a), after=float(b))
        for k, a, b in zip(ev.knobs, values, values + u*np.asarray(spec['scales']))})
    # The live evaluation and its optimizer stay bound to the commissioning line.
    ev = copy(ev)
    ev.model = load_radiating_checkpoint(candidate, clean)
    ev.last_twiss = ev.model.twiss()
    ev.last_off = ev.off_twiss(ev.last_twiss)
    ev.last_vector = ev.fit_vector(ev.blocks(ev.last_twiss, ev.last_off))
    ev.validate()
    # Restore the absolute reporting thresholds for the independent reload.
    ev.settings = settings
    failures = list(dict.fromkeys(result['failures'] + ev.acceptance()))
    errors = feedback.errors(ev.last_twiss)
    tunes = [ev.last_twiss.qx - baseline.qx, ev.last_twiss.qy - baseline.qy]
    if not np.isfinite([*errors.values(), *tunes]).all():
        raise ValueError('Nonfinite orbit or tunes after reload')
    if not all(x <= feedback.orbit_tolerance_m for x in errors.values()):
        failures.append('Reloaded orbit RMS exceeds 1 nm')
    if not all(abs(x) <= feedback.tune_tolerance for x in tunes):
        failures.append(f'Reloaded tune error exceeds {feedback.tune_tolerance:g}')
    result.update(before=before, metrics=ev.metrics(), target_met=not failures,
                  waist_preservation_limits=dict(max_ip_alpha=guard.waist_alpha_tolerance,
                      max_ip_beta_relative_error=guard.waist_beta_relative_tolerance),
                  acceptance_failures=failures, reload_checked=True,
                  reloaded_orbit_rms_m=errors, reloaded_tune_errors=tunes,
                  orbit_tolerance_m=feedback.orbit_tolerance_m, tune_tolerance=feedback.tune_tolerance,
                  response=fingerprint(spec),
                  elapsed_s=perf_counter()-started)
    return candidate, result
