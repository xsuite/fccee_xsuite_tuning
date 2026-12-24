"""Commissioning path from a finite waist checkpoint to a chromatic Dy and coupling fit."""
from copy import copy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from corr_ip import IPOrbitTuneFeedback, IPSettings, Model
from commissioning_radiation import load_correction_line
from correction_quality import require_finite
from ip_correction_steps import trim_report
from ip_response_cache import fingerprint
from corr_chromatic_dy_and_coupling import (
    ChromaticDyAndCouplingSettings, ChromaticDyAndCouplingCorrection,
    fit_chromatic_dy_and_coupling)
from radiation_tools import save_json


def commissioning_ip_settings():
    return IPSettings(waist_alpha_tolerance=.03, c_minus_tolerance=5e-4,
                      allow_measured_fallback=False)


def commissioning_joint_fit(settings):
    return ChromaticDyAndCouplingSettings(
        joint_repair=True, phase_margin=.03,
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
    line = load_correction_line(path, clean.reference_dir, start=clean.ref.name[0])
    return Model(line, clean.ref, clean.kw, clean.reference_dir)


def run_chromatic_dy_and_coupling(waist, output, clean, orbit, response, spec, settings,
                                  fit, report, correction=None):
    """Apply the nominal response once, then check the serialized machine independently."""
    started = perf_counter()
    model = correction.model if correction is not None else load_radiating_checkpoint(waist, clean)
    baseline = model.twiss()
    feedback = IPOrbitTuneFeedback(model, baseline, orbit, settings=fit.feedback)
    guard = skew_preservation_settings(settings, model.metrics(baseline))
    ev = ChromaticDyAndCouplingCorrection(model, feedback, guard, response['clean_off'], fit)
    if correction is not None:
        correction.chromatic_dy_and_coupling_correction = ev
    if ev.spec != spec:
        keys = sorted(k for k in set(spec) | set(ev.spec) if ev.spec.get(k) != spec.get(k))
        raise ValueError(f'Chromatic Dy and coupling response metadata mismatch: {keys}')
    before = ev.metrics()
    values = np.array(model.line.get(ev.knobs), float)
    result = fit_chromatic_dy_and_coupling(ev, response, report)
    result.pop('u')
    candidate = Path(output) / 'after_joint_skew.json.gz'
    model.line.to_json(candidate)
    save_json(output/'joint_skew_trims.json', trim_report(model.line, ev.knobs, values))
    # The live evaluation and its optimizer stay bound to the commissioning line.
    ev = copy(ev)
    ev.readback(load_radiating_checkpoint(candidate, clean))
    # Restore the absolute reporting thresholds for the independent reload.
    ev.settings = settings
    failures = list(dict.fromkeys(result['failures'] + ev.acceptance()))
    errors = feedback.errors(ev.last_twiss)
    tunes = [ev.last_twiss.qx - baseline.qx, ev.last_twiss.qy - baseline.qy]
    if not np.isfinite([*errors.values(), *tunes]).all():
        raise ValueError('Nonfinite orbit or tunes after reload')
    if not all(x <= fit.feedback.orbit_tolerance_m for x in errors.values()):
        failures.append(f'Reloaded orbit RMS exceeds {fit.feedback.orbit_tolerance_m * 1e9:g} nm')
    if not all(abs(x) <= fit.feedback.tune_tolerance for x in tunes):
        failures.append(f'Reloaded tune error exceeds {fit.feedback.tune_tolerance:g}')
    result.update(before=before, metrics=ev.metrics(), target_met=not failures,
                  waist_preservation_limits=dict(max_ip_alpha=guard.waist_alpha_tolerance,
                      max_ip_beta_relative_error=guard.waist_beta_relative_tolerance),
                  acceptance_failures=failures, reload_checked=True,
                  reloaded_orbit_rms_m=errors, reloaded_tune_errors=tunes,
                  orbit_tolerance_m=fit.feedback.orbit_tolerance_m, tune_tolerance=fit.feedback.tune_tolerance,
                  response=fingerprint(spec),
                  elapsed_s=perf_counter()-started)
    return candidate, result
