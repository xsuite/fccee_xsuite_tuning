"""Commissioning path from a finite waist checkpoint to a chromatic Dy and coupling fit."""
from copy import copy
from dataclasses import replace

import numpy as np

from corr_ip import IPSettings, Model
from commissioning_radiation import load_correction_line
from correction_quality import require_finite
from corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingSettings


def commissioning_ip_settings():
    return IPSettings(waist_alpha_tolerance=.03, c_minus_tolerance=5e-4)


def commissioning_joint_fit(settings):
    return ChromaticDyAndCouplingSettings(dy_limit_m=settings.coupling.dispersion_rms_tol)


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


def validate_skew_checkpoint(correction, candidate, clean, settings):
    """Check the saved skew machine without disturbing the retained optimizer or line."""
    feedback = correction.feedback
    baseline = feedback.base
    fit = correction.fit
    ev = copy(correction)
    ev.readback(load_radiating_checkpoint(candidate, clean))
    # Restore the absolute reporting thresholds for the independent reload.
    ev.settings = settings
    failures = list(dict.fromkeys(correction.result['failures'] + ev.acceptance()))
    errors = feedback.errors(ev.last_twiss)
    tunes = [ev.last_twiss.qx - baseline.qx, ev.last_twiss.qy - baseline.qy]
    if not np.isfinite([*errors.values(), *tunes]).all():
        raise ValueError('Nonfinite orbit or tunes after reload')
    if not all(x <= fit.feedback.orbit_tolerance_m for x in errors.values()):
        failures.append(f'Reloaded orbit RMS exceeds {fit.feedback.orbit_tolerance_m * 1e9:g} nm')
    if not all(abs(x) <= fit.feedback.tune_tolerance for x in tunes):
        failures.append(f'Reloaded tune error exceeds {fit.feedback.tune_tolerance:g}')
    return dict(metrics=ev.metrics(), target_met=not failures, acceptance_failures=failures,
                reload_checked=True, reloaded_orbit_rms_m=errors, reloaded_tune_errors=tunes,
                orbit_tolerance_m=fit.feedback.orbit_tolerance_m,
                tune_tolerance=fit.feedback.tune_tolerance)
