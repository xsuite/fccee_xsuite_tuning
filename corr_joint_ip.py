"""Commissioning path from an accepted waist checkpoint to a joint skew fit."""
from pathlib import Path
from time import perf_counter

import numpy as np
import xtrack as xt

from corr_ip import IPSettings, Model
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
        bpm_rdt_limits=((0., .0028, .0028), (.003, .0042, .0039), (.006, .0081, .0067)))


def load_radiating_checkpoint(path, clean):
    """Keep the taper, cycling and RF settings written by the preceding stage."""
    line = xt.load(path, with_progress=False)
    line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    line.configure_radiation(model='mean')
    return Model(line, clean.ref, clean.kw, clean.reference_dir)


def run_joint_skew(waist, output, clean, orbit, response, spec, settings, fit, report):
    """Apply the nominal response once, then check the serialized machine independently."""
    started = perf_counter()
    model = load_radiating_checkpoint(waist, clean)
    baseline = model.twiss()
    feedback = JointOrbitTuneFeedback(model, baseline, orbit)
    ev = JointSkewEvaluation(model, feedback, settings, response['clean_off'], fit)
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
    ev.model = load_radiating_checkpoint(candidate, clean)
    ev.last_twiss = ev.model.twiss()
    ev.last_off = ev.off_twiss(ev.last_twiss)
    ev.last_vector = ev.fit_vector(ev.blocks(ev.last_twiss, ev.last_off))
    ev.validate()
    failures = list(dict.fromkeys(result['failures'] + ev.acceptance()))
    errors = feedback.errors(ev.last_twiss)
    tunes = [ev.last_twiss.qx - baseline.qx, ev.last_twiss.qy - baseline.qy]
    if not all(x <= feedback.orbit_tolerance_m for x in errors.values()):
        failures.append('Reloaded orbit RMS exceeds 1 nm')
    if not all(abs(x) <= feedback.tune_tolerance for x in tunes):
        failures.append(f'Reloaded tune error exceeds {feedback.tune_tolerance:g}')
    result.update(before=before, metrics=ev.metrics(), target_met=not failures,
                  acceptance_failures=failures, reload_checked=True,
                  reloaded_orbit_rms_m=errors, reloaded_tune_errors=tunes,
                  tune_tolerance=feedback.tune_tolerance, response=fingerprint(spec),
                  elapsed_s=perf_counter()-started)
    return candidate, result
