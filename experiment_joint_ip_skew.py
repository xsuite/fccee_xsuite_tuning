"""Replay the joint fit from saved waist checkpoints, outside commissioning."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == '__main__':
    os.environ.update(OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
        OMP_NUM_THREADS='1', MPLCONFIGDIR='/tmp/fccee-matplotlib',
        XSUITE_ALLOW_KERNEL_COMPILATION='0', XSUITE_FORCE_KERNEL_COMPILATION='0',
        XSUITE_CFFI_FORBID_COMPILE='1')

import xtrack as xt

from commissioning_settings import make_commissioning_settings
from corr_ip import Feedback, IPSettings, Model, nominal_model, orbit_response_data
from corr_chromatic_optics import report_json
from ip_joint_correction import JointEvaluation
import ip_response_cache as cache
from corr_chromatic_dy_and_coupling import (
    ChromaticDyAndCouplingSettings, ChromaticDyAndCouplingEvaluation, JointOrbitTuneFeedback,
    RetryTuneFeedback, fit_chromatic_dy_and_coupling, rdt_response)
from radiation_tools import save_json

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'experiments/minimal_reference'
OUTPUT = ROOT / 'experiments/joint_ip_phase_v1'
SEEDS = (132615, 132614, 132620, 132613, 132612)
IP = IPSettings(waist_alpha_tolerance=.03, c_minus_tolerance=5e-4,
                cached_restart=False, allow_measured_fallback=False)
# Separate complex BPM RMS bounds at each |delta|, shared by all seeds.
RDT_LIMITS = ((0., .0028, .0028), (.003, .0042, .0039), (.006, .0081, .0067))
FIT = ChromaticDyAndCouplingSettings(check_after_tune=True, joint_repair=True, bpm_rdt_limits=RDT_LIMITS,
                       phase_margin=.03,
                       dy_limit_m=make_commissioning_settings().coupling.dispersion_rms_tol)


def load_model(path, clean):
    line = xt.load(path, with_progress=False)
    line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    line.configure_radiation(model='mean')
    return Model(line, clean.ref, clean.kw, REF)


def run(seed, clean, orbit, ref, response, *, source=None, output=None):
    folder = (OUTPUT if output is None else output) / str(seed)
    folder.mkdir()
    if source is None:
        source = ROOT / f'experiments/commissioning_{seed}/ip_correction'
    waist = source / 'after_waist.json.gz'
    original = json.loads((source / 'progress.json').read_text())
    record = dict(seed=seed, source=str(waist), source_sha256=hashlib.sha256(waist.read_bytes()).hexdigest(),
        ip=asdict(IP), settings=asdict(FIT), response=cache.fingerprint(ref.spec),
        status='running', iterations=[], original_status=original['status'],
        original_skew_s=sum(r['elapsed_s'] for r in original['history'][1:]),
        original_after=original['after'])
    start = perf_counter()

    def save():
        record['elapsed_s'] = perf_counter() - start
        save_json(folder / 'progress.json', report_json(record))

    def report(row):
        record['iterations'].append(row)
        save()
        print(seed, row['iteration'], row['accepted_steps'], row['objective'], row['failures'],
              [round(r['dy_rms_m'] * 1e3, 2) for r in row['metrics']['off_momentum'].values()])

    save()
    try:
        model = load_model(waist, clean)
        fit_start = perf_counter()
        baseline = model.twiss()
        feedback = RetryTuneFeedback if FIT.retry_tunes else Feedback
        if FIT.check_after_tune:
            feedback = JointOrbitTuneFeedback
        tune_limit = feedback.tune_tolerance if FIT.check_after_tune else 1e-7
        record['tune_tolerance'] = tune_limit
        ev = ChromaticDyAndCouplingEvaluation(model, feedback(model, baseline, orbit), IP, ref.base_off, FIT)
        if ev.spec != ref.spec:
            raise ValueError('Joint response metadata mismatch')
        record['before'] = ev.metrics()
        save()
        outcome = fit_chromatic_dy_and_coupling(ev, response, report)
        record.update(fit=outcome, skew_s=perf_counter() - fit_start)
        candidate = folder / 'candidate.json.gz'
        model.line.to_json(candidate)
        check = load_model(candidate, clean)
        ev.model = check
        ev.last_twiss = check.twiss()
        ev.last_off = ev.off_twiss(ev.last_twiss)
        ev.last_vector = ev.fit_vector(ev.blocks(ev.last_twiss, ev.last_off))
        ev.validate()
        failures = ev.acceptance()
        reloaded_orbit = ev.feedback.errors(ev.last_twiss)
        reloaded_tunes = [ev.last_twiss.qx - baseline.qx, ev.last_twiss.qy - baseline.qy]
        record.update(reloaded_orbit_rms_m=reloaded_orbit, reloaded_tune_errors=reloaded_tunes)
        if not all(x <= 1e-9 for x in reloaded_orbit.values()):
            failures.append('Reloaded orbit RMS exceeds 1 nm')
        if not all(abs(x) <= tune_limit for x in reloaded_tunes):
            failures.append(f'Reloaded tune error exceeds {tune_limit:g}')
        record.update(status='incomplete' if failures or outcome['failures'] else 'completed',
                      after=ev.metrics(), failures=failures, reload_checked=True)
    except Exception as error:
        record.update(status='failed', error=repr(error))
        raise
    finally:
        save()
        print(seed, record['status'], round(record['elapsed_s'], 1))


def main():
    start = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    clean = nominal_model(REF, IP)
    orbit = orbit_response_data(REF)
    ref = JointEvaluation(clean, Feedback(clean, clean.ref, orbit), IP)
    path = REF / 'ip_responses' / cache.fingerprint(ref.spec) / f'{ref.stage}.npz'
    response = cache.load(path, ref.spec)
    if FIT.bpm_rdt_limits:
        response = rdt_response(response, ref.slices)
    save_json(OUTPUT/'setup.json', dict(seeds=SEEDS, cache=str(path), setup_s=perf_counter()-start))
    for seed in SEEDS:
        print('Starting', seed)
        run(seed, clean, orbit, ref, response)


if __name__ == '__main__':
    main()
