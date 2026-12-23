"""Test cached chromatic optics directly after the chromatic Dy and coupling fit, preserving taper.

Only the normal quadrupoles and inner orbit/tune correctors may move. Keep the
input if a reloaded candidate needs IP restoration or fails any final guard.
"""
from dataclasses import asdict
import json
import os
from time import perf_counter
import traceback

if __name__ == '__main__':
    os.environ.update(OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
        OMP_NUM_THREADS='1', MPLCONFIGDIR='/tmp/fccee-matplotlib',
        XSUITE_ALLOW_KERNEL_COMPILATION='0', XSUITE_FORCE_KERNEL_COMPILATION='0',
        XSUITE_CFFI_FORBID_COMPILE='1')

import numpy as np

import corr_chromatic_optics as normal
import experiment_joint_ip_skew as skew
from experiment_joint_ip_holdout import digest, read
from corr_chromatic_dy_and_coupling import JointOrbitTuneFeedback
from corr_chromatic_optics import ChromaticOpticsEvaluation, joint_failures, validation
from radiation_tools import save_json

ROOT = skew.ROOT / 'experiments'
OUTPUT = ROOT / 'joint_normal_v1'
# Dispersion outlier, bounded recovery, control, and a large-response-error case.
SOURCES = {132607: 'joint_ip_phase_holdout_v1', 132618: 'joint_ip_bounded_v1',
           132616: 'joint_ip_phase_holdout_v1', 132613: 'joint_ip_phase_v1'}
SETTINGS = normal.ChromaticOpticsSettings()


def run(seed, source, folder, prepared, orbit):
    clean, spec, response, cache = prepared
    previous = read(source / 'progress.json')
    if previous['status'] != 'completed' or not previous['reload_checked']:
        raise ValueError('Requires a verified joint input')
    if (previous['seed'] != seed or previous['ip'] != json.loads(json.dumps(asdict(skew.IP)))
            or previous['settings'] != json.loads(json.dumps(asdict(skew.FIT)))):
        raise ValueError('Incompatible joint input')
    machine = source / 'candidate.json.gz'
    folder.mkdir()
    started = perf_counter()
    record = dict(seed=seed, input=str(machine), input_sha256=digest(machine), output=str(machine),
                  cache=str(cache), status='running', retained_input=True, iterations=[])

    def save(**data):
        record.update(data, elapsed_s=perf_counter()-started)
        save_json(folder / 'progress.json', normal.report_json(record))

    def report(row):
        record['iterations'].append(row)
        print(seed, row['iteration'], row['accepted_steps'], row['objective'],
              [t.get('failures', t.get('error')) for t in row['trials']], flush=True)
        save()

    save()
    try:
        model = skew.load_model(machine, clean)
        feedback = JointOrbitTuneFeedback(model, model.twiss(), orbit)
        ev = ChromaticOpticsEvaluation(model, clean, feedback, SETTINGS, skew.IP, spec,
                                   waist=previous['before'], joint_fit=skew.FIT)
        before = ev.metrics()
        if ev.failures():
            raise ValueError(f'Incoming optics failed: {ev.failures()}')
        for k in ('qx', 'qy', 'max_ip_beta_relative_error', 'max_ip_dy_m', 'c_minus'):
            np.testing.assert_allclose(before[k], previous['after'][k], rtol=1e-6, atol=1e-12)
        save(before=before)
        fit = normal.fit_chromatic_optics(ev, response, SETTINGS, report)
        u = fit.pop('u')
        values = fit.pop('values')
        save(fit=fit, fitted=ev.metrics())
        if not fit['accepted_steps']:
            save(status='retained', reason=fit['stop_reason'], after=before)
            return
        candidate = folder / 'normal_candidate.json.gz'
        model.line.to_json(candidate)
        save_json(folder / 'normal_trims.json', {k: dict(before=float(a), after=float(b))
                  for k, a, b in zip(ev.knobs, values, values + ev.scales*u)})
        check = skew.load_model(candidate, clean)
        ev.model, ev.line = check, check.line
        ev.last = check.twiss()
        ev.last_off = ev.off(ev.last)
        actual = ev.metrics()
        failures = ev.failures()
        stages = {stage: skew.IP.targets_met(stage, actual) for stage in ('waist', 'coupling_dispersion')}
        if not all(stages.values()):
            failures.append('IP restoration needed')
        objective = normal.objective(ev, ev.vector(ev.last, ev.last_off)-ev.target, u)
        if not np.isfinite(objective) or objective >= fit['initial_objective']:
            failures.append('No improvement after reload')
        grid = validation(ev)
        failures.extend(f'Invalid optics {k}' for k, row in grid.items() if 'error' in row)
        save(reloaded=actual, objective=objective, ip_targets_met=stages, validation=grid,
             failures=failures, candidate_sha256=digest(candidate),
             status='retained' if failures else 'completed', retained_input=bool(failures),
             output=str(machine if failures else candidate), after=before if failures else actual)
    except Exception as error:
        save(status='failed', error=repr(error))
        raise
    finally:
        print(seed, record['status'], round(record['elapsed_s'], 1), record.get('failures'), flush=True)


def main():
    start = perf_counter()
    OUTPUT.mkdir(exist_ok=False)
    prepared = normal.prepare_chromatic_optics_responses(skew.REF, settings=SETTINGS, ip_settings=skew.IP,
                                               allow_build=False)
    orbit = skew.orbit_response_data(skew.REF)
    save_json(OUTPUT / 'setup.json', dict(sources=SOURCES, settings=asdict(SETTINGS),
        cache=str(prepared[-1]), cache_sha256=digest(prepared[-1]), setup_s=perf_counter()-start))
    for seed, directory in SOURCES.items():
        print('Starting', seed, flush=True)
        try:
            run(seed, ROOT / directory / str(seed), OUTPUT / str(seed), prepared, orbit)
        except Exception:
            traceback.print_exc()
            if not (OUTPUT / str(seed) / 'progress.json').exists():
                raise


if __name__ == '__main__':
    main()
