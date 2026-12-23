"""Replay untouched waist checkpoints with the frozen five-seed skew fit."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
import traceback

if __name__ == '__main__':
    os.environ.update(OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
        OMP_NUM_THREADS='1', MPLCONFIGDIR='/tmp/fccee-matplotlib',
        XSUITE_ALLOW_KERNEL_COMPILATION='0', XSUITE_FORCE_KERNEL_COMPILATION='0',
        XSUITE_CFFI_FORBID_COMPILE='1')

import experiment_joint_ip_skew as pilot

OUTPUT = pilot.ROOT / 'experiments/joint_ip_phase_holdout_v1'
HOLDOUT = (132609, 132616, 132607, 132617, 132608, 132618, 132610, 132619, 132611, 132606)
STRESS = (132621,)


def read(path):
    return json.loads(path.read_text())


def source(seed):
    # This earlier run used the same 0.03 waist tolerance as the later campaign.
    suffix = '_alpha003' if seed == 132606 else ''
    return pilot.ROOT / f'experiments/commissioning_{seed}{suffix}/ip_correction'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def manifest():
    setup = read(pilot.OUTPUT / 'setup.json')
    frozen = read(pilot.OUTPUT / str(setup['seeds'][0]) / 'progress.json')
    if set(setup['seeds']).intersection(HOLDOUT + STRESS) or len(set(HOLDOUT + STRESS)) != len(HOLDOUT + STRESS):
        raise ValueError('Overlapping cohorts')
    for key, obj in [('settings', pilot.FIT), ('ip', pilot.IP)]:
        if json.loads(json.dumps(asdict(obj))) != frozen[key]:
            raise ValueError(f'Pilot {key} changed')
    inputs = {}
    for seed in HOLDOUT + STRESS:
        folder = source(seed)
        original = read(folder / 'progress.json')
        waist = original['history'][0]
        if waist['stage'] != 'waist' or waist['target_met'] != (seed in HOLDOUT):
            raise ValueError(f'Unexpected waist status for {seed}')
        for k in ('start', 'waist_alpha_tolerance', 'waist_beta_relative_tolerance',
                  'momentum_offsets', 'c_minus_tolerance', 'ip_rdt_tolerance', 'ip_dy_tolerance'):
            if original['settings'][k] != frozen['ip'][k]:
                raise ValueError(f'Incompatible {k} for {seed}')
        inputs[str(seed)] = dict(folder=str(folder), waist_passed=waist['target_met'],
            sha256=digest(folder / 'after_waist.json.gz'), original_sha256=digest(folder / 'progress.json'))
    files = ['experiment_joint_ip_skew.py', 'corr_chromatic_dy_and_coupling.py', 'joint_ip_cminus.py',
             'ip_joint_correction.py', 'corr_ip.py', 'ip_response_cache.py', Path(__file__).name]
    return dict(holdout=list(HOLDOUT), stress=list(STRESS), pilot=setup['seeds'],
                inputs=inputs, cache=setup['cache'], cache_sha256=digest(Path(setup['cache'])),
                response=frozen['response'], settings=frozen['settings'], ip=frozen['ip'],
                code={name: digest(pilot.ROOT / name) for name in files})


def main():
    start = perf_counter()
    spec = manifest()
    OUTPUT.mkdir(exist_ok=False)
    pilot.save_json(OUTPUT / 'manifest.json', spec)
    clean = pilot.nominal_model(pilot.REF, pilot.IP)
    orbit = pilot.orbit_response_data(pilot.REF)
    ref = pilot.JointEvaluation(clean, pilot.Feedback(clean, clean.ref, orbit), pilot.IP)
    if pilot.cache.fingerprint(ref.spec) != spec['response']:
        raise ValueError('Response metadata mismatch')
    response = pilot.rdt_response(pilot.cache.load(Path(spec['cache']), ref.spec), ref.slices)
    pilot.save_json(OUTPUT / 'setup.json', dict(setup_s=perf_counter()-start,
        seeds=list(HOLDOUT + STRESS), cache=spec['cache']))
    for seed in HOLDOUT + STRESS:
        print('Starting', seed, flush=True)
        try:
            pilot.run(seed, clean, orbit, ref, response, source=source(seed), output=OUTPUT)
        except Exception:
            traceback.print_exc()
            if not (OUTPUT / str(seed) / 'progress.json').exists():
                raise


if __name__ == '__main__':
    main()
