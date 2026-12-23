"""Matched energy scans of the original and joint post-IP checkpoints, no BB.

Run from the repository after the desired seeds finish. Only completed fits
are compared. Scans use the local synchronous momentum at the IP fit start,
not a tracking launch at the septum.
"""
import hashlib
import json
import os
from time import perf_counter

if __name__ == '__main__':
    os.environ.update(OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
        OMP_NUM_THREADS='1', MPLCONFIGDIR='/tmp/fccee-matplotlib',
        XSUITE_ALLOW_KERNEL_COMPILATION='0', XSUITE_FORCE_KERNEL_COMPILATION='0',
        XSUITE_CFFI_FORBID_COMPILE='1')

import numpy as np
import xtrack as xt

from corr_ip import IPS
from corr_chromatic_optics import report_json
from experiment_joint_ip_skew import OUTPUT, ROOT, SEEDS
from corr_chromatic_dy_and_coupling import rms
from radiation_tools import STEPS_R_MATRIX, save_json

OFFSETS = (-.006, .006, -.008, -.009, .009)
H = 1e-5


def scan(path):
    line = xt.load(path, with_progress=False)
    line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    line.configure_radiation(model='mean')
    sync = line.twiss(method='6d', radiation_method='full', chrom=False,
                      steps_R_matrix=STEPS_R_MATRIX)
    obs = np.array([i for i, name in enumerate(sync.name) if name.startswith('bpm')])
    ips = np.array([list(sync.name).index(ip) for ip in IPS])
    if sync.name[0] != 'inj_kick1.1.p' or not len(obs):
        raise ValueError(f'Unexpected observation layout in {path}')
    kw = dict(method='5d', co_guess=sync.particle_on_co, chrom=False, radiation_method='full',
              steps_R_matrix=STEPS_R_MATRIX)

    def orbit(d):
        return line.twiss(**kw, delta0=float(sync.delta[0]) + d, only_orbit=True).y[obs]

    rows = {}
    for d in OFFSETS:
        row = {}
        try:
            slope = (orbit(d + H) - orbit(d - H)) / (2 * H)
            if not np.isfinite(slope).all():
                raise ValueError('Nonfinite closed orbit slope')
            row['co_dy_rms_m'] = rms(slope)
        except (ValueError, RuntimeError) as error:
            row['co_error'] = repr(error)
        try:
            tw = line.twiss(**kw, delta0=float(sync.delta[0]) + d, coupling_edw_teng=True)
            if (not all(abs(tw[k] - sync[k]) < .5 for k in ('qx', 'qy'))
                    or not np.isfinite(tw.c_minus)
                    or not all(np.isfinite(tw[k]).all() for k in ('dy', 'f1001', 'f1010'))):
                raise ValueError('Inconsistent tunes or nonfinite optics')
            row.update(qx=tw.qx, qy=tw.qy, c_minus=tw.c_minus,
                       twiss_dy_rms_m=rms(tw.dy[obs]),
                       max_ip_f1001=max(abs(tw.f1001[ips])),
                       max_ip_f1010=max(abs(tw.f1010[ips])))
        except (ValueError, RuntimeError) as error:
            row['optics_error'] = repr(error)
        rows[f'{d:+.4f}'] = row
        print(path.parent, d, row)
    return rows


def main():
    for seed in SEEDS:
        folder = OUTPUT / str(seed)
        path = folder / 'progress.json'
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        paths = {}
        if result['original_status'] == 'completed':
            paths['original'] = ROOT / f'experiments/commissioning_{seed}/ip_correction/corrected_machine.json.gz'
        if result['status'] == 'completed':
            paths['joint'] = folder / 'candidate.json.gz'
        for label, machine in paths.items():
            dest = folder / f'{label}_scan.json'
            sha = hashlib.sha256(machine.read_bytes()).hexdigest()
            if dest.exists():
                previous = json.loads(dest.read_text())
                if (previous['sha256'] != sha or previous['h'] != H
                        or previous['offsets'] != list(OFFSETS)):
                    raise ValueError(f'Scan inputs changed for {dest}')
                continue
            start = perf_counter()
            rows = scan(machine)
            save_json(dest, report_json(dict(source=str(machine), sha256=sha, h=H,
                      offsets=OFFSETS, rows=rows, elapsed_s=perf_counter() - start)))


if __name__ == '__main__':
    main()
