"""Generate 50 optics in one run, from nominal to five times nominal beta*.

Each optics_NNN.json holds absolute knob strengths and IP beta-star values,
ready for vars.load.
Twiss summaries are stored separately in scan_summary.json, keyed by filename.
Every match starts from the previous point's strengths.
"""

from contextlib import redirect_stdout, redirect_stderr
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import xtrack as xt

from squeeze_optics import IPS, IP, END, OPTICS_KNOBS, match_beta_optics


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'optics' / 'fccee_z_lcc_nominal.json'
OUTPUT_DIR = HERE / 'optics'
LOG_DIR = HERE / 'logs'
N_OPTICS = 50
BETA_FACTOR = 5.
DELTA_CHROM = 1e-6


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / 'progress.log').open('w', buffering=1) as progress, \
         (LOG_DIR / 'matching.log').open('w', buffering=1) as matching:
        def log(message):
            print(message, flush=True)
            progress.write(message + '\n')

        started = perf_counter()
        with redirect_stdout(matching), redirect_stderr(matching):
            env = xt.load(INPUT)
            line = env.z_p
            line.configure_radiation(model=None)
            reference = line.twiss4d(delta_chrom=DELTA_CHROM)
        nominal = {key: float(line[key]) for key in OPTICS_KNOBS}
        reference_betas = np.array([reference.rows[IPS].betx, reference.rows[IPS].bety])
        nominal_right_peak = float(reference.rows[IP:END].betx.max())
        previous_strengths = nominal.copy()
        previous_betas = None
        points = []
        for index, factor in enumerate(np.geomspace(1., BETA_FACTOR, N_OPTICS)):
            factor = float(factor)
            ceiling = max(2000., 1.01 * nominal_right_peak / factor)
            log(f'MATCH {index + 1:03d}/{N_OPTICS}: beta factor {factor:.8f}')
            with redirect_stdout(matching), redirect_stderr(matching):
                if index == 0:
                    tw = reference
                else:
                    line.vars.update(previous_strengths)
                    blend = (factor - 1.) / (BETA_FACTOR - 1.)
                    tw = match_beta_optics(
                        line, reference, factor, max_betx_right=ceiling,
                        delta_chrom=DELTA_CHROM,
                        alpha_ip=((1 - blend) * reference['alfx', IP],
                                  (1 - blend) * reference['alfy', IP]))['tw']
            strengths = {key: float(line[key]) for key in OPTICS_KNOBS}
            betas = np.array([tw.rows[IPS].betx, tw.rows[IPS].bety])
            np.testing.assert_allclose(betas / reference_betas, factor, rtol=5e-3)
            np.testing.assert_allclose([tw.qx, tw.qy],
                [reference.qx, reference.qy], atol=2e-8, rtol=0)
            np.testing.assert_allclose([tw.dqx, tw.dqy],
                [reference.dqx, reference.dqy], atol=1e-3, rtol=0)
            assert float(tw.rows[IP:END].betx.max()) < 1.01 * ceiling
            if previous_betas is not None:
                assert np.all(betas > previous_betas), 'IP betas must increase monotonically'
            point = dict(strengths=strengths, beta_factor=factor, delta_chrom=DELTA_CHROM)
            for field in ('betx', 'bety', 'alfx', 'alfy'):
                point.update({f'{field}_{ip}': float(tw[field, ip]) for ip in IPS})
            point.update(qx=float(tw.qx), qy=float(tw.qy),
                         dqx=float(tw.dqx), dqy=float(tw.dqy),
                         max_betx=float(np.max(tw.betx)), max_bety=float(np.max(tw.bety)))
            points.append(point)
            previous_strengths, previous_betas = strengths.copy(), betas
            log(f'DONE {index + 1:03d}/{N_OPTICS}: '
                f'beta*_x={betas[0, 0]:.7f} m beta*_y={1e3 * betas[1, 0]:.7f} mm')

        # Publish the complete set only after every point passes the optics checks.
        for index, point in enumerate(points):
            variables = dict(point['strengths'])
            variables.update({f'{field}_{ip}': point[f'{field}_{ip}']
                              for field in ('betx', 'bety') for ip in IPS})
            (OUTPUT_DIR / f'optics_{index:03d}.json').write_text(
                json.dumps(variables, indent=2, allow_nan=False) + '\n')
        summary = {
            f'optics_{index:03d}.json': {
                key: value for key, value in point.items() if key != 'strengths'}
            for index, point in enumerate(points)}
        (OUTPUT_DIR / 'scan_summary.json').write_text(
            json.dumps(summary, indent=2, allow_nan=False) + '\n')
        log(f'COMPLETE: {N_OPTICS} validated optics in {perf_counter() - started:.1f} s')


if __name__ == '__main__':
    main()
