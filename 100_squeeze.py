"""Build 100 clean optics points from the saved desqueeze to exact nominal.

Each optics_NNN.json contains only knob offsets from the common nominal
baseline in manifest.json. These are absolute offsets, not successive changes.
Matching follows 100_desqueeze; no errors or correction trims are changed.
Progress is flushed to squeeze/progress.log after each completed point.
"""

import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import xtrack as xt

from squeeze_optics import (IPS, IP, END, KNOBS_LEFT, KNOBS_RIGHT,
                            OPTICS_KNOBS, match_beta_optics)


HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE / 'analysis' / 'desqueeze'
OUTPUT_DIR = SOURCE_DIR / 'squeeze'
N_OPTICS = 100  # Includes the saved desqueeze and exact nominal endpoint.
BETA_FACTOR = 5.
DELTA_CHROM = 1e-6


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main(resume=False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / 'manifest.json'
    nominal = json.loads((SOURCE_DIR / 'optics_nominal.json').read_text())
    desqueezed = json.loads((SOURCE_DIR / 'optics_desqueezed.json').read_text())
    assert set(nominal) == set(desqueezed) == set(OPTICS_KNOBS)
    factors = np.geomspace(BETA_FACTOR, 1., N_OPTICS)
    manifest = dict(format='nominal_knob_offsets', version=1,
        n_optics=N_OPTICS, status='running', nominal_strengths=nominal,
        desqueezed_strengths=desqueezed, knobs=OPTICS_KNOBS, ips=IPS,
        reference_environment='../fccee_z_lcc_desqueezed.json',
        beta_schedule='geometric: factor 5 to 1, including both endpoints',
        matching_seed='previous matched strengths, contracted towards nominal',
        units={name: ('m^-3' if name.startswith('ks') else 'm^-2')
               for name in OPTICS_KNOBS},
        delta_chrom=DELTA_CHROM, points=[])
    if resume and manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        for key in ('format', 'version', 'n_optics', 'nominal_strengths',
                    'desqueezed_strengths', 'beta_schedule', 'matching_seed', 'delta_chrom'):
            assert old[key] == manifest[key], f'Resume configuration differs: {key}'
        manifest['points'] = old['points']

    with (OUTPUT_DIR / 'progress.log').open('a', buffering=1) as progress, \
         (OUTPUT_DIR / 'matching.log').open('a', buffering=1) as matching:
        def log(message):
            stamp = datetime.now(ZoneInfo('Europe/Zurich')).isoformat(timespec='seconds')
            text = f'{stamp} {message}'
            print(text, flush=True)
            progress.write(text + '\n')

        start = perf_counter()
        log(f'START: {N_OPTICS} optics; {len(manifest["points"])} previously completed')
        try:
            with redirect_stdout(matching), redirect_stderr(matching):
                env = xt.load(SOURCE_DIR / 'fccee_z_lcc_desqueezed.json')
                line = env.fccee_p_ring
                line.configure_radiation(model=None)
                line.vars.update(nominal)
                reference = line.twiss4d(delta_chrom=DELTA_CHROM)
            nominal_right_peak = float(reference.rows[IP:END].betx.max())
            log(f'Nominal tunes {reference.qx:.9f}, {reference.qy:.9f}; '
                f'right-half peak beta_x {nominal_right_peak:.3f} m')
            previous_strengths = None
            previous_betas = None
            if manifest['points']:
                for record in manifest['points']:
                    offsets = json.loads((OUTPUT_DIR / record['file']).read_text())
                    assert set(offsets) == set(nominal)
                last = manifest['points'][-1]
                previous_strengths = {key: nominal[key] + offsets[key] for key in nominal}
                previous_betas = np.array([last['betx_ip'], last['bety_ip']])
            write_json(manifest_path, manifest)
            for index in range(len(manifest['points']), N_OPTICS):
                factor = float(factors[index])
                point_start = perf_counter()
                # The desqueeze ceiling must relax near nominal: its peak is
                # already >3000 m. Keep 1% headroom on the nominal/factor envelope.
                ceiling = max(2000., 1.01 * nominal_right_peak / factor)
                log(f'MATCH {index + 1:03d}/{N_OPTICS}: beta factor {factor:.8f}')
                with redirect_stdout(matching), redirect_stderr(matching):
                    print(f'\nPOINT {index}: beta factor {factor}', flush=True)
                    if index in (0, N_OPTICS - 1):
                        strengths = desqueezed if index == 0 else nominal
                        line.vars.update(strengths)
                        tw = line.twiss4d(delta_chrom=DELTA_CHROM)
                    else:
                        # Continue from the preceding matched point, contracting
                        # its departure from nominal in proportion to the beta
                        # excursion left. This retains a smooth branch while
                        # anchoring the underdetermined match to the endpoint.
                        blend = (factor - 1.) / (BETA_FACTOR - 1.)
                        remaining = (factor - 1.) / (float(factors[index - 1]) - 1.)
                        line.vars.update(nominal)
                        line.vars.update({key: nominal[key] + remaining *
                            (previous_strengths[key] - nominal[key])
                            for key in KNOBS_LEFT + KNOBS_RIGHT})
                        matched = match_beta_optics(
                            line, reference, factor, max_betx_right=ceiling,
                            delta_chrom=DELTA_CHROM,
                            alpha_ip=((1 - blend) * reference['alfx', IP],
                                      (1 - blend) * reference['alfy', IP]))
                        tw = matched['tw']
                        strengths = {key: float(line[key]) for key in nominal}
                betas = np.array([tw.rows[IPS].betx, tw.rows[IPS].bety])
                reference_betas = np.array([reference.rows[IPS].betx,
                                             reference.rows[IPS].bety])
                np.testing.assert_allclose(betas / reference_betas, factor, rtol=5e-3)
                np.testing.assert_allclose([tw.qx, tw.qy],
                    [reference.qx, reference.qy], atol=2e-8, rtol=0)
                np.testing.assert_allclose([tw.dqx, tw.dqy],
                    [reference.dqx, reference.dqy], atol=1e-3, rtol=0)
                right_peak = float(tw.rows[IP:END].betx.max())
                assert right_peak < 1.01 * ceiling
                if previous_betas is not None:
                    assert np.all(betas < previous_betas), 'IP betas must decrease monotonically'
                offsets = {key: strengths[key] - nominal[key] for key in nominal}
                filename = f'optics_{index:03d}.json'
                # Verify serialization can reconstruct this strength setting.
                for key in nominal:
                    np.testing.assert_allclose(nominal[key] + offsets[key],
                                               strengths[key], atol=1e-16, rtol=1e-14)
                largest_step = (0. if previous_strengths is None else max(
                    abs(strengths[key] - previous_strengths[key]) /
                    max(abs(nominal[key]), abs(desqueezed[key]), 1e-8)
                    for key in nominal))
                record = dict(index=index, file=filename, beta_factor=factor,
                    betx_ip=betas[0].tolist(), bety_ip=betas[1].tolist(),
                    alfx_ip=tw.rows[IPS].alfx.tolist(), alfy_ip=tw.rows[IPS].alfy.tolist(),
                    qx=float(tw.qx), qy=float(tw.qy), dqx=float(tw.dqx), dqy=float(tw.dqy),
                    max_betx=float(np.max(tw.betx)), max_bety=float(np.max(tw.bety)),
                    max_betx_right=right_peak, max_betx_right_limit=ceiling,
                    largest_normalized_knob_step=float(largest_step),
                    seconds=perf_counter() - point_start)
                write_json(OUTPUT_DIR / filename, offsets)
                manifest['points'].append(record)
                write_json(manifest_path, manifest)
                previous_strengths, previous_betas = strengths.copy(), betas
                log(f'DONE {index + 1:03d}/{N_OPTICS}: '
                    f'beta*_x={betas[0, 1]:.7f} m beta*_y={1e3 * betas[1, 1]:.7f} mm; '
                    f'Q=({tw.qx:.9f}, {tw.qy:.9f}); '
                    f'chroma=({tw.dqx:.6f}, {tw.dqy:.6f}); '
                    f'largest normalized knob step={largest_step:.4g}; '
                    f'{record["seconds"]:.1f} s')
            assert all(value == 0. for value in json.loads(
                (OUTPUT_DIR / f'optics_{N_OPTICS - 1:03d}.json').read_text()).values())
            manifest['status'] = 'complete'
            write_json(manifest_path, manifest)
            log(f'COMPLETE: {N_OPTICS} validated optics in {perf_counter() - start:.1f} s')
        except BaseException as err:
            manifest['status'] = 'failed'
            manifest['failure'] = f'{type(err).__name__}: {err}'
            write_json(manifest_path, manifest)
            log(f'FAILED after {len(manifest["points"])} points: {manifest["failure"]}')
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='Keep already validated optics files')
    main(resume=parser.parse_args().resume)
