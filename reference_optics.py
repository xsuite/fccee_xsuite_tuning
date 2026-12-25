"""Numerical reference optics shared by the preparation scripts and commissioning."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import xtrack as xt

from commissioning_radiation import RADIATION_METHOD, STEPS_R_MATRIX, lattice_digest, prepare_radiating_line
from progress_log import save_json


TUNE_KNOBS = ['kqf2.p', 'kqd1.p']
TWISS_COLUMNS = 's x px y py zeta delta betx bety alfx alfy mux muy dx dpx dy dpy f1001 f1010'.split()


class OpticsScan:
    """Linearly interpolate absolute nominal strengths along the nominal IP beta* scale."""

    def __init__(self, directory):
        directory = Path(directory)
        summary = json.loads((directory / 'scan_summary.json').read_text())
        self.files = sorted(summary, key=lambda name: summary[name]['beta_factor'])
        self.beta_star_scales = np.array([summary[name]['beta_factor'] for name in self.files])
        points = [json.loads((directory / name).read_text()) for name in self.files]
        self.knob_names = list(points[0])
        self.values = np.array([[point[name] for name in self.knob_names] for point in points])

    def strengths(self, beta_star_scale):
        if not self.beta_star_scales[0] <= beta_star_scale <= self.beta_star_scales[-1]:
            raise ValueError('Requested beta* scale lies outside the saved optics scan')
        return {name: float(np.interp(beta_star_scale, self.beta_star_scales, self.values[:, j]))
                for j, name in enumerate(self.knob_names)}


def save_twiss(path, twiss, *, metadata, chromaticity=None):
    """Store the columns used for targets and response scaling, without a live line."""
    path = Path(path)
    data = {key: np.asarray(twiss[key]) for key in TWISS_COLUMNS}
    data['name'] = np.asarray(twiss.name, dtype=str)
    for key in ('qx', 'qy', 'qs', 'line_length', 'c_minus', 'c_minus_re_0', 'c_minus_im_0'):
        if key in twiss:
            data[key] = twiss[key]
    if chromaticity is not None:
        data.update(dqx=chromaticity.dqx, dqy=chromaticity.dqy)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, metadata=json.dumps(metadata, allow_nan=False), **data)
    temporary.replace(path)


def load_twiss(path, *, metadata):
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(str(saved['metadata'])) != metadata:
            raise ValueError(f'Incompatible nominal optics in {path}')
        data = {}
        for name in saved.files:
            if name == 'metadata':
                continue
            values = saved[name]
            if name != 'name' and not np.all(np.isfinite(values)):
                raise ValueError(f'Nonfinite nominal {name} in {path}')
            data[name] = values.item() if values.ndim == 0 else values
    if ('name' not in data or np.ndim(data['name']) != 1 or not len(data['name'])
            or any(np.shape(data.get(key)) != data['name'].shape for key in TWISS_COLUMNS)):
        raise ValueError(f'Incomplete nominal optics columns in {path}')
    required = ('qx', 'qy', 'dqx', 'dqy') if 'delta_chrom' in metadata else ('qx', 'qy', 'qs')
    if any(key not in data or np.ndim(data[key]) for key in required):
        raise ValueError(f'Missing nominal tunes or chromaticity in {path}')
    return xt.TwissTable(data, col_names=[k for k, v in data.items() if np.ndim(v)], periodic=True)


def global_metadata(digest, start, strengths, settings, *, taper_digest=None):
    data = dict(lattice=digest, start=start, strengths=strengths, xtrack=xt.__version__,
                delta_chrom=settings.chromaticity.delta_chrom)
    if taper_digest is not None:
        data.update(taper=taper_digest, radiation_method=RADIATION_METHOD,
                    reference_method='6d', correction_method='5d', steps_R_matrix=STEPS_R_MATRIX)
    return data


def prepare_reference(source_dir, output_dir, *, qx_over_qs=2.2):
    SOURCE = Path(source_dir)
    OUT = Path(output_dir)
    OPTICS = OUT / 'optics'
    OPTICS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    source = SOURCE / 'fccee_z_lcc_nominal.json'
    source_hash = hashlib.sha256(source.read_bytes() + b''.join(p.read_bytes() for p in sorted(SOURCE.glob('*.json')) if p != source)).hexdigest()
    if (OUT / 'reference.json').exists():
        saved = json.loads((OUT / 'reference.json').read_text())
        if saved['source_sha256'] != source_hash or saved.get('qx_over_qs') != qx_over_qs:
            raise RuntimeError('Reference source changed; choose a new cache directory')
        print('Completed reference already exists', OUT, flush=True)
        return
    line, original = prepare_radiating_line(source, start='septum.p')
    kw = dict(method='6d', radiation_method='full', chrom=False,
              steps_R_matrix=STEPS_R_MATRIX)
    evaluate = lambda: line.twiss(**kw)
    qy = float(original.qy)
    tw = original
    for taper_pass in range(3):
        target = np.array([int(original.qx) + qx_over_qs * abs(tw.qs), qy])
        tw = _match_tunes(line, evaluate, target, f'6D pass {taper_pass}')
        line.compensate_radiation_energy_loss()
        tw = evaluate()
        if abs(tw.qx - int(original.qx) - qx_over_qs * abs(tw.qs)) < 2e-6:
            break
    else:
        raise RuntimeError('Synchronous tune target not reached after retapering')
    nominal_values = dict(zip(TUNE_KNOBS, map(float, line.get(TUNE_KNOBS))))
    # Reload untapered input. Only the nominal family changes enter the 4D
    # commissioning model; radiation compensation is performed independently.
    env = xt.load(source, with_progress=False)
    bare = env.z_p
    bare.twiss_default.clear()
    bare.configure_radiation(model=None)
    bare.cycle('septum.p')
    nominal = json.loads((SOURCE / 'optics_000.json').read_text())
    bare.set(nominal)
    bare.set(nominal_values)
    t4 = bare.twiss4d(chrom=False)
    target4 = np.array([t4.qx, t4.qy])
    summary = json.loads((SOURCE / 'scan_summary.json').read_text())
    results = {}
    for file in sorted(summary, key=lambda f: summary[f]['beta_factor']):
        strengths = json.loads((SOURCE / file).read_text())
        bare.set(strengths)
        if file == 'optics_000.json':
            bare.set(nominal_values)
        matched = _match_tunes(bare, lambda: bare.twiss4d(chrom=False), target4, file)
        strengths.update(dict(zip(TUNE_KNOBS, map(float, bare.get(TUNE_KNOBS)))))
        save_json(OPTICS / file, strengths)
        results[file] = dict(beta_factor=summary[file]['beta_factor'], qx=float(matched.qx), qy=float(matched.qy))
        save_json(OUT / 'reference_progress.json', dict(status='rematching_squeeze', points=results))
    save_json(OPTICS / 'scan_summary.json', summary)
    bare.set(json.loads((OPTICS / 'optics_000.json').read_text()))
    env.to_json(OPTICS / 'fccee_z_lcc_nominal.json')
    check, measured = prepare_radiating_line(OPTICS / 'fccee_z_lcc_nominal.json')
    error = float(measured.qx - int(original.qx) - qx_over_qs * abs(measured.qs))
    if abs(error) > 2e-6 or abs(measured.qy - qy) > 2e-6:
        raise RuntimeError(f'Reloaded reference tune mismatch: {error}')
    save_json(OUT / 'reference.json', dict(
        source=str(source), source_sha256=source_hash,
        reference_sha256=lattice_digest(OPTICS / 'fccee_z_lcc_nominal.json'),
        rule='bare fractional Qx = qx_over_qs*abs(Qs), original bare Qy; RF unchanged', qx_over_qs=qx_over_qs,
        nominal_family_values=nominal_values, target_4d=target4.tolist(),
        measured_6d=dict(qx=float(measured.qx), qy=float(measured.qy), qs=float(measured.qs), residual=error),
        points=results, elapsed_s=time.time()-started))
    print('REFERENCE_COMPLETE', OUT, flush=True)


def _match_tunes(line, evaluate, target, label):
    tw = evaluate()
    for iteration in range(10):
        error = np.array([tw.qx, tw.qy]) - target
        print(label, iteration, 'tunes', tw.qx, tw.qy, 'error', error, flush=True)
        if max(abs(error)) < 1e-8:
            return tw
        values = np.array(line.get(TUNE_KNOBS), float)
        jac = np.empty((2, 2))
        try:
            for j, name in enumerate(TUNE_KNOBS):
                line[name] = values[j] + 1e-7
                p = evaluate()
                line.set(TUNE_KNOBS, values)
                jac[:, j] = (np.array([p.qx, p.qy]) - [tw.qx, tw.qy]) / 1e-7
        finally:
            line.set(TUNE_KNOBS, values)
        step = np.linalg.solve(jac, -error)
        for gain in [1., .5, .25, .125]:
            line.set(TUNE_KNOBS, values + gain * step)
            try:
                trial = evaluate()
            except Exception:
                continue
            if np.linalg.norm(np.array([trial.qx, trial.qy]) - target) < np.linalg.norm(error):
                tw = trial
                break
        else:
            line.set(TUNE_KNOBS, values)
            raise RuntimeError(f'No tune improvement: {label}')
    raise RuntimeError(f'Tune match did not converge: {label}')
