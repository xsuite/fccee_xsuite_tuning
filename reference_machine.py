"""Create a clean squeeze model with the requested tune baked into base families."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import xtrack as xt
from radiation_tools import prepare_radiating_line, STEPS_R_MATRIX, save_json as write
KNOBS = ['kqf2.p', 'kqd1.p']

def match(line, evaluate, target, label):
    tw = evaluate()
    for iteration in range(10):
        error = np.array([tw.qx, tw.qy]) - target
        print(label, iteration, 'tunes', tw.qx, tw.qy, 'error', error, flush=True)
        if max(abs(error)) < 1e-8:
            return tw
        values = np.array(line.get(KNOBS), float)
        jac = np.empty((2, 2))
        try:
            for j, name in enumerate(KNOBS):
                line[name] = values[j] + 1e-7
                p = evaluate()
                line.set(KNOBS, values)
                jac[:, j] = (np.array([p.qx, p.qy]) - [tw.qx, tw.qy]) / 1e-7
        finally:
            line.set(KNOBS, values)
        step = np.linalg.solve(jac, -error)
        for gain in [1., .5, .25, .125]:
            line.set(KNOBS, values + gain * step)
            try:
                trial = evaluate()
            except Exception:
                continue
            if np.linalg.norm(np.array([trial.qx, trial.qy]) - target) < np.linalg.norm(error):
                tw = trial
                break
        else:
            line.set(KNOBS, values)
            raise RuntimeError(f'No tune improvement: {label}')
    raise RuntimeError(f'Tune match did not converge: {label}')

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
    line, original = prepare_radiating_line(source, 'minimal clean reference', start='septum.p')
    kw = dict(method='6d', radiation_method='full', chrom=False,
              steps_R_matrix=STEPS_R_MATRIX)
    evaluate = lambda: line.twiss(**kw)
    qy = float(original.qy)
    tw = original
    for taper_pass in range(3):
        target = np.array([int(original.qx) + qx_over_qs * abs(tw.qs), qy])
        tw = match(line, evaluate, target, f'6D pass {taper_pass}')
        line.compensate_radiation_energy_loss()
        tw = evaluate()
        if abs(tw.qx - int(original.qx) - qx_over_qs * abs(tw.qs)) < 2e-6:
            break
    else:
        raise RuntimeError('Synchronous tune target not reached after retapering')
    nominal_values = dict(zip(KNOBS, map(float, line.get(KNOBS))))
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
        matched = match(bare, lambda: bare.twiss4d(chrom=False), target4, file)
        strengths.update(dict(zip(KNOBS, map(float, bare.get(KNOBS)))))
        write(OPTICS / file, strengths)
        results[file] = dict(beta_factor=summary[file]['beta_factor'], qx=float(matched.qx), qy=float(matched.qy))
        write(OUT / 'reference_progress.json', dict(status='rematching_squeeze', points=results))
    write(OPTICS / 'scan_summary.json', summary)
    bare.set(json.loads((OPTICS / 'optics_000.json').read_text()))
    env.to_json(OPTICS / 'fccee_z_lcc_nominal.json')
    check, measured = prepare_radiating_line(OPTICS / 'fccee_z_lcc_nominal.json', 'reload reference validation')
    error = float(measured.qx - int(original.qx) - qx_over_qs * abs(measured.qs))
    if abs(error) > 2e-6 or abs(measured.qy - qy) > 2e-6:
        raise RuntimeError(f'Reloaded reference tune mismatch: {error}')
    write(OUT / 'reference.json', dict(
        source=str(source), source_sha256=source_hash,
        reference_sha256=hashlib.sha256((OPTICS / 'fccee_z_lcc_nominal.json').read_bytes()).hexdigest(),
        rule='bare fractional Qx = qx_over_qs*abs(Qs), original bare Qy; RF unchanged', qx_over_qs=qx_over_qs,
        nominal_family_values=nominal_values, target_4d=target4.tolist(),
        measured_6d=dict(qx=float(measured.qx), qy=float(measured.qy), qs=float(measured.qs), residual=error),
        points=results, elapsed_s=time.time()-started))
    print('REFERENCE_COMPLETE', OUT, flush=True)
