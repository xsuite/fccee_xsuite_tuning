"""Shared radiation preparation and Gaussian launch maps; no workflow side effects."""
from pathlib import Path
import json
import numpy as np
import xtrack as xt

COORDINATES = ('x', 'px', 'y', 'py', 'zeta', 'delta')
RADIATION_METHOD = 'kick_as_co'
STEPS_R_MATRIX = dict(dx=1e-8, dpx=1e-9, dy=1e-8, dpy=1e-9, dzeta=1e-7, ddelta=1e-8)
MAX_CONTINUATION_STEP = 5e-4
MIN_CONTINUATION_STEP = 1e-6

def notify_progress(message, **values):
    pass

def injection_optics(line, synchronous_twiss, offset, *, label='Machine'):
    """Continue the radiating orbit to the requested momentum without retuning RF.

    5D optics closes x, px, y, py and delta, allowing zeta to slip per turn.
    It is a launch reference, not a stationary off-energy 6D bunch.
    """
    current = float(synchronous_twiss.delta[0])
    target = current + offset
    tw = synchronous_twiss
    reached = [current]
    step = min(MAX_CONTINUATION_STEP, abs(offset))
    while abs(target - current) > 1e-14:
        trial = current + np.sign(target - current) * step
        try:
            candidate = line.twiss(method='5d', delta0=trial,
                co_guess=tw.particle_on_co, radiation_method='full', chrom=False,
                steps_R_matrix=STEPS_R_MATRIX)
            if not np.all(np.isfinite([candidate.qx, candidate.qy, candidate.qs])):
                raise ValueError('Nonfinite off-energy tunes')
            np.testing.assert_allclose(candidate.delta[0], trial, atol=1e-10, rtol=0)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
            step /= 2
            if step < MIN_CONTINUATION_STEP:
                raise RuntimeError(f'Injection optics failed: target delta={target:+.8f}, '
                                   f'last reached {current:+.8f}') from err
            continue
        tw, current = candidate, trial
        reached.append(current)
        notify_progress(f'{label} injection optics: delta={current:+.6f}',
                        injection_delta=current)
        print(f'Injection optics: delta={current:+.6f}, '
              f'Qx={tw.qx:.6f}, Qy={tw.qy:.6f}', flush=True)
        step = min(MAX_CONTINUATION_STEP, 2 * step, abs(target - current))
    return tw, np.asarray(reached)

def prepare_radiating_line(path, label="Machine", *, start="septum.p"):
    """Prepare a private reload, accepting a saved Line or the nominal Environment."""
    notify_progress(f'Loading {label} lattice')
    loaded = xt.load(path, with_progress=False)
    line = loaded if isinstance(loaded, xt.Line) else loaded.z_p
    return line, enable_radiation(line, label, start=start)


def configure_radiating_line(line, *, start, progress):
    """Keep the commissioning taper on reload. Only untapered legacy inputs need compensation."""
    line.twiss_default.clear()
    line.cycle(name_first_element=start, inplace=True)
    if line.tracker is None:
        line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    if line.metadata.get('commissioning', {}).get('fixed_taper_sha256'):
        line.configure_radiation(model='mean')
        return
    line.configure_radiation(model=None)
    orbit = line.twiss4d(chrom=False)
    line.configure_radiation(model='mean')
    progress('Compensating energy loss and tapering')
    line.compensate_radiation_energy_loss(co_guess=orbit.particle_on_co)


def enable_radiation(line, label="Machine", *, start="septum.p"):
    """Compute independent synchronous optics for tracking or validation."""
    configure_radiating_line(line, start=start, progress=lambda msg: notify_progress(f'{label}: {msg}'))
    notify_progress(f'{label}: computing synchronous radiation optics')
    tw = line.twiss(method='6d', radiation_method='full', chrom=False,
                    steps_R_matrix=STEPS_R_MATRIX)
    return tw

def snapshot(particles):
    """Keep all coordinates and losses in launch order despite reordering."""
    order = np.argsort(np.asarray(particles.particle_id))
    return {key: np.asarray(getattr(particles, key))[order].copy()
            for key in (*COORDINATES, 'particle_id', 'state', 'at_turn', 'at_element')}
def report_json(value):
    """Preserve diagnostic structure while making nonfinite failures writable."""
    if isinstance(value,dict):return {k:report_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [report_json(v) for v in value]
    if hasattr(value,'tolist'):return report_json(value.tolist())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def save_json(path, value):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)

def beam_sample(particles, turn):
    mask = np.asarray(particles.state) > 0
    row = dict(turn=int(turn), surviving_particles=int(mask.sum()))
    for key in ('x', 'y', 'zeta'):
        values = np.asarray(getattr(particles, key))[mask]
        row['mean_' + key] = float(np.mean(values)) if len(values) else None
        row['sigma_' + key] = float(np.std(values)) if len(values) else None
    return row
def gaussian_launch_map(line,tw,settings):
    """Physical response to the six independent unit Gaussian draws."""
    basis=np.concatenate([np.eye(6),-np.eye(6)],axis=1)
    p=line.build_particles(particle_on_co=tw.particle_on_co,W_matrix=tw.W_matrix[0],
        gemitt_x=settings['gemitt_x'],gemitt_y=settings['gemitt_y'],
        **dict(zip(('x_norm','px_norm','y_norm','py_norm'),basis[:4])),
        zeta=float(tw.zeta[0])+settings['sigma_zeta']*basis[4],
        delta=float(tw.delta[0])+settings['sigma_delta']*basis[5])
    coords=np.array([np.asarray(getattr(p,k)) for k in COORDINATES])
    return (coords[:,:6]-coords[:,6:])/2

def replace_horizontal_dispersion(reference_map,dispersion,sigma_delta):
    result=np.array(reference_map,copy=True)
    result[:2,5]=np.asarray(dispersion)*sigma_delta
    return result
