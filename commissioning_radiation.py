"""Radiating line setup, fixed taper and synchronous and free-period optics."""

import hashlib
import json
from pathlib import Path

import numpy as np
import xtrack as xt

from progress_log import save_json


RADIATION_METHOD = 'kick_as_co'
STEPS_R_MATRIX = dict(dx=1e-8, dpx=1e-9, dy=1e-8, dpy=1e-9, dzeta=1e-7, ddelta=1e-8)
GLOBAL_RESPONSES = 'global_responses_5d'
TAPER_FIELDS = ('delta_taper', '_own_phase_taper')


def lattice_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def enable_mean_radiation(line):
    if line.tracker is None:
        line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    line.configure_radiation(model='mean')


def prepare_fixed_taper(line, directory, digest):
    """Only 100b compensates energy loss, at nominal beta* on the ideal ring."""
    enable_mean_radiation(line)
    line.compensate_radiation_energy_loss()
    data = dict(lattice=digest, xtrack=xt.__version__, beta_star_scale=1.)
    for field in TAPER_FIELDS:
        attr = line.attr._cache[field]
        names = np.asarray(line.element_names)[attr.mask]
        data[field] = dict(zip(names.tolist(), attr.multisetter.get_values().tolist(), strict=True))
    save_json(Path(directory)/'taper.json', data)


def apply_fixed_taper(line, directory, digest):
    """Transfer magnet and cavity settings by name, also on a cycled line."""
    path = Path(directory)/'taper.json'
    data = json.loads(path.read_text())
    if data['lattice'] != digest or data['xtrack'] != xt.__version__ or data['beta_star_scale'] != 1.:
        raise ValueError('Fixed taper is incompatible with the lattice. Run 100b.')
    enable_mean_radiation(line)
    for field in TAPER_FIELDS:
        attr = line.attr._cache[field]
        names = np.asarray(line.element_names)[attr.mask]
        if set(names) != data[field].keys():
            raise ValueError(f'Incompatible {field} element selection. Run 100b.')
        values = np.array([data[field][name] for name in names])
        if not np.isfinite(values).all():
            raise ValueError(f'Invalid {field} in {path}')
        attr.multisetter.set_values(values)
    line.metadata.setdefault('commissioning', {})['fixed_taper_sha256'] = lattice_digest(path)


def load_correction_line(path, reference_dir, *, start):
    """Resume a commissioned checkpoint without a synchronous solve or retaper."""
    line = xt.load(path, with_progress=False)
    expected = lattice_digest(Path(reference_dir)/GLOBAL_RESPONSES/'taper.json')
    if line.metadata.get('commissioning', {}).get('fixed_taper_sha256') != expected:
        raise ValueError('Checkpoint and correction references need the same fixed taper')
    if line.element_names[0] != start:
        line.cycle(name_first_element=start, inplace=True)
    enable_mean_radiation(line)
    return line


def reference_twiss(line, *, chrom=False, **kwargs):
    """Synchronous nominal optics on the fixed taper."""
    return line.twiss(method='6d', radiation_method=RADIATION_METHOD,
                      coupling_edw_teng=True, steps_R_matrix=STEPS_R_MATRIX,
                      chrom=chrom, **kwargs)


def correction_kwargs(delta0):
    return dict(method='5d', delta0=float(delta0), radiation_method=RADIATION_METHOD,
                coupling_edw_teng=True, steps_R_matrix=STEPS_R_MATRIX)


def correction_twiss(line, *, reference=None, **kwargs):
    """Use the nominal local momentum, leaving the revolution period free."""
    if getattr(line, '_radiation_model', None) != 'mean':
        return line.twiss4d(**kwargs)
    if reference is None:
        raise ValueError('Radiating measurements require a synchronous reference')
    options = correction_kwargs(reference.delta[0])
    # Global fits use f1001/f1010, which Xtrack already returns. Skip the
    # separate Edwards-Teng matrix calculation at every element.
    options.pop('coupling_edw_teng')
    return line.twiss(**options, **kwargs)


def ip_twiss(line, reference):
    """Use the local synchronous momentum and preserve the IP response row order."""
    tw = line.twiss(**reference.twiss_kwargs)
    if not np.array_equal(tw.name, reference.twiss.name):
        raise ValueError('Observation ordering differs from nominal IP response')
    return tw


def prepare_radiating_line(path, *, start="septum.p"):
    """Prepare a private reload, accepting a saved Line or the nominal Environment."""
    loaded = xt.load(path, with_progress=False)
    line = loaded if isinstance(loaded, xt.Line) else loaded.z_p
    configure_radiating_line(line, start=start)
    tw = line.twiss(method='6d', radiation_method='full', chrom=False, steps_R_matrix=STEPS_R_MATRIX)
    return line, tw


def configure_radiating_line(line, *, start):
    """Preserve the fixed taper on corrected machines and compensate the clean reference."""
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
    line.compensate_radiation_energy_loss(co_guess=orbit.particle_on_co)
