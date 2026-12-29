"""Shared machine preparation for commissioning and response-cache generation."""

from contextlib import contextmanager
import json
import logging
from pathlib import Path

import numpy as np
import xtrack as xt

from fccee_tuning.corrections import corr_orbit
from fccee_tuning.corrections import corr_optics
from fccee_tuning.corrections import corr_coupling
from fccee_tuning.corrections import corr_tune
from fccee_tuning.corrections import corr_chromaticity
from fccee_tuning.machine.error_recipe import install_errors
from fccee_tuning.machine.machine_layout import magnet_inventory, set_multipole_orders, sextupole_groups
from fccee_tuning.machine.correction_knobs import install_nonlinear_switch
from fccee_tuning.machine.optics import COMMISSIONING_START, STEPS_R_MATRIX, reference_twiss
from fccee_tuning.progress_log import save_json
from fccee_tuning.responses.response_cache import GLOBAL_RESPONSES, lattice_digest


logger = logging.getLogger(__name__)
TAPER_FIELDS = ('delta_taper', '_own_phase_taper')


def load_machine(input_file):
    """Load the uncycled lattice with radiation off."""
    env = xt.load(input_file)
    line = env.z_p
    line.configure_radiation(model=None)
    # Remove numerical overrides inherited from the optics-generation file.
    line.twiss_default.clear()
    return line


def install_correction_knobs(line):
    """Install the same zero trims on nominal and seeded machines before cycling."""
    logger.info('Installing correction knobs.')
    groups = None
    if 'tuning_errors' not in line.metadata:
        _, groups = magnet_inventory(line)
        set_multipole_orders(line, groups)
    sextupoles = sextupole_groups(line, groups)
    install_nonlinear_switch(line)  # Full strength for the squeeze; ramped by 101b.
    corr_orbit.install_orbit_knobs(line)
    corr_optics.install_optics_knobs(line)
    corr_coupling.install_coupling_knobs(line, groups=sextupoles)
    corr_tune.install_tune_knobs(line, families=['kqf2.p', 'kqd1.p'])
    corr_chromaticity.install_chromaticity_knobs(
        line, families=['ksf1.p', 'ksf2.p', 'ksd1.p', 'ksd2.p'])

    switches = line.metadata['correction_knobs']['switches']
    switches.update(
        optics='on_corr_optics', coupling='on_coupling_corr',
        tunes='on_tune_corr', chromaticity='on_chromaticity_corr')
    if 'tuning_errors' in line.metadata:
        switches['errors'] = 'on_errors'


def prepare_nominal_machine(input_file, *, start=COMMISSIONING_START):
    """Prepare a clean reference line with correction trims and ideal BPMs."""
    logger.info('Preparing nominal machine.')
    line = load_machine(input_file)
    if 'tuning_errors' in line.metadata or 'on_errors' in line.vars:
        raise ValueError('Nominal preparation requires a lattice without installed errors')
    install_correction_knobs(line)
    line.cycle(start)
    return line


def prepare_machine(input_file, *, seed, start=COMMISSIONING_START):
    """Prepare the commissioning line with seeded errors and zero trims."""
    logger.info('Preparing machine with error seed %d.', seed)
    line = load_machine(input_file)
    logger.info('Installing errors (seed %d).', seed)
    install_errors(line, seed=seed)
    install_correction_knobs(line)
    line.cycle(start)
    line.metadata['commissioning'] = dict(
        stage='prepared', lattice_file=str(input_file))
    logger.info('Machine prepared at %s.', start)
    return line


@contextmanager
def nominal_reference(line, *, delta_chrom):
    """Keep errors and corrections off for the reference Twiss and all response probes."""
    switches = line.metadata['correction_knobs']['switches']
    saved = {name: float(line[name]) for key, name in switches.items() if key != 'nonlinear'}
    try:
        line.set(dict.fromkeys(saved, 0.))
        if getattr(line, '_radiation_model', None) == 'mean':
            reference = reference_twiss(line, chrom=True, delta_chrom=delta_chrom)
        else:
            reference = line.twiss4d(chrom=True, delta_chrom=delta_chrom)
        yield reference
    finally:
        line.set(saved)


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
    """Resume a checkpoint with the same taper and origin as the correction reference."""
    line = xt.load(path, with_progress=False)
    expected = lattice_digest(Path(reference_dir)/GLOBAL_RESPONSES/'taper.json')
    if line.metadata.get('commissioning', {}).get('fixed_taper_sha256') != expected:
        raise ValueError('Checkpoint and correction references need the same fixed taper')
    if line.element_names[0] != start:
        raise ValueError(f'Checkpoint starts at {line.element_names[0]}, expected {start}')
    enable_mean_radiation(line)
    return line


def prepare_radiating_line(path, *, start=COMMISSIONING_START):
    """Prepare a private reload, accepting a saved Line or the nominal Environment."""
    loaded = xt.load(path, with_progress=False)
    line = loaded if isinstance(loaded, xt.Line) else loaded.z_p
    configure_radiating_line(line, start=start)
    twiss = line.twiss(method='6d', radiation_method='full', chrom=False, steps_R_matrix=STEPS_R_MATRIX)
    return line, twiss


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
