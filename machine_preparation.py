"""Shared machine preparation for commissioning and response-cache generation."""

import logging

import xtrack as xt

import corr_orbit
import corr_optics
import corr_coupling
import corr_tune
import corr_chromaticity
from error_recipe import install_errors
from machine_layout import magnet_inventory, set_multipole_orders, sextupole_groups
from correction_knobs import install_nonlinear_switch


logger = logging.getLogger(__name__)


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


def prepare_nominal_machine(input_file, *, start='septum.p'):
    """Prepare a clean reference line with correction trims and ideal BPMs."""
    logger.info('Preparing nominal machine.')
    line = load_machine(input_file)
    if 'tuning_errors' in line.metadata or 'on_errors' in line.vars:
        raise ValueError('Nominal preparation requires a lattice without installed errors')
    install_correction_knobs(line)
    line.cycle(start)
    return line


def prepare_machine(input_file, *, seed, start='septum.p'):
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
