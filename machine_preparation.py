"""Shared machine preparation for commissioning and response-cache generation."""

import logging

import xtrack as xt

import corr_orbit
import corr_optics
import corr_coupling
import corr_tune
import corr_chromaticity
from error_recipe import install_errors
from correction_workflow import install_nonlinear_switch


logger = logging.getLogger(__name__)


def prepare_machine(input_file, *, seed, start='septum.p'):
    """Load the lattice, install seeded errors and zero correction trims, and cycle.

    Returns the line in memory, with radiation off and full error/nonlinear
    strength. No orbit search, correction, or intermediate file is produced.
    """
    logger.info('Preparing machine with error seed %d.', seed)
    env = xt.load(input_file)
    line = env.z_p
    line.configure_radiation(model=None)
    # Remove numerical overrides inherited from the optics-generation file.
    line.twiss_default.clear()

    logger.info('Installing errors (seed %d).', seed)
    install_errors(line, seed=seed)

    logger.info('Installing correction knobs.')
    install_nonlinear_switch(line)  # Full strength for the squeeze; ramped by 101b.
    corr_orbit.install_orbit_knobs(line)
    corr_optics.install_optics_knobs(line)
    corr_coupling.install_coupling_knobs(line)
    corr_tune.install_tune_knobs(line, families=['kqf2.p', 'kqd1.p'])
    corr_chromaticity.install_chromaticity_knobs(
        line, families=['ksf1.p', 'ksf2.p', 'ksd1.p', 'ksd2.p'])

    line.metadata['correction_knobs']['switches'].update(
        optics='on_corr_optics', coupling='on_coupling_corr',
        tunes='on_tune_corr', chromaticity='on_chromaticity_corr', errors='on_errors')

    line.cycle(start)

    line.metadata['commissioning'] = dict(
        stage='prepared', lattice_file=str(input_file))
    logger.info('Machine prepared at %s.', start)
    return line
