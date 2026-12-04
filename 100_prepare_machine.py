"""Prepare the machine with full errors and zero correction trims.

Run from any directory with Xsuite installed. No correction or closed-orbit
search on the erroneous machine is performed. Settings and intermediate
objects are kept at module scope for interactive inspection.
"""

from pathlib import Path

import xtrack as xt

import corr_orbit
import corr_optics
import corr_coupling
import corr_tune
import corr_chromaticity
import corr_chromatic_coupling
from error_recipe import install_errors
from correction_workflow import install_nonlinear_switch


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'large_beta_optics' / 'optics' / 'fccee_z_lcc_nominal.json'
OUTPUT = HERE / 'experiments' / 'commissioning' / 'prepared.json'
SEED = 12345
START = 'septum.p'

env = xt.load(INPUT)
line = env.z_p
line.configure_radiation(model=None)
# Remove numerical overrides inherited from the optics-generation file.
line.twiss_default.clear()

install_errors(line, seed=SEED)
install_nonlinear_switch(line)  # Stays at one throughout commissioning.
corr_orbit.install_orbit_knobs(line)
corr_optics.install_optics_knobs(line)
corr_coupling.install_coupling_knobs(line)
corr_chromatic_coupling.install_chromatic_coupling_knobs(line)
corr_tune.install_tune_knobs(line, families=['kqf2.p', 'kqd1.p'])
corr_chromaticity.install_chromaticity_knobs(
    line, families=['ksf1.p', 'ksf2.p', 'ksd1.p', 'ksd2.p'])

line.metadata['correction_knobs']['switches'].update(
    optics='on_corr_optics', coupling='on_coupling_corr',
    tunes='on_tune_corr', chromaticity='on_chromaticity_corr', errors='on_errors')

line.cycle(START)

line.metadata['commissioning'] = dict(
    stage='prepared', lattice_file=str(INPUT))
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
line.to_json(OUTPUT)
print('Error seed:', SEED)
print('Saved', OUTPUT)
