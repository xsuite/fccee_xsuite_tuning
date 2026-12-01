"""Prepare the high-beta machine for threading, with full errors and zero trims.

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
from error_recipe import install_errors
from correction_workflow import install_nonlinear_switch


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'large_beta_optics' / 'optics' / 'fccee_z_lcc_nominal.json'
OPTICS = HERE / 'large_beta_optics' / 'optics' / 'optics_049.json'
OUTPUT = HERE / 'commissioning' / 'prepared.json'
SEED = 12345
STEPS_R_MATRIX = dict(dx=1e-8, dpx=1e-9, dy=1e-10, dpy=1e-10,
                      dzeta=1e-4, ddelta=1e-5)

env = xt.load(INPUT)
env.vars.load(OPTICS)
line = env.z_p
line.configure_radiation(model=None)
# Remove defaults inherited from the optics-generation file; pass settings explicitly.
line.twiss_default.clear()

# Persist RF suppression in the saved machine while retaining voltage expressions.
line['on_rf'] = 0.
cavities = line.get_table().rows.match(element_type='Cavity').env_name
for name in cavities:
    line.ref[name].voltage *= line.ref['on_rf']

install_errors(line, seed=SEED)
install_nonlinear_switch(line)  # Stays at one throughout commissioning.
corr_orbit.install_orbit_knobs(line)
corr_optics.install_optics_knobs(line)
corr_coupling.install_coupling_knobs(line)
corr_tune.install_tune_knobs(line, families=['kqf2.p', 'kqd1.p'])
corr_chromaticity.install_chromaticity_knobs(
    line, families=['ksf1.p', 'ksf2.p', 'ksd1.p', 'ksd2.p'])

line.metadata['correction_knobs']['switches'].update(
    optics='on_corr_optics', coupling='on_coupling_corr',
    tunes='on_tune_corr', chromaticity='on_chromaticity_corr', errors='on_errors')

# Check only the clean optics. Full errors are restored before saving.
beta_gamma = line.particle_ref.beta0[0] * line.particle_ref.gamma0[0]
line['on_errors'] = 0.
try:
    reference_twiss = line.twiss4d(
        chrom=False, delta0=0., steps_R_matrix=STEPS_R_MATRIX,
        nemitt_x=0.71e-9 * beta_gamma, nemitt_y=2.1e-12 * beta_gamma,
        step_W_sigma=0.001)
finally:
    line['on_errors'] = 1.

line.metadata['commissioning'] = dict(
    stage='prepared', lattice_file=str(INPUT), optics_file=str(OPTICS))
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
line.to_json(OUTPUT)
print('Clean high-beta optics:')
reference_twiss.rows[['ipa', 'ipd', 'ipg', 'ipj']].cols['betx bety'].show()
print('Error seed:', SEED)
print('Saved', OUTPUT)
