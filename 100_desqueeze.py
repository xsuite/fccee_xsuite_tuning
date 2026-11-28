"""Make a clean large-beta optics for beta-squeeze studies.

Mirror notebook_04_optional_larger_ip_beta from the CAS November 2026 tutorial:
match the two halves of the experimental straight, then restore the nominal
tunes and chromaticities. Keep the input lattice's magnet models. Run in 4D
without radiation; no errors or correction circuits are installed here.

Settings and intermediate Twiss tables/optimizers remain available for
interactive inspection. The saved environment includes independent left/right
matching circuits; load either strength file into it to switch optics.
"""

import json
from pathlib import Path

import numpy as np
import xtrack as xt

from squeeze_optics import (IPS, IP, START, END, KNOBS_LEFT, KNOBS_RIGHT,
                            OPTICS_KNOBS, match_beta_optics)


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'fccee_z_lcc.json'
OUTPUT_DIR = HERE / 'analysis' / 'desqueeze'
BETA_FACTOR = 5.
MAX_BETX_RIGHT = 2000.  # m
DELTA_CHROM = 1e-6

env = xt.load(INPUT)
line = env.fccee_p_ring
line.configure_radiation(model=None)

# Resolve the small vertical beam at the IP, as in the tutorial preparation.
beta_gamma = line.particle_ref.beta0[0] * line.particle_ref.gamma0[0]
line.twiss_default.update(
    nemitt_x=0.71e-9 * beta_gamma,
    nemitt_y=2.1e-12 * beta_gamma,
    step_W_sigma=0.001,
    steps_R_matrix=dict(dx=1e-8, dpx=1e-9, dy=1e-10, dpy=1e-10,
                        dzeta=1e-4, ddelta=1e-5),
)

# Separate the right matching quadrupoles, retaining the nominal strengths.
# Shared family knobs apply the same matching change at all four IPs.
for family in ['qd8m', 'qf9m', 'qd10m']:
    env[f'k{family}r'] = env[f'k{family}']
    env.set([f'{family}.{ii}' for ii in [0, 2, 4, 6]], k1=f'k{family}r')

nominal_strengths = {name: float(env[name]) for name in OPTICS_KNOBS}
tw0 = line.twiss4d(delta_chrom=DELTA_CHROM)
matched = match_beta_optics(line, tw0, BETA_FACTOR,
    max_betx_right=MAX_BETX_RIGHT, delta_chrom=DELTA_CHROM)
opt_left, opt_right = matched['opt_left'], matched['opt_right']
opt_tunes, opt_chroma = matched['opt_tunes'], matched['opt_chroma']
tw_local = matched['tw_local']

# Restoring tunes slightly perturbs the IP betas: check the periodic ring.
tw = matched['tw']
np.testing.assert_allclose(tw.rows[IPS].betx / tw0.rows[IPS].betx,
                           BETA_FACTOR, rtol=5e-3)
np.testing.assert_allclose(tw.rows[IPS].bety / tw0.rows[IPS].bety,
                           BETA_FACTOR, rtol=5e-3)
np.testing.assert_allclose([tw.qx, tw.qy], [tw0.qx, tw0.qy], atol=1e-8, rtol=0)
np.testing.assert_allclose([tw.dqx, tw.dqy], [tw0.dqx, tw0.dqy], atol=1e-3, rtol=0)
assert tw.rows[IP:END].betx.max() < MAX_BETX_RIGHT

print('Nominal IP optics:')
print(tw0.rows[IPS].cols['betx bety alfx alfy'])
print('Desqueezed IP optics:')
print(tw.rows[IPS].cols['betx bety alfx alfy'])
print('Nominal / desqueezed tunes:', (tw0.qx, tw0.qy), (tw.qx, tw.qy))
print('Nominal / desqueezed chromaticities:', (tw0.dqx, tw0.dqy), (tw.dqx, tw.dqy))
print('Maximum horizontal beta in right half [m]:', tw.rows[IP:END].betx.max())

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
for filename, values in [
    ('optics_nominal.json', nominal_strengths),
    ('optics_desqueezed.json', {name: float(env[name]) for name in OPTICS_KNOBS}),
]:
    (OUTPUT_DIR / filename).write_text(json.dumps(values, indent=2) + '\n')
env.to_json(OUTPUT_DIR / 'fccee_z_lcc_desqueezed.json')
print(f'Saved lattice and strength files in {OUTPUT_DIR}')
