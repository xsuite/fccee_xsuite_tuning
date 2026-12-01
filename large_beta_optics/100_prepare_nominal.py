"""Prepare the local LCC_108.4.0 Z lattice for a continuous beta increase.

Keep exact nominal strengths and separate the right matching families.
The subsequent scan matches every point from the previous accepted strengths.
"""

import json
from pathlib import Path

import xtrack as xt

from squeeze_optics import OPTICS_KNOBS


HERE = Path(__file__).resolve().parent
LATTICE_DIR = HERE.parent / 'lattice'
INPUT = LATTICE_DIR / 'fccee.json'
OUTPUT_DIR = HERE / 'optics'

env = xt.load(INPUT)
env.vars.load(LATTICE_DIR / 'optics_z.json')
line = env.z_p
assert not any('solenoid' in type(env[n]).__name__.lower()
               for n in line.element_names), 'Expected the lattice without solenoids'
line.configure_radiation(model=None)

# Resolve the small vertical beam at the IP.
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
    env[f'k{family}r.p'] = env[f'k{family}.p']
    env.set([f'{family}.{ii}.p' for ii in [0, 2, 4, 6]], k1=f'k{family}r.p')

nominal_strengths = {name: float(env[name]) for name in OPTICS_KNOBS}
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / 'optics_nominal.json').write_text(
    json.dumps(nominal_strengths, indent=2, allow_nan=False) + '\n')
env.to_json(OUTPUT_DIR / 'fccee_z_lcc_nominal.json')
print(f'Saved nominal lattice and strengths in {OUTPUT_DIR}')
