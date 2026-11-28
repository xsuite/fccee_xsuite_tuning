"""Install errors and correction knobs on the desqueezed optics from 100.

Use the same recipe, seed and correction circuits as 000 and 001. Save the
uncorrected machine with errors and nonlinear strengths fully on, then check
4D Twiss with chrom=False. No error or sextupole ramp is applied.
"""

from pathlib import Path

import numpy as np
import xtrack as xt

import corr_orbit
import corr_optics
import corr_coupling
import corr_tune
import corr_chromaticity
import corr_second_order_chrom
from correction_workflow import install_nonlinear_switch
from error_recipe import install_errors


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'analysis' / 'desqueeze' / 'fccee_z_lcc_desqueezed.json'
OUTPUT = HERE / 'analysis' / 'desqueeze' / 'fccee_z_lcc_desqueezed_errors.json'
SEED = 12345
TUNE_KNOBS = ['kqf2', 'kqd1']
IPS = ['ipa', 'ipd', 'ipg', 'ipj']

env = xt.load(INPUT)
line = env.fccee_p_ring
line.configure_radiation(model=None)
tw0 = line.twiss4d(chrom=False)

# As in 000, retain the input magnet models and integration settings.
install_errors(line, seed=SEED)

# As in 001, install all circuits with zero trims. Keep nonlinear strengths on.
install_nonlinear_switch(line)
corr_orbit.install_orbit_knobs(line)
corr_orbit.install_tapering_orbit_knobs(line)
corr_optics.install_optics_knobs(line)
corr_coupling.install_coupling_knobs(line)
corr_tune.install_tune_knobs(line, families=TUNE_KNOBS)
corr_chromaticity.install_chromaticity_knobs(line)
corr_second_order_chrom.install_second_order_chrom_knobs(line)
circuits = line.metadata['correction_knobs']
circuits['switches'].update(
    optics='on_corr_optics', coupling='on_coupling_corr',
    tunes='on_tune_corr', errors='on_errors',
)
line['on_errors'] = 1.
line['on_nonlinear'] = 1.

# Save even if the uncorrected machine has no convergent periodic Twiss.
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
line.to_json(OUTPUT, indent=None)
print(f'Saved {OUTPUT}')
print('Error counts:', line.metadata['tuning_errors']['counts'])
print('Clean tunes:', tw0.qx, tw0.qy)

tw = None
twiss_error = None
try:
    tw = line.twiss4d(chrom=False)
except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
    twiss_error = err
    print(f'Full-error Twiss failed: {type(err).__name__}: {err}')
else:
    print('Full-error 4D Twiss converged (chrom=False).')
    print('Tunes:', tw.qx, tw.qy)
    print(tw.rows[IPS].cols['betx bety alfx alfy x y'])
    print('Maximum |closed orbit| [m]:',
          'x =', np.max(np.abs(tw.x)), 'y =', np.max(np.abs(tw.y)))
