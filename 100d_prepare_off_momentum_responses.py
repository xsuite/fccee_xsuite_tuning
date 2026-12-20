"""Prepare reusable normal-quadrupole off-momentum responses (three workers).

Run only if enabling RUN_OFF_MOMENTUM_OPTICS in 101. All settings are constants.
No error seeds or beam-beam lenses are used to build these matrices.
"""
from pathlib import Path
import logging
from corr_ip import IPSettings
from corr_off_momentum_optics import NormalOpticsSettings,prepare_normal_responses

REFERENCE_DIR=Path(__file__).resolve().parent/'experiments/minimal_reference'
SETTINGS=NormalOpticsSettings(response_workers=3)
IP_SETTINGS=IPSettings(waist_alpha_tolerance=.03,c_minus_tolerance=5e-4)
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s: %(message)s')
logging.getLogger('xdeps').setLevel(logging.WARNING)
prepare_normal_responses(REFERENCE_DIR,settings=SETTINGS,ip_settings=IP_SETTINGS)
