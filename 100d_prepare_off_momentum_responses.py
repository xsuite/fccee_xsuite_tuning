"""Prepare reusable normal-quadrupole off-momentum responses (three workers).

The default 101 workflow uses this cache after joint skew correction.
No error seeds or beam-beam lenses are used to build these matrices.
"""
from pathlib import Path
import logging
from time import perf_counter
from corr_joint_ip import commissioning_ip_settings
from corr_off_momentum_optics import NormalOpticsSettings,prepare_normal_responses
from ip_references import save_normal_references

REFERENCE_DIR=Path(__file__).resolve().parent/'experiments/minimal_reference'
SETTINGS=NormalOpticsSettings(response_workers=3)
IP_SETTINGS=commissioning_ip_settings()
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s: %(message)s')
logging.getLogger('xdeps').setLevel(logging.WARNING)
started = perf_counter()
clean, spec, response, path = prepare_normal_responses(
    REFERENCE_DIR, settings=SETTINGS, ip_settings=IP_SETTINGS)
save_normal_references(clean, spec, settings=SETTINGS, ip_settings=IP_SETTINGS)
logging.info('Normal response ready in %.1f s', perf_counter()-started)
