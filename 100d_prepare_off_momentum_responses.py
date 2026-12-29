"""Prepare reusable normal-quadrupole off-momentum responses (three workers).

The default 101 workflow uses this cache after chromatic Dy and coupling correction.
No error seeds or beam-beam lenses are used to build these matrices.
"""
from pathlib import Path
import logging
from time import perf_counter
from fccee_tuning.commissioning.commissioning_settings import commissioning_ip_settings
from fccee_tuning.corrections.corr_chromatic_optics import ChromaticOpticsSettings
from fccee_tuning.responses.ip_references import prepare_chromatic_optics_responses

REFERENCE_DIR = Path(__file__).resolve().parent/'experiments/minimal_reference'
SETTINGS = ChromaticOpticsSettings(response_workers=3)
IP_SETTINGS = commissioning_ip_settings()

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s: %(message)s')
    logging.getLogger('xdeps').setLevel(logging.WARNING)
    started = perf_counter()
    prepare_chromatic_optics_responses(REFERENCE_DIR, settings=SETTINGS, ip_settings=IP_SETTINGS)
    logging.info('Chromatic optics response ready in %.1f s', perf_counter()-started)
