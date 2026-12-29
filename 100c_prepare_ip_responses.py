"""Prepare shared IP response matrices once, without rebuilding global caches.

Edit constants here. 101 only loads compatible matrices; it never calls this
preparation implicitly. No response probes on an error seed are needed.
"""
from pathlib import Path
import logging
from time import perf_counter
from fccee_tuning.commissioning.commissioning_settings import commissioning_ip_settings
from fccee_tuning.responses.ip_references import prepare_ip_responses

REFERENCE_DIR = Path(__file__).resolve().parent/'experiments/minimal_reference'
SETTINGS = commissioning_ip_settings()

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s: %(message)s')
    logging.getLogger('xdeps').setLevel(logging.WARNING)
    started = perf_counter()
    prepare_ip_responses(REFERENCE_DIR, settings=SETTINGS)
    logging.info('Shared IP responses ready in %.1f s',perf_counter()-started)
