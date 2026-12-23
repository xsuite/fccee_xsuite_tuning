"""Prepare shared IP response matrices once, without rebuilding global caches.

Edit constants here. 101 only loads compatible matrices; it never calls this
preparation implicitly. No response probes on an error seed are needed.
"""
from pathlib import Path
import logging
from time import perf_counter
from corr_ip import prepare_ip_responses
from corr_joint_ip import commissioning_ip_settings
from ip_references import save_ip_references

REFERENCE_DIR = Path(__file__).resolve().parent/'experiments/minimal_reference'
USE_JOINT_IP = True  # Match 101. False also prepares the separate on-momentum skew matrix.
SETTINGS = commissioning_ip_settings(joint=USE_JOINT_IP)

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s: %(message)s')
    logging.getLogger('xdeps').setLevel(logging.WARNING)
    started = perf_counter()
    clean, responses, definitions = prepare_ip_responses(
        REFERENCE_DIR, settings=SETTINGS, joint=USE_JOINT_IP)
    save_ip_references(clean, responses, definitions, settings=SETTINGS, joint=USE_JOINT_IP)
    logging.info('Shared IP responses ready in %.1f s',perf_counter()-started)
