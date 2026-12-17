"""Repeat minimal correction and three transmission schemes; edit constants here."""
from pathlib import Path
from transmission_campaign import Campaign

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / 'experiments/transmission_campaign_20261217'
BASE_CONFIGURATION = HERE / 'experiments/transmission_132504_hybrid_n050/configuration.json'
FIRST_NEW_SEED = 132602  # Seed 132601 was started immediately and is adopted from jobs/.
TRACKING_JOBS = 3
PREPARE_AHEAD = 1
POLL_SECONDS = 15

if __name__ == '__main__':
    Campaign(HERE, OUTPUT_DIR, BASE_CONFIGURATION, FIRST_NEW_SEED,
             tracking_slots=TRACKING_JOBS, prepare_ahead=PREPARE_AHEAD).run(POLL_SECONDS)
