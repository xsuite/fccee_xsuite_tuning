"""Prepare reusable responses/SVDs at eleven saved nominal optics points.

Run after 100_prepare_machine.py. No threading, measurement noise or correction
is applied. The cache is shared across machine-error seeds; 101 loads one point
at a time. Edit the shared configuration in commissioning_settings.py.
"""

import gc
import json
import logging
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import xtrack as xt

from commissioning_correction import CommissioningCorrection
from commissioning_settings import make_commissioning_settings
from optics_scan import OpticsScan
from response_cache import save_responses


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'prepared.json'
OPTICS_DIR = HERE / 'large_beta_optics' / 'optics'
OUTPUT_DIR = HERE / 'experiments' / 'response_cache'
OPTICS_INDICES = (49, 44, 39, 34, 29, 24, 19, 14, 9, 4, 0)  # Descending beta*, including both endpoints.
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s: %(message)s', datefmt='%H:%M:%S')
logging.getLogger('xdeps').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
settings = make_commissioning_settings()
measurement_rngs = SimpleNamespace(orbit=None, coupling=None, phase=None)

# Load the prepared lattice and the matched nominal strengths.
started = perf_counter()
line = xt.load(INPUT)
optics_scan = OpticsScan(OPTICS_DIR)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# Publish the point index only after every point has been saved successfully.
(OUTPUT_DIR / 'points.json').unlink(missing_ok=True)
points = []

# Prepare one clean response model at a time, without correcting the machine.
for index in OPTICS_INDICES:
    beta_star_scale = float(optics_scan.beta_star_scales[index])
    directory = Path(optics_scan.files[index]).stem
    logger.info('Preparing beta* scale %.8f (%s).', beta_star_scale, directory)
    line.set(optics_scan.strengths(beta_star_scale))
    combined_correction = CommissioningCorrection(line, settings=settings,
        measurement_rngs=measurement_rngs)
    save_responses(OUTPUT_DIR / directory, combined_correction)
    points.append(dict(beta_star_scale=beta_star_scale, directory=directory))
    logger.info('Saved %s.', OUTPUT_DIR / directory)
    combined_correction = None
    gc.collect()

# 101 uses this index to snap adaptive beta proposals and load their responses.
(OUTPUT_DIR / 'points.json').write_text(json.dumps(points, indent=2) + '\n')
logger.info('Saved %d response points in %.1f s: %s', len(points), perf_counter()-started, OUTPUT_DIR)
