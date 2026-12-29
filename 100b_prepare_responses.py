"""Prepare reusable responses/SVDs at eleven saved nominal optics points.

Loads and prepares its own machine. No threading, measurement noise or
correction is applied. The cache is shared across machine-error seeds; 101
loads one point at a time. Edit the shared configuration in commissioning_settings.py.
"""

import gc
import json
import logging
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from fccee_tuning.commissioning.commissioning_correction import CommissioningCorrection
from fccee_tuning.commissioning.commissioning_settings import make_commissioning_settings
from fccee_tuning.machine.machine_preparation import (
    nominal_reference, prepare_fixed_taper, prepare_nominal_machine)
from fccee_tuning.machine.optics import COMMISSIONING_START, OpticsScan, global_metadata, save_twiss
from fccee_tuning.responses.response_cache import GLOBAL_RESPONSES, lattice_digest, save_responses


HERE = Path(__file__).resolve().parent
REFERENCE_DIR = HERE / 'experiments' / 'minimal_reference'
INPUT = REFERENCE_DIR / 'optics' / 'fccee_z_lcc_nominal.json'
START = COMMISSIONING_START
OPTICS_DIR = REFERENCE_DIR / 'optics'
OUTPUT_DIR = REFERENCE_DIR / GLOBAL_RESPONSES
OPTICS_INDICES = (49, 44, 39, 34, 29, 24, 19, 14, 9, 4, 0)  # Descending beta*, including both endpoints.
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s: %(message)s', datefmt='%H:%M:%S')
logging.getLogger('xdeps').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
settings = make_commissioning_settings()
measurement_rngs = SimpleNamespace(orbit=None, coupling=None, phase=None)

# Prepare the lattice and load the matched nominal strengths.
started = perf_counter()
line = prepare_nominal_machine(INPUT, start=START)
digest = lattice_digest(INPUT)
optics_scan = OpticsScan(OPTICS_DIR)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
line.set(optics_scan.strengths(1.))
prepare_fixed_taper(line, OUTPUT_DIR, digest)
taper_digest = lattice_digest(OUTPUT_DIR/'taper.json')
# Publish the point index only after every point has been saved successfully.
(OUTPUT_DIR / 'points.json').unlink(missing_ok=True)
points = []

# Prepare one clean response model at a time, without correcting the machine.
for index in reversed(OPTICS_INDICES):
    point_started = perf_counter()
    beta_star_scale = float(optics_scan.beta_star_scales[index])
    directory = Path(optics_scan.files[index]).stem
    logger.info('Preparing beta* scale %.8f (%s).', beta_star_scale, directory)
    strengths = optics_scan.strengths(beta_star_scale)
    line.set(strengths)
    with nominal_reference(line, delta_chrom=settings.chromaticity.delta_chrom) as reference_twiss:
        combined_correction = CommissioningCorrection(
            line=line, reference_twiss=reference_twiss, settings=settings, measurement_rngs=measurement_rngs)
    save_responses(OUTPUT_DIR / directory, combined_correction)
    save_twiss(OUTPUT_DIR / directory / 'optics.npz', reference_twiss,
               metadata=global_metadata(digest, START, strengths, settings, taper_digest=taper_digest))
    points.insert(0, dict(beta_star_scale=beta_star_scale, directory=directory))
    logger.info('Saved %s in %.1f s.', OUTPUT_DIR / directory, perf_counter()-point_started)
    combined_correction = None
    gc.collect()

# 101 uses this index to snap adaptive beta proposals and load their responses.
(OUTPUT_DIR / 'points.json').write_text(json.dumps(points, indent=2) + '\n')
logger.info('Saved %d response points in %.1f s: %s', len(points), perf_counter()-started, OUTPUT_DIR)
