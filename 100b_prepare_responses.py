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

from machine_preparation import prepare_nominal_machine
from commissioning_correction import CommissioningCorrection
from commissioning_settings import make_commissioning_settings
from optics_scan import OpticsScan
from response_cache import CachedResponses, save_responses
from reference_optics import global_metadata, lattice_digest, save_twiss
from commissioning_radiation import (GLOBAL_RESPONSES, apply_fixed_taper,
                                     prepare_fixed_taper, reference_twiss)


HERE = Path(__file__).resolve().parent
REFERENCE_DIR = HERE / 'experiments' / 'minimal_reference'
INPUT = REFERENCE_DIR / 'optics' / 'fccee_z_lcc_nominal.json'
START = 'septum.p'
REFERENCES_ONLY = False  # Refresh the optics of an existing compatible response grid.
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
if REFERENCES_ONLY:
    apply_fixed_taper(line, OUTPUT_DIR, digest)
else:
    prepare_fixed_taper(line, OUTPUT_DIR, digest)
taper_digest = lattice_digest(OUTPUT_DIR/'taper.json')
# Publish the point index only after every point has been saved successfully.
if not REFERENCES_ONLY:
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
    if REFERENCES_ONLY:
        reference = reference_twiss(line, chrom=True, delta_chrom=settings.chromaticity.delta_chrom)
        CachedResponses(OUTPUT_DIR / directory).check_reference(reference)
        chromaticity = reference
    else:
        combined_correction = CommissioningCorrection(line, settings=settings,
            measurement_rngs=measurement_rngs)
        save_responses(OUTPUT_DIR / directory, combined_correction)
        reference = combined_correction.reference_twiss
        chromaticity = combined_correction.chromaticity_optimizer.reference
    save_twiss(OUTPUT_DIR / directory / 'optics.npz', reference, chromaticity=chromaticity,
               metadata=global_metadata(digest, START, strengths, settings, taper_digest=taper_digest))
    points.insert(0, dict(beta_star_scale=beta_star_scale, directory=directory))
    logger.info('Saved %s in %.1f s.', OUTPUT_DIR / directory, perf_counter()-point_started)
    combined_correction = None
    gc.collect()

# 101 uses this index to snap adaptive beta proposals and load their responses.
if not REFERENCES_ONLY:
    (OUTPUT_DIR / 'points.json').write_text(json.dumps(points, indent=2) + '\n')
logger.info('Saved %d response points in %.1f s: %s', len(points), perf_counter()-started, OUTPUT_DIR)
