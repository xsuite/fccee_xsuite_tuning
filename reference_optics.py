"""Numerical reference optics shared by the preparation scripts and commissioning."""

import hashlib
import json
from pathlib import Path

import numpy as np
import xtrack as xt

from radiation_tools import RADIATION_METHOD, STEPS_R_MATRIX


TWISS_COLUMNS = 's x px y py zeta delta betx bety alfx alfy mux muy dx dpx dy dpy f1001 f1010'.split()


def lattice_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_twiss(path, twiss, *, metadata, chromaticity=None):
    """Store the columns used for targets and response scaling, without a live line."""
    path = Path(path)
    data = {key: np.asarray(twiss[key]) for key in TWISS_COLUMNS}
    data['name'] = np.asarray(twiss.name, dtype=str)
    for key in ('qx', 'qy', 'qs', 'line_length', 'c_minus', 'c_minus_re_0', 'c_minus_im_0'):
        if key in twiss:
            data[key] = twiss[key]
    if chromaticity is not None:
        data.update(dqx=chromaticity.dqx, dqy=chromaticity.dqy)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, metadata=json.dumps(metadata, allow_nan=False), **data)
    temporary.replace(path)


def load_twiss(path, *, metadata):
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(str(saved['metadata'])) != metadata:
            raise ValueError(f'Incompatible nominal optics in {path}')
        data = {}
        for name in saved.files:
            if name == 'metadata':
                continue
            values = saved[name]
            if name != 'name' and not np.all(np.isfinite(values)):
                raise ValueError(f'Nonfinite nominal {name} in {path}')
            data[name] = values.item() if values.ndim == 0 else values
    if ('name' not in data or np.ndim(data['name']) != 1 or not len(data['name'])
            or any(np.shape(data.get(key)) != data['name'].shape for key in TWISS_COLUMNS)):
        raise ValueError(f'Incomplete nominal optics columns in {path}')
    required = ('qx', 'qy', 'dqx', 'dqy') if 'delta_chrom' in metadata else ('qx', 'qy', 'qs')
    if any(key not in data or np.ndim(data[key]) for key in required):
        raise ValueError(f'Missing nominal tunes or chromaticity in {path}')
    return xt.TwissTable(data, col_names=[k for k, v in data.items() if np.ndim(v)], periodic=True)


def global_metadata(digest, start, strengths, settings, *, taper_digest=None):
    data = dict(lattice=digest, start=start, strengths=strengths, xtrack=xt.__version__,
                delta_chrom=settings.chromaticity.delta_chrom)
    if taper_digest is not None:
        data.update(taper=taper_digest, radiation_method=RADIATION_METHOD,
                    reference_method='6d', correction_method='5d', steps_R_matrix=STEPS_R_MATRIX)
    return data
