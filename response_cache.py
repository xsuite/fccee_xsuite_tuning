"""Raw responses and weighted SVD factors for selected nominal optics points.

Only numerical arrays and JSON are saved, never optimizers or machine objects.
Each point is opened independently; the SVD factors use read-only memory maps.
"""

import json
from pathlib import Path

import numpy as np
from xdeps.optimize.matrixutils import SVD


REFERENCE_COLUMNS = ('s', 'betx', 'bety', 'alfx', 'alfy', 'mux', 'muy', 'dx', 'dpx', 'dy', 'dpy')


class CacheMismatchError(Exception):
    """The cache needs rebuilding; this is not a failed machine-correction trial."""


def response_layout(optimizer):
    """Observable order, knob order and scaling that define the weighted solve."""
    return dict(rows=list(optimizer.response.rows), columns=list(optimizer.response.columns),
        target_weights=[float(t.weight if t.weight is not None else 1.) for t in optimizer.targets],
        knob_weights=[float(v.weight if v.weight is not None else 1.) for v in optimizer.vary],
        targets_active=[bool(t.active) for t in optimizer.targets],
        knobs_active=[bool(v.active) for v in optimizer.vary])


def save_responses(directory, correction):
    """Save the six prepared optimizers and their nominal reference at one point."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    reference = correction.reference_twiss
    np.savez(directory / 'reference.npz', name=np.asarray(reference.name, dtype=str),
        **{key: np.asarray(reference[key]) for key in (*REFERENCE_COLUMNS, 'qx', 'qy')})
    metadata = {}
    for name, optimizer in correction.optimizers.items():
        response, svd = optimizer.response, optimizer.response.svd
        np.save(directory / f'{name}_matrix.npy', response.matrix)
        for key in ('U', 's', 'Vh'):
            np.save(directory / f'{name}_{key}.npy', getattr(svd, key))
        metadata[name] = dict(layout=response_layout(optimizer),
            rcond=svd.rcond, sing_val_cutoff=svd.sing_val_cutoff)
    (directory / 'responses.json').write_text(json.dumps(metadata, indent=2) + '\n')


class CachedResponses:
    """Responses at one optics point, checked against the caller's clean model."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / 'responses.json').read_text())

    def matrix(self, name):
        return np.load(self.directory / f'{name}_matrix.npy', mmap_mode='r')

    def check_reference(self, reference):
        with np.load(self.directory / 'reference.npz') as saved:
            matches = np.array_equal(reference.name, saved['name'])
            matches = matches and all(np.shape(reference[key]) == saved[key].shape
                and np.allclose(reference[key], saved[key], rtol=1e-10, atol=1e-12)
                for key in (*REFERENCE_COLUMNS, 'qx', 'qy'))
        if not matches:
            raise CacheMismatchError(f'Nominal optics differ from {self.directory}; rerun 100b.')

    def restore_svd(self, name, optimizer):
        """Attach saved factors without decomposition, after final weights are set.

        Xdeps currently exposes SVDs but has no public import API. Keep its cache
        bookkeeping here; weight/activation changes still invalidate it normally.
        """
        metadata = self.metadata[name]
        if response_layout(optimizer) != metadata['layout']:
            raise CacheMismatchError(f'{name} observables, knobs or weights changed; rerun 100b.')
        response = optimizer.response
        scaled = response._scaled()
        inputs = np.array(metadata['layout']['knobs_active'], dtype=bool)
        outputs = np.array(metadata['layout']['targets_active'], dtype=bool)
        svd = SVD(np.empty((0, 0)), rcond=metadata['rcond'])  # Empty constructor does not decompose.
        svd.matrix = scaled if inputs.all() and outputs.all() else scaled[outputs, :][:, inputs]
        svd.U, svd.s, svd.Vh = (np.load(self.directory / f'{name}_{key}.npy', mmap_mode='r')
                              for key in ('U', 's', 'Vh'))
        svd.empty = False
        svd.cond = np.inf if svd.s[-1] < 1e-16 else svd.s[0] / svd.s[-1]
        svd.rank = int(np.count_nonzero(svd.s > svd.s[0] * max(svd.matrix.shape) * np.finfo(svd.s.dtype).eps))
        svd.sing_val_cutoff = metadata['sing_val_cutoff']
        response._svd = svd
        response._svd_source = scaled
        response._svd_masks = (inputs.tobytes(), outputs.tobytes())


class OpticsResponseCache:
    """The saved subset, descending in beta*, with exact-point response lookup."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.points = json.loads((self.directory / 'points.json').read_text())
        self.beta_star_scales = np.array([point['beta_star_scale'] for point in self.points])
        if (not len(self.beta_star_scales) or self.beta_star_scales[-1] != 1.
                or not np.all(np.isfinite(self.beta_star_scales))
                or not np.all(np.diff(self.beta_star_scales) < 0)):
            raise CacheMismatchError('Cache points must descend to nominal beta* scale 1; rerun 100b.')

    def at(self, beta_star_scale):
        """Return saved responses, or None for an intermediate fallback point."""
        for point in self.points:
            if beta_star_scale == point['beta_star_scale']:
                return CachedResponses(self.directory / point['directory'])
        return None
