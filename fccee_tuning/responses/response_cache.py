"""Global and IP response matrices, metadata and reusable Xdeps SVD factors.

Only numerical arrays and JSON are saved, never optimizers or machine objects.
Each point is opened independently; the SVD factors use read-only memory maps.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from xdeps import ResponseMismatchError as CacheMismatchError

from fccee_tuning.machine.optics import global_metadata, load_twiss


GLOBAL_RESPONSES = 'global_responses_5d'
REFERENCE_COLUMNS = ('s', 'betx', 'bety', 'alfx', 'alfy', 'mux', 'muy', 'dx', 'dpx', 'dy', 'dpy')


def save_responses(directory, correction):
    """Save the six prepared optimizers and their nominal reference at one point."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    reference_twiss = correction.reference_twiss
    np.savez(directory / 'reference.npz', name=np.asarray(reference_twiss.name, dtype=str),
        **{key: np.asarray(reference_twiss[key]) for key in (*REFERENCE_COLUMNS, 'qx', 'qy')})
    save_optimizer_responses(directory, correction.optimizers)


def save_optimizer_responses(directory, optimizers):
    """Publish the physical matrices, layouts and weighted Xdeps factors."""
    metadata = {}
    for name, optimizer in optimizers.items():
        data = optimizer.response.to_dict(include_svd=True)
        matrix = data.pop('matrix')
        np.save(directory / f'{name}_matrix.npy', matrix)
        for key in ('U', 's', 'Vh'):
            np.save(directory / f'{name}_{key}.npy', data['svd'].pop(key))
        metadata[name] = data
    (directory / 'responses.json').write_text(json.dumps(metadata, indent=2) + '\n')


class CachedResponses:
    """Responses at one optics point, checked against the caller's clean model."""

    def __init__(self, directory, *, reference_twiss=None):
        self.directory = Path(directory)
        self.reference_twiss = reference_twiss
        self.metadata = json.loads((self.directory / 'responses.json').read_text())

    def __getitem__(self, name):
        """Load one portable Xdeps response, including its memory-mapped SVD."""
        data = deepcopy(self.metadata[name])
        data['matrix'] = np.load(self.directory / f'{name}_matrix.npy', mmap_mode='r')
        for key in ('U', 's', 'Vh'):
            data['svd'][key] = np.load(self.directory / f'{name}_{key}.npy', mmap_mode='r')
        return data

    def check_reference(self, reference_twiss):
        with np.load(self.directory / 'reference.npz') as saved:
            matches = np.array_equal(reference_twiss.name, saved['name'])
            matches = matches and all(np.shape(reference_twiss[key]) == saved[key].shape
                and np.allclose(reference_twiss[key], saved[key], rtol=1e-10, atol=1e-12)
                for key in (*REFERENCE_COLUMNS, 'qx', 'qy'))
        if not matches:
            raise CacheMismatchError(f'Nominal optics differ from {self.directory}; rerun 100b.')


class OpticsResponseCache:
    """Load nominal references and responses at prepared beta* scales."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.references = {}
        self.points = json.loads((self.directory / 'points.json').read_text())
        self.beta_star_scales = np.array([point['beta_star_scale'] for point in self.points])
        if (not len(self.beta_star_scales) or self.beta_star_scales[-1] != 1.
                or not np.all(np.isfinite(self.beta_star_scales))
                or not np.all(np.diff(self.beta_star_scales) < 0)):
            raise CacheMismatchError('Cache points must descend to nominal beta* scale 1; rerun 100b.')

    def load_references(self, input_file, start, optics_scan, settings):
        """Check the small reference tables upfront. Keep the large matrices on disk."""
        digest = lattice_digest(input_file)
        self.lattice_digest = digest
        taper = self.directory/'taper.json'
        taper_digest = lattice_digest(taper) if taper.is_file() else None
        references = {}
        for point in self.points:
            beta = point['beta_star_scale']
            directory = self.directory / point['directory']
            metadata = global_metadata(digest, start, optics_scan.strengths(beta), settings,
                                       taper_digest=taper_digest)
            path = directory / 'optics.npz'
            if not path.is_file():
                raise FileNotFoundError(f'Missing {path}. Run 100b_prepare_responses.py first.')
            reference_twiss = load_twiss(path, metadata=metadata)
            CachedResponses(directory).check_reference(reference_twiss)
            references[beta] = reference_twiss
        self.references = references

    def at(self, beta_star_scale):
        """Load responses for an exact point on the prepared grid."""
        for point in self.points:
            if beta_star_scale == point['beta_star_scale']:
                return CachedResponses(self.directory / point['directory'],
                                       reference_twiss=self.references[beta_star_scale])
        raise CacheMismatchError(f'No prepared responses at beta* scale {beta_star_scale:g}. Run 100b.')


def lattice_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_ip_response(path, metadata, matrix):
    """Save the constrained response and its definitions atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata, sort_keys=True),
                            fingerprint=fingerprint(metadata), matrix=matrix)
    temporary.replace(path)
    return dict(matrix=matrix)


def load_ip_response(path, metadata):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved['fingerprint']) != fingerprint(metadata) or json.loads(str(saved['metadata'])) != metadata:
            raise ValueError(f'IP response metadata mismatch: {path}')
        matrix = saved['matrix']
    if not np.isfinite(matrix).all():
        raise ValueError(f'Nonfinite cached response: {path}')
    return dict(matrix=matrix)
