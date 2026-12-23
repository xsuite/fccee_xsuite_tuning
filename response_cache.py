"""Raw responses and weighted SVD factors for selected nominal optics points.

Only numerical arrays and JSON are saved, never optimizers or machine objects.
Each point is opened independently; the SVD factors use read-only memory maps.
"""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from xdeps import ResponseMismatchError as CacheMismatchError
from reference_optics import global_metadata, lattice_digest, load_twiss


REFERENCE_COLUMNS = ('s', 'betx', 'bety', 'alfx', 'alfy', 'mux', 'muy', 'dx', 'dpx', 'dy', 'dpy')


def save_responses(directory, correction):
    """Save the six prepared optimizers and their nominal reference at one point."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    reference = correction.reference_twiss
    np.savez(directory / 'reference.npz', name=np.asarray(reference.name, dtype=str),
        **{key: np.asarray(reference[key]) for key in (*REFERENCE_COLUMNS, 'qx', 'qy')})
    save_optimizer_responses(directory, correction.optimizers)


def save_optimizer_responses(directory, optimizers):
    """Publish the physical matrices, layouts and weighted Xdeps factors."""
    metadata = {}
    for name, optimizer in optimizers.items():
        data = optimizer.response.to_dict(include_svd=True)
        matrix = data.pop('matrix')
        if name == 'tunes':
            # IP feedback reads tunes_matrix.npy directly in physical (Qx, Qy)
            # and installed family order, independently of the global fit.
            rows, columns = data['layout']['rows'], data['layout']['columns']
            families = list(optimizer.measurement.line.metadata['correction_knobs']['tunes']['knobs'])
            if rows != ['qx', 'qy'] or columns != families:
                if (any(rows.count(key) != 1 for key in ('qx', 'qy'))
                        or any(columns.count(key) != 1 for key in families)):
                    raise ValueError('IP feedback requires qx, qy and each installed tune family exactly once')
                tunes = [rows.index(key) for key in ('qx', 'qy')]
                knobs = [columns.index(key) for key in families]
                np.save(directory / 'tunes_matrix.npy', matrix[np.ix_(tunes, knobs)])
                data['separate_fit_matrix'] = True
        suffix = 'fit_matrix' if data.get('separate_fit_matrix') else 'matrix'
        np.save(directory / f'{name}_{suffix}.npy', matrix)
        for key in ('U', 's', 'Vh'):
            np.save(directory / f'{name}_{key}.npy', data['svd'].pop(key))
        metadata[name] = data
    (directory / 'responses.json').write_text(json.dumps(metadata, indent=2) + '\n')


class CachedResponses:
    """Responses at one optics point, checked against the caller's clean model."""

    def __init__(self, directory, *, reference=None):
        self.directory = Path(directory)
        self.reference = reference
        self.metadata = json.loads((self.directory / 'responses.json').read_text())

    def __getitem__(self, name):
        """Load one portable Xdeps response, including its memory-mapped SVD."""
        data = deepcopy(self.metadata[name])
        suffix = 'fit_matrix' if data.pop('separate_fit_matrix', False) else 'matrix'
        data['matrix'] = np.load(self.directory / f'{name}_{suffix}.npy', mmap_mode='r')
        for key in ('U', 's', 'Vh'):
            data['svd'][key] = np.load(self.directory / f'{name}_{key}.npy', mmap_mode='r')
        return data

    def check_reference(self, reference):
        with np.load(self.directory / 'reference.npz') as saved:
            matches = np.array_equal(reference.name, saved['name'])
            matches = matches and all(np.shape(reference[key]) == saved[key].shape
                and np.allclose(reference[key], saved[key], rtol=1e-10, atol=1e-12)
                for key in (*REFERENCE_COLUMNS, 'qx', 'qy'))
        if not matches:
            raise CacheMismatchError(f'Nominal optics differ from {self.directory}; rerun 100b.')


class OpticsResponseCache:
    """Snap beta proposals to saved points and load their responses."""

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
            reference = load_twiss(path, metadata=metadata)
            CachedResponses(directory).check_reference(reference)
            references[beta] = reference
        self.references = references

    def at(self, beta_star_scale):
        """Return saved responses at this exact beta*, or None if it is not cached."""
        for point in self.points:
            if beta_star_scale == point['beta_star_scale']:
                return CachedResponses(self.directory / point['directory'],
                                       reference=self.references.get(beta_star_scale))
        return None

    def snap(self, target, *, current_beta_star_scale, exclude=(), relative_tolerance=.1):
        """Return (beta_star_scale, responses); responses is None on a cache miss.

        Only consider points below the current beta. exclude contains attempts
        from that same accepted machine; clear it after accepting a new machine.
        If no point qualifies, retain the proposed target and compute its models.
        """
        candidates = [float(beta) for beta in self.beta_star_scales
                      if beta < current_beta_star_scale and beta not in exclude
                      and abs(beta / target - 1) <= relative_tolerance]
        selected = min(candidates, key=lambda beta: abs(beta / target - 1)) if candidates else target
        return selected, self.at(selected)
