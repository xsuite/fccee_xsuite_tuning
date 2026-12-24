"""Portable numerical IP responses with exact metadata and inexpensive checks."""
import hashlib
import json
from pathlib import Path

import numpy as np


def fingerprint(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode()).hexdigest()


def measure(set_values, evaluate, values, scales, step=.25, report=print):
    """Centered response to dimensionless knob changes; always restore magnets."""
    columns = []
    try:
        for j in range(len(values)):
            offset = np.zeros(len(values))
            offset[j] = step * scales[j]
            set_values(values + offset)
            plus = evaluate()
            set_values(values - offset)
            minus = evaluate()
            columns.append((plus - minus) / (2 * step))
            report(f'Response {j+1}/{len(values)}')
    finally:
        set_values(values)
    matrix = np.array(columns).T
    if not np.all(np.isfinite(matrix)):
        raise ValueError('Nonfinite response')
    return matrix


def save(path, metadata, matrix):
    """Save the constrained response and its definitions atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata, sort_keys=True),
                            fingerprint=fingerprint(metadata), matrix=matrix)
    temporary.replace(path)
    return dict(matrix=matrix)


def load(path, metadata):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved['fingerprint']) != fingerprint(metadata) or json.loads(str(saved['metadata'])) != metadata:
            raise ValueError(f'IP response metadata mismatch: {path}')
        matrix = saved['matrix']
    if not np.isfinite(matrix).all():
        raise ValueError(f'Nonfinite cached response: {path}')
    return dict(matrix=matrix)
