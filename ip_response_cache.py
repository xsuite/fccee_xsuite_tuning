"""Portable numerical IP responses with exact metadata and inexpensive checks."""
import hashlib
import json
from pathlib import Path

import numpy as np
from xdeps.optimize.matrixutils import SVD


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


def save(path, metadata, matrix, *, n_objectives=None):
    """Atomic single-file commit: matrix, its SVD, provenance and definitions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The ridge fallback minimizes only objective rows. The full matrix
    # remains available for predicting the constraints.
    u, s, vh = np.linalg.svd(matrix[:n_objectives], full_matrices=False)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata, sort_keys=True),
                            fingerprint=fingerprint(metadata), matrix=matrix, U=u, s=s, Vh=vh)
    temporary.replace(path)
    return dict(matrix=matrix, U=u, s=s, Vh=vh)


def load(path, metadata):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved['fingerprint']) != fingerprint(metadata) or json.loads(str(saved['metadata'])) != metadata:
            raise ValueError(f'IP response metadata mismatch: {path}')
        response = {key: saved[key].copy() for key in ('matrix', 'U', 's', 'Vh')}
    if not all(np.all(np.isfinite(v)) for v in response.values()):
        raise ValueError(f'Nonfinite cached response: {path}')
    return response


def check(matrix, set_values, evaluate, values, scales, *, directions=3, step=.25, tolerance=.2):
    """Compare centered random-direction responses, not individual columns."""
    rng = np.random.default_rng(1132026)
    results = []
    try:
        for _ in range(directions):
            direction = rng.normal(size=len(values))
            direction /= np.linalg.norm(direction)
            set_values(values + step * scales * direction)
            plus = evaluate()
            set_values(values - step * scales * direction)
            minus = evaluate()
            measured = (plus - minus) / (2 * step)
            predicted = matrix @ direction
            error = float(np.linalg.norm(measured-predicted) / max(np.linalg.norm(measured), 1e-12))
            results.append(error)
    finally:
        set_values(values)
    return dict(relative_errors=results, tolerance=tolerance,
                passed=bool(np.all(np.isfinite(results)) and max(results) <= tolerance))


def solve(response, residual, total_change, ridge=.03):
    """Regularized least squares using the stored SVD (penalize total trim)."""
    svd = SVD.from_factors(response['matrix'], response['U'], response['s'], response['Vh'])
    # Solve for the new total trim, then subtract the current total trim.
    rhs = svd.matrix @ total_change - residual
    return svd.lstsq(rhs, rcond=0., knob_regularization_weight=ridge) - total_change
