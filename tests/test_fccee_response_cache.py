"""Persistence preserves solves, bypasses decomposition and rejects stale layouts."""

from types import SimpleNamespace

import numpy as np
import pytest

from test_fccee_orbit_cleanup import cleanup_problem
from test_fccee_orbit import orbit_problem


def test_roundtrip_reuses_factors_and_preserves_weight_invalidation(cleanup_problem, tmp_path, monkeypatch):
    from response_cache import CachedResponses, save_responses
    module, line, reference, measurement, orbit, optimizers, settings = cleanup_problem
    optimizer = optimizers[0]
    rhs = np.arange(len(optimizer.targets), dtype=float)
    original = optimizer.response.svd.lstsq(rhs, rcond=1e-8)
    correction = SimpleNamespace(reference_twiss=reference, optimizers={'orbit_x': optimizer})
    save_responses(tmp_path, correction)
    cached = CachedResponses(tmp_path)
    cached.check_reference(reference)
    restored = module._build_optimizers(line, reference, measurement, settings,
        response_matrices=dict(x=cached.matrix('orbit_x'), y=optimizers[1].response.matrix))[0]
    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, 'svd', lambda *a, **kw: pytest.fail('Cached solve decomposed again'))
        cached.restore_svd('orbit_x', restored)
        np.testing.assert_array_equal(restored.response.matrix, optimizer.response.matrix)
        np.testing.assert_allclose(restored.response.svd.lstsq(rhs, rcond=1e-8), original, atol=1e-14)
        assert isinstance(restored.response.svd.U, np.memmap)
        assert not restored.response.svd.U.flags.writeable
        saved_svd = restored.response.svd
    restored.targets[0].weight *= 2
    assert restored.response.svd is not saved_svd
    np.testing.assert_allclose(restored.response.svd.U @ np.diag(restored.response.svd.s)
                              @ restored.response.svd.Vh, restored.response._scaled(), atol=1e-12)


@pytest.mark.parametrize('change', ['weight', 'activation', 'order', 'reference'])
def test_cache_mismatch_is_not_a_recoverable_correction_failure(cleanup_problem, tmp_path, change):
    from response_cache import CachedResponses, CacheMismatchError, save_responses
    _, _, reference, _, _, optimizers, _ = cleanup_problem
    optimizer = optimizers[0]
    save_responses(tmp_path, SimpleNamespace(reference_twiss=reference, optimizers={'orbit_x': optimizer}))
    cached = CachedResponses(tmp_path)
    if change == 'weight':
        optimizer.targets[0].weight *= 2
    elif change == 'activation':
        optimizer.vary[0].active = False
    elif change == 'order':
        optimizer.response.columns = optimizer.response.columns[::-1]
    else:
        reference.betx[0] *= 1.01
    assert not issubclass(CacheMismatchError, (ValueError, RuntimeError))
    with pytest.raises(CacheMismatchError, match='rerun 100b'):
        cached.check_reference(reference)
        cached.restore_svd('orbit_x', optimizer)


@pytest.mark.parametrize('points', [[], [5., 2.], [1., 5.], [5., 5., 1.]])
def test_invalid_cache_schedule_fails_before_correction(tmp_path, points):
    import json
    from response_cache import OpticsResponseCache, CacheMismatchError
    (tmp_path / 'points.json').write_text(json.dumps([
        dict(beta_star_scale=beta, directory=str(i)) for i, beta in enumerate(points)]))
    with pytest.raises(CacheMismatchError, match='descend to nominal'):
        OpticsResponseCache(tmp_path)
