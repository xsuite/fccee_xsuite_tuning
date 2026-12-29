"""Persistence preserves solves, bypasses decomposition and rejects stale layouts."""

from types import SimpleNamespace

import numpy as np
import pytest

from test_fccee_orbit_cleanup import cleanup_problem
from test_fccee_orbit import orbit_problem


def test_prepared_optics_reused_on_grid(cleanup_problem, tmp_path, monkeypatch):
    import json
    from fccee_tuning.commissioning.commissioning_settings import make_commissioning_settings
    from fccee_tuning.machine.optics import global_metadata, save_twiss
    from fccee_tuning.responses.response_cache import OpticsResponseCache, lattice_digest, save_responses

    _, line, _, _, _, optimizers, _ = cleanup_problem
    lattice = tmp_path/'lattice.json'
    lattice.write_text('{}')
    settings = make_commissioning_settings()
    scan = SimpleNamespace(strengths=lambda beta: {'k1': beta})
    (tmp_path/'points.json').write_text(json.dumps([dict(beta_star_scale=1., directory='nominal')]))
    point = tmp_path/'nominal'
    reference = line.twiss4d(chrom=True, delta_chrom=settings.chromaticity.delta_chrom)
    save_responses(point, SimpleNamespace(reference_twiss=reference, optimizers={'orbit_x': optimizers[0]}))
    grid = OpticsResponseCache(tmp_path)
    with pytest.raises(FileNotFoundError, match='100b'):
        grid.load_references(lattice, 'start', scan, settings)
    metadata = global_metadata(lattice_digest(lattice), 'start', scan.strengths(1.), settings)
    save_twiss(point/'optics.npz', reference, metadata=metadata)
    monkeypatch.setattr(line, 'twiss4d', lambda **kw: pytest.fail('Unexpected reference Twiss'))
    grid.load_references(lattice, 'start', scan, settings)
    restored = grid.at(1.).reference_twiss
    assert restored is grid.references[1.]
    assert (restored.dqx, restored.dqy) == (reference.dqx, reference.dqy)
    np.testing.assert_array_equal(restored.f1001, reference.f1001)
    assert restored['betx', reference.name[0]] == reference.betx[0]
    with pytest.raises(ValueError, match='Incompatible'):
        grid.load_references(lattice, 'other', scan, settings)
    lattice.write_text('{"changed": true}')
    with pytest.raises(ValueError, match='Incompatible'):
        grid.load_references(lattice, 'start', scan, settings)


def test_ip_reference_selection_and_normal_grid(tmp_path):
    import json
    from dataclasses import replace
    from fccee_tuning.commissioning.commissioning_settings import commissioning_ip_settings
    from fccee_tuning.corrections.corr_chromatic_optics import ChromaticOpticsSettings
    from fccee_tuning.responses.ip_references import (
        IPReference, ip_directory, load_ip_references, load_chromatic_optics_references,
        chromatic_optics_directory)
    from fccee_tuning.responses.response_cache import fingerprint, lattice_digest, save_ip_response

    lattice = tmp_path/'optics/fccee_z_lcc_nominal.json'
    lattice.parent.mkdir()
    lattice.write_text('{}')
    (tmp_path/'reference.json').write_text(json.dumps(dict(reference_sha256=lattice_digest(lattice))))
    ip = commissioning_ip_settings()
    normal = ChromaticOpticsSettings()
    taper = tmp_path/'global_responses_5d/taper.json'
    taper.parent.mkdir()
    taper.write_text('{}')
    path, _ = ip_directory(tmp_path, ip)
    assert ip_directory(tmp_path, replace(ip, max_iterations=2))[0] == path
    assert ip_directory(tmp_path, replace(ip, momentum_offsets=(.003,)))[0] != path
    with pytest.raises(FileNotFoundError, match='100c'):
        load_ip_references(tmp_path, ip)

    twiss = SimpleNamespace(name=np.array(['ipa', 'ipd', 'ipg', 'ipj', 'bpm']), delta=[.0017])
    clean = IPReference(twiss, tmp_path, dict.fromkeys(ip.momentum_offsets))
    index, inputs = chromatic_optics_directory(tmp_path, normal, ip)
    response_spec = dict(inputs, knobs=['k'], delta0=.0017)
    index.mkdir(parents=True)
    (index/'references.json').write_text(json.dumps(dict(inputs=inputs, spec=response_spec)))
    matrix = np.array([[1.], [2.]])
    response_path = tmp_path/'normal_off_momentum_responses'/fingerprint(response_spec)/'response.npz'
    save_ip_response(response_path, response_spec, matrix)
    loaded, loaded_response_spec, response, _ = load_chromatic_optics_references(tmp_path, normal, ip, clean)
    assert loaded is clean
    assert loaded_response_spec == response_spec
    np.testing.assert_array_equal(response['matrix'], matrix)
    clean.off_momentum_twiss.pop(.003)
    with pytest.raises(ValueError, match='grids differ'):
        load_chromatic_optics_references(tmp_path, normal, ip, clean)
    lattice.write_text('{"changed": true}')
    with pytest.raises(ValueError, match='lattice changed'):
        load_ip_references(tmp_path, ip)


def test_roundtrip_reuses_factors_and_preserves_weight_invalidation(cleanup_problem, tmp_path, monkeypatch):
    from fccee_tuning.responses.response_cache import CachedResponses, save_responses
    module, line, reference, measurement, orbit, optimizers, settings = cleanup_problem
    optimizer = optimizers[0]
    rhs = np.arange(len(optimizer.targets), dtype=float)
    original = optimizer.response.svd.lstsq(rhs, rcond=1e-8)
    correction = SimpleNamespace(reference_twiss=reference, optimizers={'orbit_x': optimizer})
    save_responses(tmp_path, correction)
    cached = CachedResponses(tmp_path)
    cached.check_reference(reference)
    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, 'svd', lambda *a, **kw: pytest.fail('Cached solve decomposed again'))
        restored = module.build_orbit_correction(line, reference, measurement=measurement, settings=settings,
            responses=dict(x=cached['orbit_x'], y=optimizers[1].response.matrix)).optimizers[0]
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
    from fccee_tuning.responses.response_cache import CachedResponses, CacheMismatchError, save_responses
    _, _, reference, _, _, optimizers, _ = cleanup_problem
    optimizer = optimizers[0]
    save_responses(tmp_path, SimpleNamespace(reference_twiss=reference, optimizers={'orbit_x': optimizer}))
    cached = CachedResponses(tmp_path)
    if change == 'weight':
        optimizer.targets[0].weight *= 2
    elif change == 'activation':
        optimizer.vary[0].active = False
    elif change == 'order':
        cached.metadata['orbit_x']['layout']['columns'].reverse()
    else:
        reference.betx[0] *= 1.01
    assert not issubclass(CacheMismatchError, (ValueError, RuntimeError))
    with pytest.raises(CacheMismatchError):
        cached.check_reference(reference)
        optimizer.set_response(cached['orbit_x'])


@pytest.mark.parametrize('points', [[], [5., 2.], [1., 5.], [5., 5., 1.]])
def test_invalid_cache_schedule_fails_before_correction(tmp_path, points):
    import json
    from fccee_tuning.responses.response_cache import OpticsResponseCache, CacheMismatchError
    (tmp_path / 'points.json').write_text(json.dumps([
        dict(beta_star_scale=beta, directory=str(i)) for i, beta in enumerate(points)]))
    with pytest.raises(CacheMismatchError, match='descend to nominal'):
        OpticsResponseCache(tmp_path)


def test_probe_source_preserves_only_moved_imports():
    import inspect
    from fccee_tuning.responses.ip_references import _probe_source

    def probe(value):
        from fccee_tuning.corrections.corr_tune import TuneMeasurement
        from fccee_tuning.responses.ip_references import chromatic_response_spec
        from fccee_tuning.machine.optics import ip_twiss
        return value * 2

    original = inspect.getsource(probe)
    expected = original.replace('fccee_tuning.corrections.corr_tune', 'corr_tune')
    expected = expected.replace('fccee_tuning.responses.ip_references', 'ip_references')
    assert _probe_source(probe) == expected


def test_ip_fingerprints_only_follow_nominal_probes(monkeypatch):
    from fccee_tuning.corrections import corr_waist as waist
    from fccee_tuning.corrections import corr_chromatic_optics as optics
    from fccee_tuning.corrections import corr_chromatic_dy_and_coupling as skew
    from fccee_tuning.responses import ip_references as refs

    def keys():
        return (refs.waist_implementation(), refs.skew_implementation(),
                refs.chromatic_optics_implementation())

    def changed(*args):
        raise AssertionError("Fingerprinting must not run a probe")

    baseline = keys()
    monkeypatch.setattr(waist.WaistCorrection, '_finish_step', changed)
    monkeypatch.setattr(waist, 'waist_metrics', changed)
    monkeypatch.setattr(skew.ChromaticDyAndCouplingCorrection, 'correct', changed)
    monkeypatch.setattr(skew.ChromaticDyAndCouplingCorrection, 'correction_direction', changed)
    monkeypatch.setattr(skew.ChromaticDyAndCouplingCorrection, 'is_accepted', changed)
    monkeypatch.setattr(optics.ChromaticOpticsCorrection, 'metrics', changed)
    monkeypatch.setattr(optics.ChromaticOpticsCorrection, 'correct', changed)
    monkeypatch.setattr(optics.ChromaticOpticsCorrection, 'correction_direction', changed)
    monkeypatch.setattr(optics.ChromaticOpticsCorrection, 'is_accepted', changed)
    monkeypatch.setattr(skew.ChromaticDyAndCouplingCorrection, 'metrics', changed)
    monkeypatch.setattr(refs.MultiMomentumMeasurement, 'measure_checkpoint', changed)
    monkeypatch.setattr(refs.MultiMomentumMeasurement, 'validation_twiss', changed)
    assert keys() == baseline

    for i, module, name in [
            (0, waist, 'build_waist_correction'),
            (0, waist, 'build_waist_targets'),
            (0, waist.WaistCorrection, 'measure_response'),
            (1, skew.ChromaticDyAndCouplingCorrection, '__init__'),
            (2, optics.ChromaticOpticsCorrection, '__init__'),
            (2, refs, '_optics_columns')]:
        with monkeypatch.context() as patch:
            patch.setattr(module, name, changed)
            assert [j for j, key in enumerate(keys()) if key != baseline[j]] == [i]

    for module, name in [(refs, 'measure_chromatic_columns'),
                         (refs.MultiMomentumMeasurement, 'off_momentum_twiss')]:
        with monkeypatch.context() as patch:
            patch.setattr(module, name, changed)
            assert [i for i, key in enumerate(keys()) if key != baseline[i]] == [1, 2]


def _sample_columns(columns, matrix):
    import os
    for key in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS'):
        assert os.environ[key] == '1'
    return matrix[:, columns]


def test_parallel_response_preserves_vary_order_and_thread_settings(monkeypatch):
    import os
    from fccee_tuning.responses.ip_references import parallel_response

    monkeypatch.setenv('OMP_NUM_THREADS', '4')
    monkeypatch.delenv('VECLIB_MAXIMUM_THREADS', raising=False)
    matrix = np.arange(15.).reshape(3, 5)
    completed = []
    actual = parallel_response(_sample_columns, matrix, shape=matrix.shape, workers=2,
                               report=completed.append)
    np.testing.assert_array_equal(actual, matrix)
    assert completed[-1] == 5 and completed == sorted(set(completed))
    assert os.environ['OMP_NUM_THREADS'] == '4'
    assert 'VECLIB_MAXIMUM_THREADS' not in os.environ


def test_parallel_response_rejects_invalid_columns():
    from fccee_tuning.responses.ip_references import parallel_response

    with pytest.raises(ValueError, match='Invalid nominal response columns'):
        parallel_response(_sample_columns, np.array([[np.nan]]), shape=(1, 1),
                          workers=1, report=lambda done: None)
