"""Tune trims follow existing family expressions and survive saving and loading."""

from pathlib import Path
import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt

from fccee_tuning.corrections.correction import Correction
from fccee_tuning.corrections.corr_tune import scan_tunes, find_stable_twiss

from measurement_helpers import patch_fit


@pytest.fixture
def tune_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module('fccee_tuning.corrections.corr_tune')


@pytest.mark.parametrize('family_expressions', [False, True])
def test_tune_offsets_preserve_expressions_and_reload(tune_module, tmp_path, family_expressions):
    line = xt.Line(elements={name: xt.Quadrupole(length=.4) for name in ('qf', 'qd', 'qf2')},
                   element_names=['qf', 'qd', 'qf2'])
    line['base_qf'], line['base_qd'] = .5, -.4
    line['kqf2'] = line.ref['base_qf'] if family_expressions else .5
    line['kqd1'] = line.ref['base_qd'] if family_expressions else -.4
    line['derived'] = 2 * line.ref['kqf2'] + .1
    line.ref['qf'].k1 = line.ref['kqf2']
    line.ref['qf2'].k1 = line.ref['derived']
    line.ref['qd'].k1 = line.ref['kqd1']
    line['on_tune_corr'] = 0.
    knobs = tune_module.install_tune_knobs(line)
    element_expressions = {name: str(line.ref[name].k1.xdeps.expr) for name in line.element_names}
    assert knobs == ['dkqf2_tune', 'dkqd1_tune']
    assert line['on_tune_corr'] == 1.
    np.testing.assert_array_equal(line.get(knobs), [0., 0.])
    line.set(knobs, [.03, -.02])
    np.testing.assert_allclose(line.get(['kqf2', 'kqd1']), [.5, -.4])
    np.testing.assert_allclose(line.get(['kqf2.total', 'kqd1.total']), [.53, -.42])
    np.testing.assert_allclose([line[name].k1 for name in ('qf', 'qd', 'qf2')],
                               [.53, -.42, 1.16])
    assert {name: str(line.ref[name].k1.xdeps.expr) for name in line.element_names} == element_expressions
    line.to_json(tmp_path / 'tunes.json')
    reloaded = xt.load(tmp_path / 'tunes.json')
    expressions = {family: str(reloaded.ref[family].xdeps.expr) for family in ('kqf2', 'kqd1')}
    with pytest.raises(AssertionError, match='knobs already exist'):
        tune_module.install_tune_knobs(reloaded)
    np.testing.assert_allclose(reloaded.get(knobs), [.03, -.02])
    # Reference preparation and clean reconstruction zero only the offsets.
    reloaded.set(reloaded.metadata['correction_knobs']['tunes']['nominal_values'])
    np.testing.assert_allclose([reloaded[name].k1 for name in ('qf', 'qd', 'qf2')],
                               [.5, -.4, 1.1])
    reloaded.set(knobs, [.03, -.02])
    if family_expressions:
        reloaded['base_qf'], reloaded['base_qd'] = .6, -.3
        np.testing.assert_allclose([reloaded[name].k1 for name in ('qf', 'qd', 'qf2')],
                                   [.63, -.32, 1.36])
    reloaded['on_tune_corr'] = 0.
    np.testing.assert_allclose(reloaded.get(['kqf2', 'kqd1']),
                               [.6, -.3] if family_expressions else [.5, -.4])
    assert {family: str(reloaded.ref[family].xdeps.expr) for family in ('kqf2', 'kqd1')} == expressions


@pytest.mark.parametrize('existing', ['dkqf2_tune', 'dkqd1_tune'])
def test_tune_installer_rejects_existing_knobs_before_changes(tune_module, existing):
    line = xt.Line(elements=[])
    line['kqf2'], line['kqd1'] = .5, -.4
    line[existing] = .02
    with pytest.raises(AssertionError, match='knobs already exist'):
        tune_module.install_tune_knobs(line)
    assert line.get(['kqf2', 'kqd1']) == [.5, -.4]
    assert line[existing] == .02
    assert 'on_tune_corr' not in line.vars
    assert 'correction_knobs' not in line.metadata
    other = 'dkqd1_tune' if existing == 'dkqf2_tune' else 'dkqf2_tune'
    assert other not in line.vars


def test_tune_builder_uses_installed_family_trims(tune_module, monkeypatch):
    import xdeps as xd

    line = xt.Line(elements=[])
    line['kqf2'], line['kqd1'] = .5, -.4
    knobs = tune_module.install_tune_knobs(line)
    orbit = object()
    calls = []

    def evaluate(co_guess=None, **kwargs):
        assert co_guess is None or co_guess is orbit or co_guess == dict(x=0, px=0, y=0, py=0, zeta=0, delta=0)
        if kwargs:
            assert kwargs['method'] == '4d' and kwargs['chrom'] is False
        calls.append(co_guess)
        return xd.Table(dict(name=np.array(['ip']), particle_on_co=orbit,
                             completed_init='periodic', periodic=True,
                             qx=line['kqf2.total'], qy=2 * line['kqd1.total']), col_names=['name'])

    reference = evaluate()
    monkeypatch.setattr(line, 'twiss', evaluate)
    measurement = tune_module.TuneMeasurement(line)
    optimizer = tune_module.build_tune_corr_optimizer(line, reference, measurement=measurement)
    assert optimizer.actions == [measurement] and optimizer.action_twiss is None
    assert all(target.action is measurement for target in optimizer.targets)
    np.testing.assert_allclose(optimizer.response.matrix, [[1., 0.], [0., 2.]], atol=1e-8)
    np.testing.assert_array_equal(line.get(knobs), [0., 0.])
    assert calls == [None, orbit, orbit, orbit, orbit]  # Reference and +/- for each trim.
    assert optimizer.goal(reference)
    line.set(knobs, [.03, -.02])
    current = measurement.from_twiss(evaluate())
    cached = optimizer.response.svd
    def unexpected(*args, **kwargs):
        pytest.fail('A tune direction must not track or refactorize')
    monkeypatch.setattr(line, 'twiss', unexpected)
    monkeypatch.setattr(np.linalg, 'svd', unexpected)
    for _ in range(2):
        np.testing.assert_allclose(optimizer.correction_direction(current), [-.03, .02], atol=1e-10)
        assert optimizer.response.svd is cached
    np.testing.assert_array_equal(line.get(knobs), [.03, -.02])


def test_extra_tune_target_drives_probes_cache_step_and_scan(tune_module, monkeypatch, tmp_path):
    from fccee_tuning.responses.response_cache import CachedResponses, save_optimizer_responses
    line = xt.Line()
    line['kqf2'], line['kqd1'] = .5, -.4
    knobs = tune_module.install_tune_knobs(line)
    calls = []

    def twiss(**kwargs):
        x, y = line.get(knobs)
        calls.append((x, y))
        return xt.Table(dict(name=np.array(['ip']), particle_on_co=object(),
                             qx=.31+x, qy=.32+2*y), col_names=['name'])

    reference = twiss()
    monkeypatch.setattr(line, 'twiss4d', twiss)

    def add_sum(targets, vary):
        qx, qy = targets
        extra = qx.action.target(lambda m: m.qx+m.qy, value=.64,
                                 weight=5., tol=1e-8, tag='sum')
        return [qy, extra, qx], vary

    measurement = tune_module.TuneMeasurement(line)

    def build(response=None):
        # Extend only the global fit. IP feedback still requests the two tunes.
        with monkeypatch.context() as patch:
            patch_fit(patch, tune_module, add_sum)
            return tune_module.build_tune_corr_optimizer(
                line, reference, measurement=measurement, tune_knobs=knobs[::-1], response=response)

    opt = build()
    assert len(calls) == 5
    matrix = np.array([[2., 0.], [2., 1.], [0., 1.]])
    np.testing.assert_allclose(opt.response.matrix, matrix, atol=1e-9)
    save_optimizer_responses(tmp_path, {'tunes': opt})
    np.testing.assert_allclose(np.load(tmp_path/'tunes_matrix.npy'), matrix, atol=1e-9)
    preserved = tune_module.build_tune_corr_optimizer(
        line, reference, measurement=measurement, response=CachedResponses(tmp_path)['tunes'], tunes_only=True)
    np.testing.assert_allclose(preserved.response.matrix, np.diag([1., 2.]))
    assert [t.tag for t in preserved.targets] == ['qx', 'qy']
    np.testing.assert_allclose(preserved.correction_direction(
        measurement.from_twiss(reference)), 0.)
    cached = build(CachedResponses(tmp_path)['tunes'])
    measured = measurement.from_twiss(reference)
    assert cached.compute_metrics(measured)['objective'] == pytest.approx(.05**2)
    assert cached.goal(measured)  # Physical tune criteria are independent of the extra row.
    weighted = np.array([10., 5., 10.])[:, None] * matrix
    expected = np.linalg.lstsq(weighted, [0., .05, 0.], rcond=None)[0]
    np.testing.assert_allclose(cached.correction_direction(measured), expected)
    assert len(calls) == 5

    correction = Correction(line, measurement=measurement, optimizer=cached)
    result = scan_tunes(correction, co_guess=reference.particle_on_co, tune_step=.01)
    for trial in result.report['trials']:
        x, y = trial['tune_offset']
        expected = np.linalg.lstsq(weighted, [10*y, 0., 10*x], rcond=None)[0]
        np.testing.assert_allclose(trial['trim_change'], expected, atol=1e-10)


@pytest.fixture
def tune_scan(tune_module, monkeypatch):
    from xdeps.optimize.matrixutils import SVD

    line = xt.Line(elements=[])
    line.vars.update(tune_x=.1, tune_y=-.2, orbit=3.)
    original = np.array([.1, -.2])
    jacobian = np.array([[100., 30.], [-20., 80.]])
    weights, scales = np.array([2., 3.]), np.array([.1, .2])
    optimizer = SimpleNamespace(
        vary=[SimpleNamespace(name=name, weight=weight, active=True)
              for name, weight in zip(('tune_x', 'tune_y'), scales)],
        targets=[SimpleNamespace(tag=key, weight=w, active=True)
                 for key, w in zip(('qx', 'qy'), weights)], rcond=0.,
        response=SimpleNamespace(svd=SVD(weights[:, None]*jacobian*scales)),
        compute_metrics=lambda tw: dict(tune_error=np.array([tw.qx-.31, tw.qy-.32])))
    correction = Correction(line, measurement=tune_module.TuneMeasurement(line), optimizer=optimizer)
    guess, calls = object(), []

    def measure(*, chrom, co_guess):
        assert chrom is False and co_guess is guess
        offset = jacobian @ (np.array(line.get(['tune_x', 'tune_y']))-original)
        calls.append(offset)
        if np.allclose(offset, 0.):
            raise ValueError('unstable')
        return SimpleNamespace(qx=.31+offset[0]-.012, qy=.32+offset[1]+.007)

    monkeypatch.setattr(line, 'twiss4d', measure)
    return SimpleNamespace(line=line, correction=correction, guess=guess, calls=calls,
                           jacobian=jacobian, original=original)


def test_tune_scan_selects_closest_of_all_nine_points(tune_scan):
    p = tune_scan
    result = scan_tunes(p.correction, co_guess=p.guess, tune_step=.01)
    assert len(p.calls) == 9
    assert len({tuple(np.round(offset, 8)) for offset in p.calls}) == 9
    report = result.report
    assert report['status'] == 'selected'
    assert report['trials'][report['selected']]['tune_offset'] == [.01, -.01]
    assert sum(trial['success'] for trial in report['trials']) == 8
    np.testing.assert_allclose(p.line.get(['tune_x','tune_y']),
                              p.original + np.linalg.solve(p.jacobian, [.01,-.01]))
    assert p.line['orbit'] == 3.
    assert p.correction.twiss is result.twiss
    saved = p.line.get(p.correction.knobs)
    p.line.set(p.correction.knobs, p.original)
    p.correction.restore()
    np.testing.assert_array_equal(p.line.get(p.correction.knobs), saved)
    assert len(p.calls) == 9


def test_tune_scan_restores_input_when_no_point_is_stable(tune_scan, monkeypatch):
    p = tune_scan
    def fail(**kwargs):
        raise ValueError('unstable')
    monkeypatch.setattr(p.line, 'twiss4d', fail)
    result = scan_tunes(p.correction, co_guess=p.guess)
    assert result.twiss is None and result.report['status'] == 'no_stable_point'
    assert len(result.report['trials']) == 9
    np.testing.assert_array_equal(p.line.get(['tune_x','tune_y']), p.original)


@pytest.mark.parametrize('failure', [KeyError, KeyboardInterrupt])
def test_tune_scan_restores_input_on_unexpected_failure(tune_scan, monkeypatch, failure):
    p = tune_scan
    measure = p.line.twiss4d
    def fail_after_success(**kwargs):
        if len(p.calls) == 2:
            raise failure('stop')
        return measure(**kwargs)
    monkeypatch.setattr(p.line, 'twiss4d', fail_after_success)
    with pytest.raises(failure):
        scan_tunes(p.correction, co_guess=p.guess)
    np.testing.assert_array_equal(p.line.get(['tune_x','tune_y']), p.original)


@pytest.mark.parametrize('require_stable', [False, True])
def test_initial_twiss_scans_only_when_needed(tune_scan, monkeypatch, require_stable):
    p = tune_scan
    result = find_stable_twiss(p.correction, co_guess=p.guess, require_stable=require_stable)
    assert result.twiss is not None and result.report['status'] == 'selected'
    assert result.report['initial_error'] == 'unstable' and len(p.calls) == 10
    retained = p.line.get(['tune_x', 'tune_y'])
    def unexpected(*args, **kwargs):
        pytest.fail('A stable machine must not be scanned')
    monkeypatch.setattr('fccee_tuning.corrections.corr_tune.scan_tunes', unexpected)
    result = find_stable_twiss(p.correction, co_guess=p.guess, require_stable=require_stable)
    assert result.report['status'] == 'already_stable' and len(p.calls) == 11
    np.testing.assert_array_equal(p.line.get(['tune_x', 'tune_y']), retained)


@pytest.mark.parametrize('require_stable', [False, True])
def test_initial_twiss_failure_restores_trims(tune_scan, monkeypatch, require_stable):
    p = tune_scan
    def fail(**kwargs):
        raise ValueError('unstable')
    monkeypatch.setattr(p.line, 'twiss4d', fail)
    if require_stable:
        with pytest.raises(ValueError, match='No stable full Twiss'):
            find_stable_twiss(p.correction, co_guess=p.guess, require_stable=True)
    else:
        result = find_stable_twiss(p.correction, co_guess=p.guess)
        assert result.twiss is None
    assert p.correction.report['status'] == 'no_stable_point'
    assert len(p.correction.report['trials']) == 9
    np.testing.assert_array_equal(p.line.get(['tune_x', 'tune_y']), p.original)
