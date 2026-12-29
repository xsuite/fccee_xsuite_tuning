"""Coupling trims act once per physical sextupole and preserve existing fields."""

from copy import copy
import importlib
from pathlib import Path

import numpy as np
import pytest
import xtrack as xt

from measurement_helpers import patch_fit


@pytest.fixture
def coupling_problem(monkeypatch, temp_context_default_func):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    install = importlib.import_module('fccee_tuning.corrections.corr_coupling').install_coupling_knobs
    line = xt.Line(elements={
        'sf.0': xt.Sextupole(length=1.),
        'sf.1': xt.Sextupole(length=3.),
        'sd': xt.Sextupole(length=2.),
        'q': xt.Quadrupole(length=1.)})
    line['family'] = .2
    line['existing_skew'] = .1
    line['on_nonlinear'] = .5
    line['on_coupling_corr'] = 0.
    for name in ('sf.0', 'sf.1', 'sd'):
        line.ref[name].k2 = line.ref['family'] * line.ref['on_nonlinear']
    line.ref['sf.0'].ksl[1] = line.ref['existing_skew']
    line.metadata['tuning_errors'] = dict(magnets={
        'sf': dict(names=['sf.0', 'sf.1']),
        'sd': dict(names=['sd']),
        'q': dict(names=['q'])})
    return install, line


def test_coupling_trims_preserve_fields_and_share_integrated_strength(coupling_problem):
    install, line = coupling_problem
    knobs = install(line)
    assert knobs == ['dk1sl_coupling_sf.0', 'dk1sl_coupling_sd']
    assert line.metadata['correction_knobs']['coupling']['magnet_groups'] == [
        ['sf.0', 'sf.1'], ['sd']]
    assert line['on_coupling_corr'] == 1.
    np.testing.assert_array_equal(line.get(knobs), [0., 0.])
    line.set(knobs, [.4, -.2])
    np.testing.assert_allclose([line[name].ksl[1] for name in ('sf.0', 'sf.1', 'sd')],
                               [.2, .3, -.2])
    line['on_nonlinear'] = 0.
    assert line['sf.0'].k2 == 0.
    assert line['sf.0'].ksl[1] == pytest.approx(.2)
    line['family'] = .4
    line['on_nonlinear'] = .5
    assert line['sf.0'].k2 == pytest.approx(.2)
    line['existing_skew'] = .3
    assert line['sf.0'].ksl[1] == pytest.approx(.4)
    line['on_coupling_corr'] = 0.
    np.testing.assert_allclose([line[name].ksl[1] for name in ('sf.0', 'sf.1', 'sd')],
                               [.3, 0., 0.])


@pytest.mark.parametrize('round_trip', [False, True])
def test_coupling_installer_rejects_existing_knobs(coupling_problem, tmp_path, round_trip):
    install, line = coupling_problem
    if round_trip:
        knobs = install(line)
        line.set(knobs, [.4, -.2])
        line['on_coupling_corr'] = 0.
        line.to_json(tmp_path / 'line.json')
        line = xt.load(tmp_path / 'line.json')
    else:
        # A collision on the last knob must not partially install the first one.
        line['dk1sl_coupling_sd'] = -.2
    before = [line[name].ksl[1] for name in ('sf.0', 'sf.1', 'sd')]
    with pytest.raises(AssertionError, match='knobs already exist'):
        install(line)
    assert line['on_coupling_corr'] == 0.
    assert line['dk1sl_coupling_sd'] == -.2
    np.testing.assert_array_equal(
        [line[name].ksl[1] for name in ('sf.0', 'sf.1', 'sd')], before)
    if not round_trip:
        assert 'dk1sl_coupling_sf.0' not in line.vars
        assert 'correction_knobs' not in line.metadata


@pytest.fixture
def coupling_response_problem(coupling_problem, monkeypatch):
    import xdeps as xd
    from fccee_tuning.responses.response_builders import (
        skew_quadrupole_optics, skew_quadrupole_derivatives)

    install, line = coupling_problem
    module = importlib.import_module('fccee_tuning.corrections.corr_coupling')
    knobs = install(line)
    def optics():
        # The split and unsplit magnet midpoints give scales .5 and 2.
        return xd.Table(dict(
            name=np.array(['sf.0', 'unused', 'sd']), particle_on_co=object(),
            completed_init='periodic', periodic=True, qx=.31, qy=.32, c_minus=.002,
            s=np.array([0., 4., 5.]), betx=np.full(3, 2.), bety=np.full(3, 2.),
            alfx=np.array([1., 0., 2.]), alfy=np.array([1., 0., 2.]),
            mux=np.array([0., .11, .18]), muy=np.array([0., .08, .15]),
            f1001=np.array([.1 + .2j, 10j, .3 + .4j]),
            f1010=np.array([.5 + .6j, 20j, .7 + .8j]),
            dx=np.array([.4, 0., .2]), dpx=np.array([.1, 0., -.02]),
            dy=np.array([.01, 30., .02])), col_names=['name', 'f1001', 'f1010', 'dx', 'dy'])

    reference = optics()
    groups = line.metadata['correction_knobs']['coupling']['magnet_groups']
    # Deliberately take BPM derivatives in reverse ring order.
    magnets = skew_quadrupole_optics(line, reference, groups)
    derivatives = skew_quadrupole_derivatives(reference, magnets, ['sd', 'sf.0'])
    matrix = np.vstack(list(derivatives.values()))
    scales = magnets['scale']
    np.testing.assert_allclose(scales, [.5, 2.])

    def evaluate(co_guess=None, **kwargs):
        changes = matrix @ np.array(line.get(knobs))
        tw = optics()
        tw.f1001[[2, 0]] += changes[:2] + 1j * changes[2:4]
        tw.f1010[[2, 0]] += changes[4:6] + 1j * changes[6:8]
        tw.dy[[2, 0]] += changes[8:]
        return tw

    monkeypatch.setattr(line, 'twiss', evaluate)
    monkeypatch.setattr(line, 'twiss4d', evaluate)
    return module, line, knobs, matrix, reference, evaluate


def build_correction(module, line, reference, *, settings=None, response=None):
    settings = copy(settings or module.DEFAULT_COUPLING_CORR_SETTINGS)
    settings.rdt_noise_std = 0.
    return module.build_coupling_correction(
        line, reference, observation_names=['sd', 'sf.0'], settings=settings,
        rng=None, dispersion_measurement=None, tune_measurement=None, response=response)


def test_coupling_targets_match_response_in_observation_order(coupling_response_problem):
    module, line, knobs, matrix, reference, evaluate = coupling_response_problem
    correction = build_correction(module, line, reference)
    opt = correction.optimizer
    assert opt.actions == [correction.measurement] and opt.action_twiss is None
    assert all(target.action is correction.measurement for target in opt.targets)
    expected = matrix[[0, 2, 4, 6, 8, 1, 3, 5, 7, 9]]
    np.testing.assert_array_equal(opt.response.matrix, expected)
    settings = opt.settings
    np.testing.assert_allclose([target.weight for target in opt.targets],
        np.tile([1., 1., 1., 1., settings.dispersion_weight], 2) / np.sqrt(2))
    errors = np.array([.002, -.001])
    line.set(knobs, errors)
    tw = evaluate()
    status = opt.target_status(ret=True, action_results=[tw])
    np.testing.assert_allclose(status.residue, expected @ errors)
    opt.run_lstsq(action_results=[tw])
    np.testing.assert_allclose(line.get(knobs), 0., atol=1e-14)


def test_coupling_targets_and_varies_drive_response_cache_and_step(
        coupling_response_problem, monkeypatch, tmp_path):
    from fccee_tuning.responses.response_cache import CachedResponses, save_optimizer_responses
    module, line, _, blocks, reference, evaluate = coupling_response_problem
    selected = [('dy', 'sf.0'), ('f1001.imag', 'sd'), ('f1010.real', 'sd')]

    def select(targets, vary):
        by_key = {t.tar: t for t in targets}
        by_key['dy', 'sf.0'].tag = 'dispersion at split magnet'
        return [by_key[key] for key in selected], vary[::-1]

    def build(response=None):
        return build_correction(module, line, reference, response=response)

    patch_fit(monkeypatch, module, select)
    correction = build()
    opt = correction.optimizer
    np.testing.assert_array_equal(opt.response.matrix, blocks[[9, 2, 4], ::-1])
    np.testing.assert_allclose([v.weight for v in opt.vary], [2., .5])
    measured = correction.measurement.from_twiss(evaluate())
    measured.f1010[0] += .01j
    assert opt.objective(measured) == 0.
    np.testing.assert_array_equal(opt.correction_direction(measured), [0., 0.])
    previous = opt.response.to_dict(include_svd=True)

    # Adding one row to the definition also changes the objective and step.
    selected.insert(1, ('f1010.imag', 'sf.0'))
    expanded = build().optimizer
    expected = blocks[[9, 7, 2, 4], ::-1]
    np.testing.assert_array_equal(expanded.response.matrix, expected)
    with pytest.raises(ValueError, match='Response shape'):
        build(previous)
    save_optimizer_responses(tmp_path, {'coupling': expanded})
    def unexpected(*args, **kwargs):
        pytest.fail('Cache reuse must skip analytical derivatives and SVD factorization')
    monkeypatch.setattr(module, 'skew_quadrupole_derivatives', unexpected)
    monkeypatch.setattr(np.linalg, 'svd', unexpected)
    restored = build(CachedResponses(tmp_path)['coupling']).optimizer
    assert restored.objective(measured) == pytest.approx(.01**2 / 2)
    step = np.linalg.lstsq(expected, [0., -.01, 0., 0.], rcond=None)[0]
    np.testing.assert_allclose(restored.correction_direction(measured), step, atol=1e-14)


def test_coupling_acceptance_uses_active_weights_and_original_reading(
        coupling_response_problem, commissioning_settings):
    module, line, _, _, reference, evaluate = coupling_response_problem
    correction = build_correction(module, line, reference, settings=commissioning_settings)
    opt = correction.optimizer
    opt.settings.rescale_tunes = True
    before = correction.measurement.from_twiss(evaluate())
    before['qx'] += .05
    before.f1001[2] += .01
    after = correction.measurement.from_twiss(evaluate())
    after.dy[0] += .002
    correction._direction(before)
    assert correction._metrics(before)['objective'] == pytest.approx(.01**2/2)

    def accepted():
        return correction.is_accepted(after, before)

    assert not accepted()
    dy = next(t for t in opt.targets if t.tar == ('dy', 'sf.0'))
    dy.weight = 1.
    assert accepted()
    dy.active = False
    after.dy[0] += .01
    assert opt.objective(after) == 0.
    assert not opt.goal(after)  # The physical Dy limit still covers all BPMs.
    after.dy[:] = reference.dy
    after['c_minus'] = .01
    assert not opt.goal(after)


@pytest.fixture
def commissioning_settings(coupling_response_problem):
    module = coupling_response_problem[0]
    settings = copy(module.DEFAULT_COUPLING_CORR_SETTINGS)
    settings.dispersion_weight = 10.
    settings.c_minus_tol = .003
    settings.dispersion_rms_tol = .003
    return settings


def test_commissioning_direction_rescales_residuals_and_reuses_svd(
        coupling_response_problem, commissioning_settings, monkeypatch):
    module, line, knobs, matrix, reference, evaluate = coupling_response_problem
    correction = build_correction(module, line, reference, settings=commissioning_settings)
    opt = correction.optimizer
    assert opt.rcond == 1e-6
    weights = np.tile([1., 1., 1., 1., 10.], 2) / np.sqrt(2)
    scales = np.array([.5, 2.])
    response = matrix[[0, 2, 4, 6, 8, 1, 3, 5, 7, 9]]
    np.testing.assert_allclose([t.weight for t in opt.targets], weights)
    cached = opt.response.svd
    def unexpected(*args, **kwargs):
        pytest.fail('Direction calculation must not track or refactorize')
    monkeypatch.setattr(line, 'twiss', unexpected)
    monkeypatch.setattr(line, 'twiss4d', unexpected)
    monkeypatch.setattr(np.linalg, 'svd', unexpected)
    line.set(knobs, [.002, -.001])
    before = np.array(line.get(knobs))
    tw = correction.measurement.from_twiss(evaluate())
    original = {key: tw[key].copy() for key in ('f1001', 'f1010', 'dy')}
    subset = tw.rows[['sd', 'sf.0']]
    for key in ('f1001', 'f1010'):
        for part in ('real', 'imag'):
            assert np.shares_memory(tw[f'{key}.{part}'], tw[key])
            np.testing.assert_array_equal(subset[f'{key}.{part}'], getattr(subset[key], part))
    r_minus = (tw.f1001 - reference.f1001)[[2, 0]]
    r_plus = (tw.f1010 - reference.f1010)[[2, 0]]
    dy = (tw.dy - reference.dy)[[2, 0]]
    expected_objective = np.mean(abs(r_minus)**2 + abs(r_plus)**2 + 100 * dy**2)

    # Include identical tunes and a crossing of the difference resonance.
    for qx, qy in ((.31, .32), (.35, .30)):
        tw['qx'], tw['qy'] = qx, qy
        for rescale in (False, True):
            rdts = []
            for residual, sign in ((r_minus, -1), (r_plus, 1)):
                factor = 1.
                if rescale:
                    nu, nu0 = qx + sign * qy, reference.qx + sign * reference.qy
                    # Independent sine/phase form of the resonance ratio.
                    factor = (np.exp(1j * np.pi * (nu - nu0))
                              * np.sin(np.pi * nu) / np.sin(np.pi * nu0))
                rdts.append(factor * residual)
            residual = np.column_stack(
                [rdts[0].real, rdts[0].imag, rdts[1].real, rdts[1].imag, dy]).ravel()
            expected = -scales * np.linalg.lstsq(
                weights[:, None] * response * scales, weights * residual, rcond=1e-6)[0]
            opt.settings.rescale_tunes = rescale
            direction = correction._direction(tw)
            np.testing.assert_allclose(direction, expected, atol=1e-14)
            assert opt.objective(tw) == pytest.approx(expected_objective)
            assert opt.response.svd is cached
    np.testing.assert_array_equal(line.get(knobs), before)
    for key, value in original.items():
        np.testing.assert_array_equal(tw[key], value)
    opt.print_metrics(tw, log=lambda *args: None)
    assert module.DEFAULT_COUPLING_CORR_SETTINGS.dispersion_weight == 1.
    assert module.DEFAULT_COUPLING_CORR_SETTINGS.c_minus_tol == .0003


def test_coupling_baseline_rejects_nonfinite_tune_before_solving(coupling_response_problem):
    module, line, knobs, _, reference, evaluate = coupling_response_problem
    correction = build_correction(module, line, reference)
    measured = correction.measurement.from_twiss(evaluate())
    measured['qx'] = np.nan
    result = correction.correct(reading=measured, max_iterations=1, gains=(1.,))
    assert result.report['status'] == 'not_ready'
    assert result.report['error'] == 'Non-finite tunes or coupling'
    assert result.report['iterations_attempted'] == 0
    np.testing.assert_array_equal(line.get(knobs), [0., 0.])


def test_coupling_tolerance_changes_goal_without_changing_objective_or_svd(coupling_response_problem):
    module, line, _, _, reference, evaluate = coupling_response_problem
    correction = build_correction(module, line, reference)
    optimizer = correction.optimizer
    optimizer.c_minus_tol = .003
    twiss = evaluate()
    measured = correction.measurement.from_twiss(twiss)
    weights = [target.weight for target in optimizer.targets]
    objective = optimizer.objective(measured)
    svd = optimizer.response.svd
    assert optimizer.goal(measured) and correction._goal(measured)
    optimizer.c_minus_tol = 3e-4
    assert not optimizer.goal(measured) and not correction._goal(measured)
    assert optimizer.objective(measured) == objective
    assert [target.weight for target in optimizer.targets] == weights
    assert optimizer.response.svd is svd
    assert not hasattr(correction, 'c_minus_tol')


def test_builder_does_not_probe_or_change_trims(coupling_response_problem, monkeypatch):
    module, line, knobs, _, reference, evaluate = coupling_response_problem
    saved = [.012, -.034]
    line.set(knobs, saved)
    def unexpected(*args, **kwargs):
        pytest.fail('Analytical response construction must not probe the machine')
    monkeypatch.setattr(line, 'twiss4d', unexpected)
    monkeypatch.setattr(line, 'twiss', unexpected)
    monkeypatch.setattr(line, 'set', unexpected)
    build_correction(module, line, reference)
    np.testing.assert_array_equal(line.get(knobs), saved)
