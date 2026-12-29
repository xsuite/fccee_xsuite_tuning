"""Family offsets, chromaticity targets, and restoration of response probes."""

from pathlib import Path
import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import xdeps as xd
import xtrack as xt

from measurement_helpers import patch_fit


@pytest.fixture
def chromaticity_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module('fccee_tuning.corrections.corr_chromaticity')


def sextupole_line():
    elements = {f'{family}.0': xt.Sextupole(length=.3)
                for family in ('sf1a', 'sf2a', 'sd1a', 'sd2a', 'sf1fl')}
    elements['sf1a.1'] = xt.Sextupole(length=.3)
    line = xt.Line(elements=elements, element_names=list(elements))
    line['on_nonlinear'] = .25
    for family, strength in zip(('sf1', 'sf2', 'sd1', 'sd2'), (.2, .3, -.4, -.5)):
        line['base_' + family] = strength
        line.ref['k' + family] = line.ref['base_' + family]
    line['ksf1fl'] = line.ref['ksf1'] + .1
    for name in elements:
        family = name.split('.')[0] if name.startswith('sf1fl') else name[:3]
        line.ref[name].k2 = line.ref['k' + family] * line.ref['on_nonlinear']
    return line


def build_correction(line, reference, response=None):
    from fccee_tuning.commissioning.commissioning_settings import make_commissioning_settings
    from fccee_tuning.corrections.corr_chromaticity import build_chromaticity_correction
    line.metadata['correction_knobs']['switches'] = {'chromaticity': 'on_chromaticity_corr'}
    return build_chromaticity_correction(
        line, reference, settings=make_commissioning_settings().chromaticity, response=response)


def test_chromaticity_offsets_follow_family_expressions_and_reload(
        chromaticity_module, tmp_path):
    line = sextupole_line()
    install = chromaticity_module.install_chromaticity_knobs
    knobs = install(line)
    element_expressions = {name: str(line.ref[name].k2.xdeps.expr)
                           for name in line.element_names}
    assert knobs == ['dksf1_chromaticity', 'dksf2_chromaticity',
                     'dksd1_chromaticity', 'dksd2_chromaticity']
    line[knobs[0]] = .02
    assert line['ksf1'] == .2
    assert line['ksf1.total'] == pytest.approx(.22)
    assert line['base_sf1'] == .2
    assert line['sf1a.0'].k2 == pytest.approx(.055)
    assert line['sf1a.1'].k2 == pytest.approx(.055)
    assert line['sf1fl.0'].k2 == pytest.approx(.08)  # Derived families follow too.
    line['on_nonlinear'] = .5
    assert line['sf1a.0'].k2 == pytest.approx(.11)
    line['base_sf1'] = .4
    assert line['sf1a.0'].k2 == pytest.approx(.21)
    assert {name: str(line.ref[name].k2.xdeps.expr)
            for name in line.element_names} == element_expressions
    line.to_json(tmp_path / 'line.json')
    reloaded = xt.load(tmp_path / 'line.json')
    expression = str(reloaded.ref['ksf1'].xdeps.expr)
    with pytest.raises(AssertionError, match='knobs already exist'):
        install(reloaded)
    assert str(reloaded.ref['ksf1'].xdeps.expr) == expression
    assert reloaded[knobs[0]] == .02
    assert reloaded['sf1a.0'].k2 == pytest.approx(.21)
    reloaded['on_chromaticity_corr'] = 0.
    assert reloaded['sf1a.0'].k2 == pytest.approx(.2)
    assert reloaded['sf1fl.0'].k2 == pytest.approx(.25)


def test_chromaticity_installer_rejects_existing_knob(chromaticity_module):
    line = sextupole_line()
    line['dksd2_chromaticity'] = 2 * line.ref['ksd2']
    before = str(line.ref['ksd2'].xdeps.expr)
    with pytest.raises(AssertionError, match='knobs already exist'):
        chromaticity_module.install_chromaticity_knobs(line)
    assert str(line.ref['ksd2'].xdeps.expr) == before
    assert line['dksd2_chromaticity'] == pytest.approx(-1.)
    assert 'dksf1_chromaticity' not in line.vars
    assert 'on_chromaticity_corr' not in line.vars


def test_beam_specific_chromaticity_families(chromaticity_module):
    line = xt.Line(elements={'s.p': xt.Sextupole(length=.3),
                             's.e': xt.Sextupole(length=.3)})
    families = [name + '.p' for name in chromaticity_module.SEXTUPOLE_FAMILY_KNOBS]
    for family in families:
        line[family] = .2
    line['ksf1.e'] = -.2
    line.ref['s.p'].k2 = line.ref['ksf1.p']
    line.ref['s.e'].k2 = line.ref['ksf1.e']
    knobs = chromaticity_module.install_chromaticity_knobs(line, families=families)
    line[knobs[0]] = .03
    assert line['s.p'].k2 == pytest.approx(.23)
    assert line['s.e'].k2 == pytest.approx(-.2)
    assert line.metadata['correction_knobs']['chromaticity']['family_knobs'] == families


def test_chromaticity_response_and_ideal_targets(chromaticity_module, monkeypatch):
    line = sextupole_line()
    line['on_nonlinear'] = 1.
    knobs = chromaticity_module.install_chromaticity_knobs(line)
    natural, ideal = np.array([-30., -40.]), np.array([2., 3.])
    matrix = np.array([[10., 20., 3., 4.], [-1., -2., -30., -40.]])
    calls = []

    def evaluate(co_guess=None, *, chrom=True, **kwargs):
        assert chrom
        if kwargs:
            assert kwargs['method'] == '4d' and kwargs['delta0'] == 0.
            assert kwargs['delta_chrom'] == 2e-4
            assert kwargs['radiation_integrals'] is False
        calls.append(line['on_nonlinear'])
        values = natural + line['on_nonlinear'] * (ideal - natural)
        values += matrix @ np.array(line.get(knobs))
        return xd.Table(dict(name=np.array(['ip']), particle_on_co=object(),
                             completed_init='periodic', periodic=True, dqx=values[0], dqy=values[1]),
                        col_names=['name'])

    reference = evaluate()
    monkeypatch.setattr(line, 'twiss', evaluate)
    correction = build_correction(line, reference)
    opt = correction.optimizer
    assert opt.actions == [correction.measurement] and opt.action_twiss is None
    assert all(target.action is correction.measurement for target in opt.targets)
    assert correction.measurement.twiss_kwargs == dict(chrom=True, delta_chrom=2e-4)
    np.testing.assert_allclose(opt.response.matrix, matrix)
    assert line['on_nonlinear'] == 1.
    assert opt.reference_twiss is reference
    np.testing.assert_array_equal(line.get(knobs), np.zeros(4))
    np.testing.assert_array_equal(opt.ideal_chromaticities, ideal)
    assert calls[1:] == [1.] * 8  # Only the centered response probes.
    line['on_nonlinear'] = 1.
    tw = evaluate()
    assert opt.goal(tw)
    tw['dqx'] += .2
    tw['dqy'] -= .3
    assert not opt.goal(tw)
    count = len(calls)
    status = opt.target_status(ret=True, action_results=[tw])
    np.testing.assert_allclose(status.residue, [.2, -.3])
    before = np.array(line.get(knobs))
    opt.run_lstsq(action_results=[tw])
    step = np.array(line.get(knobs)) - before
    np.testing.assert_allclose(matrix @ step, [-.2, .3])
    assert len(calls) == count
    missing = xd.Table(dict(name=np.array(['ip'])), col_names=['name'])
    assert not opt.goal(missing)
    assert opt.compute_metrics(missing)['chromaticity_error'] is None
    opt.print_metrics(missing, log=lambda *args: pytest.fail('No chromaticity data'))


def test_chromaticity_step_uses_active_targets_and_trims(chromaticity_module, monkeypatch):
    line = sextupole_line()
    knobs = chromaticity_module.install_chromaticity_knobs(line)
    reference = xd.Table(dict(name=np.array(['ip']), dqx=2., dqy=3.), col_names=['name'])
    matrix = np.array([[1., 2., 3., 4.], [4., 3., 2., 1.]])

    def unexpected(*args, **kwargs):
        pytest.fail('A cached chromaticity step must not track')

    monkeypatch.setattr(line, 'twiss4d', unexpected)
    monkeypatch.setattr(line, 'twiss', unexpected)
    correction = build_correction(line, reference, response=matrix)
    opt = correction.optimizer
    measured = correction.measurement.from_twiss(reference)
    measured['dqx'], measured['dqy'] = 2.5, -10.
    opt.targets[1].active = False
    opt.targets[0].weight = 3.
    opt.vary[0].active = False
    metrics = opt.compute_metrics(measured)
    assert metrics['objective'] == pytest.approx(1.5**2)
    np.testing.assert_allclose(metrics['chromaticity_error'], [.5, -13.])
    direction = opt.correction_direction(measured)
    expected = -.5 * matrix[0, 1:] / np.sum(matrix[0, 1:]**2)
    np.testing.assert_allclose(direction, np.r_[0., expected], atol=1e-14)
    np.testing.assert_array_equal(line.get(knobs), np.zeros(4))


def test_added_chromaticity_target_controls_backtracking(chromaticity_module, monkeypatch):
    line = sextupole_line()
    knobs = chromaticity_module.install_chromaticity_knobs(line)

    def add_sum(targets, vary):
        measurement = targets[0].action
        extra = measurement.target(lambda tw: tw.dqx + tw.dqy, value=6., weight=2., tol=1e-8, tag='sum')
        return [*targets, extra], vary

    def twiss(**kwargs):
        x, y, _, _ = line.get(knobs)
        return xd.Table(dict(name=np.array(['ip']), particle_on_co=object(),
                             dqx=2.+error+x, dqy=3.+response_y*y), col_names=['name'])

    error, response_y = 0., 1.
    patch_fit(monkeypatch, chromaticity_module, add_sum)
    monkeypatch.setattr(line, 'twiss4d', twiss)
    correction = build_correction(line, twiss())
    opt = correction.optimizer
    np.testing.assert_allclose(opt.response.matrix[-1], [1., 1., 0., 0.])
    # The actual machine has no vertical response. The full step improves Q'
    # in isolation, but changes the sum too much. The half step improves the fit.
    error, response_y = 1., 0.
    result = correction.correct(reading=correction.measurement.run(), max_iterations=1, gains=(1., .5))
    full, half = result.report['trials']
    assert full['after']['chromaticity_error'][0] == pytest.approx(4/9)
    assert full['after']['objective'] > 1. and not full['accepted']
    assert half['after']['objective'] < 1. and half['accepted']
    np.testing.assert_allclose(line.get(knobs), [-5/18, 2/9, 0., 0.], atol=1e-10)


def test_chromaticity_probes_restore_on_failure(chromaticity_module, monkeypatch):
    line = sextupole_line()
    knobs = chromaticity_module.install_chromaticity_knobs(line)
    line.set(knobs, [.01, .02, .03, .04])
    before = line.get(knobs)
    def fail(co_guess, **kwargs):
        raise ValueError('Failed chromatic Twiss')
    monkeypatch.setattr(line, 'twiss', fail)
    with pytest.raises(ValueError, match='Failed chromatic Twiss'):
        build_correction(
            line, SimpleNamespace(particle_on_co=object()))
    assert line.get(knobs) == before


def test_chromaticity_ideal_probes_restore_measurement_after_failure(chromaticity_module, monkeypatch):
    line = sextupole_line()
    knobs = chromaticity_module.install_chromaticity_knobs(line)
    reference = xd.Table(dict(name=np.array(['ip']), dqx=2., dqy=3.,
                              particle_on_co=object()), col_names=['name'])
    measurement = chromaticity_module.ChromaticityMeasurement(line)
    draws = []
    monkeypatch.setattr(chromaticity_module, 'ChromaticityMeasurement', lambda *a, **kw: measurement)
    monkeypatch.setattr(measurement, '_apply_noise', lambda data: draws.append(True))
    def evaluate(**kwargs):
        if line[knobs[0]] < 0:
            raise ValueError('Failed negative probe')
        return reference
    monkeypatch.setattr(line, 'twiss4d', evaluate)
    with pytest.raises(ValueError, match='Failed negative probe'):
        build_correction(line, reference)
    assert not draws
    np.testing.assert_array_equal(line.get(knobs), np.zeros(4))
    measurement.run()
    assert draws == [True]



def test_chromaticity_builder_leaves_nonlinear_strength_unchanged_on_failure(chromaticity_module, monkeypatch):
    line = sextupole_line()
    chromaticity_module.install_chromaticity_knobs(line)
    def fail(co_guess, *, chrom, **kwargs):
        assert chrom and line['on_nonlinear'] == .25
        raise ValueError('Failed nominal chromatic Twiss')
    monkeypatch.setattr(line, 'twiss', fail)
    with pytest.raises(ValueError, match='Failed nominal chromatic Twiss'):
        build_correction(
            line, xd.Table(dict(name=np.array(['ip']), particle_on_co=object(),
                                dqx=2., dqy=3.), col_names=['name']))
    assert line['on_nonlinear'] == .25


def test_chromaticity_measurement_reuses_chromatic_twiss_and_caches_readout(chromaticity_module):
    calls = []
    co_guess = object()
    chromatic = xd.Table(dict(name=np.array([]), particle_on_co=co_guess, dqx=2., dqy=3.), col_names=['name'])
    def twiss4d(**kwargs):
        calls.append(kwargs)
        return chromatic
    measurement = chromaticity_module.ChromaticityMeasurement(SimpleNamespace(twiss4d=twiss4d))
    source = xd.Table(dict(name=np.array([]), particle_on_co=co_guess), col_names=['name'])
    measured = measurement.from_twiss(source)
    assert measured.dqx == 2. and measured.dqy == 3.
    assert measurement.read(measured.acquisition).dqx == 2.
    assert len(calls) == 1 and calls[0] == dict(chrom=True, delta_chrom=2e-4, co_guess=co_guess)
    assert measured.uncertainty == dict(dqx=0., dqy=0.)
    measurement.from_twiss(chromatic)
    assert len(calls) == 1
    measurement.run(co_guess=co_guess)
    assert len(calls) == 2  # One chromatic Twiss per trial, without a second extraction call.
    chromatic['dqx'] = np.nan
    with pytest.raises(ValueError, match='Non-finite chromaticity'):
        measurement.from_twiss(chromatic)


@pytest.mark.parametrize('fail_trials', [False, True])
def test_direct_chromaticity_trials_backtrack_and_restore(chromaticity_module, monkeypatch, fail_trials):
    line = sextupole_line()
    knobs = chromaticity_module.install_chromaticity_knobs(line)
    matrix = np.array([[10., 20., 3., 4.], [-1., -2., -30., -40.]])
    state = dict(error=np.zeros(2), response_scale=1.)
    def twiss(**kwargs):
        trims = np.array(line.get(knobs))
        if fail_trials and np.any(trims):
            raise ValueError('Trial unstable')
        values = np.array([2., 3.]) + state['error'] + state['response_scale'] * matrix @ trims
        return xd.Table(dict(name=np.array(['ip']), particle_on_co=object(),
            completed_init='periodic', periodic=True, dqx=values[0], dqy=values[1]), col_names=['name'])
    monkeypatch.setattr(line, 'twiss', twiss)
    # Build the response before turning on synthetic errors and response mismatch.
    fail_trials, requested_failure = False, fail_trials
    correction = build_correction(line, twiss())
    optimizer = correction.optimizer
    state.update(error=np.array([1., -2.]), response_scale=3.)
    fail_trials = requested_failure
    measured = correction.measurement.run()
    direction = optimizer.correction_direction(measured)
    np.testing.assert_allclose(matrix @ direction, -state['error'], atol=1e-9)
    result = correction.correct(reading=measured, max_iterations=1, gains=(1., .5))
    assert not result.report['trials'][0]['accepted']
    if fail_trials:
        assert result.report['status'] == 'stalled'
        np.testing.assert_array_equal(line.get(knobs), np.zeros(4))
        assert result.retained_reading is measured
    else:
        assert result.report['trials'][1]['accepted']
        np.testing.assert_allclose(line.get(knobs), .5 * direction)
        assert optimizer.compute_metrics(result.retained_reading)['objective'] == pytest.approx(1.25)
