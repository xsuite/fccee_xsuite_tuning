"""Skew-sextupole circuits, off-momentum measurements and direct trial acceptance."""

from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt

import corr_chromatic_coupling as module
from beam_measurements import ChromaticCouplingMeasurement


def skew_sextupole_line():
    line = xt.Line(elements={f'ssxt.{arc}.p': xt.Sextupole(length=.39, k2=.2, k2s=.1,
                                shift_x=2e-4, ksl=[0., .001]) for arc in range(8)})
    line['on_nonlinear'] = 1.
    line.metadata['tuning_errors'] = dict(magnets={f'ssxt.{arc}.p':
        dict(names=[f'ssxt.{arc}.p'], arc_index=arc) for arc in range(8)})
    line.metadata['correction_knobs'] = dict(switches={})
    return line


def test_installed_arc_knobs_preserve_existing_fields_and_reload(tmp_path):
    line = skew_sextupole_line()
    before = line.get_table().s.copy()
    knobs = module.install_chromatic_coupling_knobs(line)
    assert len(knobs) == 8
    line[knobs[2]] = .039
    sext = line.get('ssxt.2.p')
    assert sext.k2s == pytest.approx(.2)
    assert sext.k2 == .2 and sext.ksl[1] == .001 and sext.shift_x == 2e-4
    assert line.get('ssxt.3.p').k2s == .1
    np.testing.assert_array_equal(line.get_table().s, before)
    line['on_nonlinear'] = .5
    assert sext.k2s == pytest.approx(.15)
    line['on_chromatic_coupling_corr'] = 0.
    assert sext.k2s == .1
    line['on_chromatic_coupling_corr'] = 1.
    line.to_json(tmp_path/'machine.json')
    restored = xt.load(tmp_path/'machine.json')
    assert restored.get('ssxt.2.p').k2s == pytest.approx(.15)
    assert restored.metadata['correction_knobs']['chromatic_coupling']['units'] == 'm^-2'
    with pytest.raises(AssertionError, match='already exist'):
        module.install_chromatic_coupling_knobs(line)


@pytest.fixture
def problem(monkeypatch, temp_context_default_func):
    line = skew_sextupole_line()
    knobs = module.install_chromatic_coupling_knobs(line)
    line['ordinary'] = 0.
    matrix = np.exp(2j*np.pi*np.arange(8)/8)
    p = SimpleNamespace(line=line, knobs=knobs, matrix=matrix, calls=[], mode='success',
                        refinement_calls=[], phase_draws=0)
    def twiss4d(*, delta0=0., chrom=False, co_guess=None, **kwargs):
        assert chrom is False
        p.calls.append((delta0, co_guess))
        if line[knobs[0]] != 0.:
            if p.mode == 'probe_failure':
                raise RuntimeError('Unstable probe')
            if p.mode == 'interrupt':
                raise KeyboardInterrupt
            if p.mode == 'unexpected':
                raise KeyError('Unexpected error')
        slope = .6 + .3j + matrix @ np.array(line.get(knobs)) + line['ordinary']
        g_plus = 1j + 10 * matrix @ np.array(line.get(knobs))
        return xt.Table(dict(name=np.array(['septum.p']), particle_on_co=object(),
            f1001=np.array([.001 + delta0*slope + 3e3*delta0**3]),
            f1010=np.array([.002j + delta0*g_plus]),
            c_minus=.01 if p.mode == 'bad_coupling' else .0002,
            original_ready=True), col_names=['name', 'f1001', 'f1010'])
    monkeypatch.setattr(line, 'twiss4d', twiss4d)
    p.reference = line.twiss4d()
    p.measurement = ChromaticCouplingMeasurement(line, observation_name='septum.p', delta_step=1e-4)
    p.settings = SimpleNamespace(
        coupling=SimpleNamespace(c_minus_tol=.003),
        polishing=SimpleNamespace(c_minus_tol=.0003, max_iterations=40),
        chromatic_coupling=SimpleNamespace(observation_name='septum.p', delta_step=1e-4,
            response_step=.01, rcond=1e-9, g_minus_tol=.05, max_iterations=10,
            gains=(1., .5, .25, .125, .0625),
            relative_improvement=1e-6))
    return p


def test_measurement_central_difference_and_shared_cache(problem):
    p = problem
    p.calls.clear()
    measured = p.measurement.from_twiss(p.reference)
    assert measured.g_minus == pytest.approx(.60003+.3j)
    assert measured.g_plus == pytest.approx(1j)
    assert p.calls == [(1e-4, p.reference.particle_on_co), (-1e-4, p.reference.particle_on_co)]
    assert measured.acquisition.get(p.measurement).g_minus == measured.g_minus
    assert len(p.calls) == 2
    assert measured.uncertainty['g_minus'] == 0.


def test_response_and_minimum_norm_direction(problem):
    p = problem
    optimizer = module.build_chromatic_coupling_corr_optimizer(p.line, p.reference,
        measurement=p.measurement, settings=p.settings.chromatic_coupling)
    np.testing.assert_allclose(optimizer.response.matrix, [p.matrix.real, p.matrix.imag], atol=1e-12)
    measured = p.measurement.from_twiss(p.reference)
    direction = optimizer.correction_direction(measured)
    residual = np.array([measured.g_minus.real, measured.g_minus.imag])
    expected = -np.linalg.pinv(optimizer.response.matrix) @ residual
    np.testing.assert_allclose(direction, expected)
    assert optimizer.goal(SimpleNamespace(g_minus=.01, g_plus=1e10))
    assert optimizer.response.svd is optimizer.response.svd
    checks = optimizer.preparation_report['momentum_checks']
    assert [check['delta_step'] for check in checks] == [5e-5, 1e-4, 2e-4]
    assert checks[2]['g_minus_difference'][0] == pytest.approx(9e-5)
    np.testing.assert_allclose(optimizer.preparation_report['column_differences'], 0., atol=1e-12)
    assert all(delta != 0 for delta, _ in p.calls[1:])
    np.testing.assert_array_equal(p.line.get(p.knobs), np.zeros(8))


def test_response_failure_restores_probe(problem):
    p = problem
    p.mode = 'probe_failure'
    with pytest.raises(RuntimeError, match='Unstable probe'):
        module.build_chromatic_coupling_response(p.line, p.reference,
            measurement=p.measurement, knobs=p.knobs, step=.01)
    np.testing.assert_array_equal(p.line.get(p.knobs), np.zeros(8))


def test_rank_deficiency_rejected(problem):
    p = problem
    p.matrix[:] = 1.
    with pytest.raises(ValueError, match='rank two'):
        module.build_chromatic_coupling_corr_optimizer(p.line, p.reference,
            measurement=p.measurement, settings=p.settings.chromatic_coupling)



def test_lazy_response_and_direct_correction_without_other_trims(problem):
    p = problem
    p.mode = 'bad_coupling'
    correction = module.ChromaticCouplingCorrection(p.line, settings=p.settings.chromatic_coupling)
    assert not hasattr(correction, 'enabled') and correction.optimizer is None
    assert len(p.calls) == 1  # Constructing a stage does not measure.
    measured = p.measurement.from_twiss(p.reference)
    assert not correction.goal(measured)
    result = correction.correct(measured=measured, max_iterations=1, gains=(1., .5))
    assert result.report['target_met']
    assert result.report['status'] == 'converged'
    assert result.twiss.c_minus == .01  # The stage does not recover or gate on-momentum coupling.
    assert result.report['after']['g_plus_abs'] > 1.
    assert p.line['ordinary'] == 0.
    assert not result.report['alternate_orbit'] and not result.report['alternate_tunes']
    optimizer, svd = correction.optimizer, correction.optimizer.response.svd
    calls = len(p.calls)
    again = correction.correct(measured=result.measurement, max_iterations=1, gains=(1.,))
    assert correction.optimizer is optimizer and optimizer.response.svd is svd
    assert len(p.calls) == calls and again.measurement is result.measurement


@pytest.mark.parametrize('mode', ['probe_failure', 'interrupt', 'unexpected'])
def test_failed_direct_trials_restore_skew_trims(problem, mode):
    p = problem
    correction = module.ChromaticCouplingCorrection(p.line, settings=p.settings.chromatic_coupling)
    measured = p.measurement.from_twiss(p.reference)
    correction.correct(measured=measured, max_iterations=0, gains=(1.,))
    p.mode = mode
    before = p.line.get(p.knobs)
    if mode == 'unexpected':
        with pytest.raises(KeyError):
            correction.correct(measured=measured, max_iterations=1, gains=(1., .5))
    else:
        result = correction.correct(measured=measured, max_iterations=1, gains=(1., .5))
        assert result.report['status'] == ('interrupted' if mode == 'interrupt' else 'stalled')
        assert result.measurement is measured
    np.testing.assert_array_equal(p.line.get(p.knobs), before)
    assert p.line['ordinary'] == 0.


def test_backtracking_uses_direct_measurement_and_keeps_accepted_step(problem, monkeypatch):
    p = problem
    correction = module.ChromaticCouplingCorrection(p.line, settings=p.settings.chromatic_coupling)
    measured = p.measurement.from_twiss(p.reference)
    correction.correct(measured=measured, max_iterations=0, gains=(1.,))
    def readout(data, twiss):
        if np.linalg.norm(p.line.get(p.knobs)) > .25:
            data['g_minus'] += 2.
    monkeypatch.setattr(correction.measurement, '_apply_systematics', readout)
    result = correction.correct(measured=measured, max_iterations=1, gains=(1., .5))
    full, half = result.report['trials']
    assert not full['accepted'] and half['accepted']
    assert result.report['status'] == 'iteration_limit'
    assert p.line['ordinary'] == 0.
    accepted = np.array(p.line.get(p.knobs))
    p.mode = 'probe_failure'
    failed = correction.correct(measured=result.measurement, max_iterations=1, gains=(1., .5))
    assert failed.report['status'] == 'stalled'
    assert failed.measurement is result.measurement
    np.testing.assert_array_equal(p.line.get(p.knobs), accepted)
