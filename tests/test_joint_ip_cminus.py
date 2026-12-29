"""Phase-sensitive coupling predictions without a lattice."""
from types import SimpleNamespace

import numpy as np
import pytest
from measurement_helpers import SyntheticIPFeedback, patch_fit

from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import coupling_and_gradient
from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingSettings


LIMITS = ((0., .004, .004), (.003, .005, .005))


@pytest.fixture
def skew_machine(tmp_path, monkeypatch):
    import xtrack as xt
    from fccee_tuning.responses.ip_references import IPReference
    from fccee_tuning.commissioning.commissioning_settings import IPSettings

    line = xt.Line()
    line.set(['skew', 'feedback'], [0., 0.])
    line.metadata['commissioning'] = dict(fixed_taper_sha256='taper')
    line.metadata['correction_knobs'] = dict(coupling=dict(
        knobs=['skew'], magnet_groups=[['sdy.l']]))
    (tmp_path/'reference.json').write_text('{"reference_sha256": "ref"}')
    settings = IPSettings(momentum_offsets=(.003,))
    machine = SimpleNamespace(qy=3.1, c_minus=.0001)

    def twiss(*, delta0=0., **kwargs):
        names = np.array(['bpm1', 'ipa', 'ipd', 'ipg', 'ipj', 'bpm2', 'sdy.l'])
        data = dict(name=names, delta=np.full(len(names), delta0), qx=2.2, qy=machine.qy + 10*delta0, qs=.01,
                    particle_on_co=None, c_minus=machine.c_minus, c_minus_re_0=0., c_minus_im_0=0.)
        for key in ('x', 'y', 'py', 'alfx', 'alfy', 'dx', 'dy', 'dpy', 'mux', 'muy'):
            data[key] = np.zeros(len(names))
        data['f1001'] = np.full(len(names), line['skew'], complex)
        data['f1010'] = np.zeros(len(names), complex)
        data['betx'] = np.ones(len(names))
        data['bety'] = np.ones(len(names))
        return xt.Table(data, col_names=[key for key, val in data.items() if np.ndim(val)])

    monkeypatch.setattr(line, 'twiss', twiss)
    reference = IPReference(twiss(), tmp_path, {.003: twiss(delta0=.003)})
    history = [dict(orbit=dict(after=dict(x=0., y=0.)), tune_error=[0., 0.])]
    feedback = SyntheticIPFeedback(settings=SimpleNamespace(joint=False), names=['feedback'], incoming_twiss=twiss(), reset=lambda: None,
                               correct=lambda: (twiss(), history))
    return line, reference, feedback, settings, machine, history


def test_chromatic_measurement_uses_one_feedback_setting_for_both_offsets(skew_machine, monkeypatch):
    from dataclasses import replace
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingCorrection

    line, reference, feedback, settings, _, history = skew_machine
    settings = replace(settings, momentum_offsets=(-.003, .003))
    fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS)
    correction = ChromaticDyAndCouplingCorrection(line, reference, feedback, settings, fit, nominal=True)
    twiss = line.twiss
    calls = []

    def correct():
        calls.append('feedback')
        line['feedback'] = .02
        return twiss(), history

    def off_momentum(*, delta0, **kwargs):
        calls.append((delta0, line['feedback']))
        tw = twiss(delta0=delta0, **kwargs)
        tw.y[reference.ip_indices] = delta0
        tw.dy[reference.bpm_indices] = 2 * delta0
        return tw

    monkeypatch.setattr(feedback, 'correct', correct)
    monkeypatch.setattr(line, 'twiss', off_momentum)
    measured = correction.measurement.measure()
    assert calls == ['feedback', (-.003, .02), (.003, .02)]
    assert tuple(measured) == (0., -.003, .003)
    targets = {t.tag: t for t in correction.targets}
    for d in settings.momentum_offsets:
        prefix = f'off_{d:+.4f}_'
        np.testing.assert_allclose(targets[prefix+'ip_y'].tar(measured), d)
        np.testing.assert_allclose(targets[prefix+'dy'].tar(measured), 2 * d)
    np.testing.assert_array_equal(measured.acquisition.feedback_values, [.02])
    assert correction.retained_reading is correction.initial_reading


def test_skew_targets_keep_the_incoming_bpm_reading(skew_machine, monkeypatch):
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingCorrection

    line, reference, feedback, ip, *_ = skew_machine
    bpm = reference.bpm_indices

    def add_bpm_error(self, reading):
        reading.dy[bpm] += [1e-5, -2e-5]

    with monkeypatch.context() as patch:
        patch.setattr('fccee_tuning.corrections.measurement.DispersionMeasurement._apply_noise',
                      add_bpm_error)
        correction = ChromaticDyAndCouplingCorrection(
            line=line, reference=reference, feedback=feedback, ip_settings=ip,
            settings=ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS))

    correction.retain(reading=correction.measure())
    np.testing.assert_array_equal(correction.retained_reading[0.].dy[bpm], [0., 0.])
    targets = {t.tag: t for t in correction.targets}
    np.testing.assert_array_equal(targets['bpm_dy'].value, [1e-5, -2e-5])
    assert targets['ip_dy'].value == 0.


def test_skew_reading_replays_tunes_rdts_and_knobs(skew_machine, monkeypatch):
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import (
        ChromaticDyAndCouplingCorrection, build_chromatic_dy_and_coupling_correction)
    from fccee_tuning.responses.ip_references import measure_chromatic_columns

    line, reference, feedback, settings, machine, history = skew_machine
    fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=.03)
    nominal = ChromaticDyAndCouplingCorrection(line, reference, feedback, settings, fit, nominal=True)
    assert nominal.reference_reading is nominal.initial_reading
    assert reference.off_momentum_twiss[.003] is nominal.initial_reading[.003].twiss
    calls = []

    def perturb(data):
        calls.append(True)
        data['f1001'] += 1e-5
        data['uncertainty']['f1001'] = 1e-5

    monkeypatch.setattr(nominal.measurement.optics_measurement.coupling_measurement, '_apply_noise', perturb)
    matrix = measure_chromatic_columns(nominal, slice(None), lambda msg: None)
    assert not calls
    assert nominal.retained_reading is nominal.initial_reading
    correction = build_chromatic_dy_and_coupling_correction(
        line, reference, feedback, settings, fit,
        response=dict(matrix=matrix), response_spec=nominal.response_spec)
    assert correction.response_spec == nominal.response_spec
    opt = correction.optimizer
    # The phase constraints use the BPM real and imaginary parts. C- itself
    # stays out of the response and of the regularized least-squares fit.
    assert not any('cminus' in tag for tag in opt.response.rows)
    for prefix, limit in [('', .004), ('off_+0.0030_', .005)]:
        for rdt in ('f1001', 'f1010'):
            name = prefix + 'bpm_' + rdt
            group = next(g for g in correction.constraint_groups if g['name'] == name)
            assert len(group['indices']) == 4
            assert group['radius'] == pytest.approx(limit * np.sqrt(2))
            assert opt.constraints[name].limit == group['radius']
    instrument = correction.measurement.optics_measurement.coupling_measurement
    monkeypatch.setattr(instrument, '_apply_noise', perturb)
    line.set(['skew', 'feedback'], [.0001, .02])
    measured = correction.measurement.measure()
    acquisition = measured.acquisition
    assert measured[0.]['f1001', 'bpm1'] == pytest.approx(.00011)
    assert measured[.003].uncertainty['f1001'] == 1e-5
    assert not hasattr(measured, 'value')
    assert opt.response_values(measured)[0] == measured[0.].qx
    np.testing.assert_array_equal(opt.response_values(correction.measurement.read(acquisition)),
                                  opt.response_values(measured))
    assert len(calls) == 2
    metrics = opt.compute_metrics(measured)
    assert metrics['off_momentum']['+0.0030']['bpm_rdt_rms']['f1001'] == pytest.approx(.00011)
    assert opt.goal(measured)
    step = correction.correction_direction(measured)
    assert step[0] == pytest.approx(-.00011, abs=1e-9)

    machine.qy, machine.c_minus = 3.15, .0006
    line.set(['skew', 'feedback'], [-.0002, .03])
    other = correction.measure()
    correction.retain(other)
    correction.correction_direction(other)
    assert correction.bpm_coupling[.003].tune_split == pytest.approx(.02)
    assert not opt.goal(other)
    assert correction.check_goals(other, verify_c_minus=False) == []

    monkeypatch.setattr(line, 'twiss', lambda **kw: pytest.fail('Unexpected Twiss'))
    monkeypatch.setattr(opt.vary[0], 'container', {})
    np.testing.assert_array_equal(correction.correction_direction(measured), step)
    r = np.concatenate([(np.asarray(t.tar(measured)) - t.value) * t.weight for t in opt.targets])
    total = (acquisition.knob_values - correction.initial_reading.acquisition.knob_values) / [v.weight for v in opt.vary]
    assert correction.objective(measured) == pytest.approx(r @ r + .03**2 * (total @ total))
    assert correction.is_accepted(measured, other) is True
    assert correction.is_accepted(other, measured) is False
    # A feasible point can replace an infeasible one even at higher cost.
    with monkeypatch.context() as patch:
        patch.setattr(correction, 'check_goals', lambda m, **kw: [dict(observable='max_ip_dy_m', delta=0.)] if m is measured else [])
        keep, info = correction.is_accepted(other, measured, return_info=True)
        assert keep and info['failures'] == []
        assert info['metrics'] is other.metrics is opt.compute_metrics(other)
        assert info['objective'] > correction.objective(measured)
        assert correction.is_accepted(measured, other) is False
    assert correction.retained_reading is other
    assert correction.bpm_coupling[.003].tune_split == pytest.approx(.07)
    assert opt.compute_metrics(measured) is metrics
    assert opt.goal(measured) and len(calls) == 4
    monkeypatch.setattr(feedback, 'reset', lambda: pytest.fail('Unexpected feedback reset'))
    correction.restore(acquisition)
    assert correction.retained_reading is other
    correction.retain(measured)
    assert correction.twiss is acquisition.twiss
    assert correction.retained_reading.off_momentum_twiss[.003] is acquisition.off_momentum_acquisitions[.003].twiss
    assert correction.retained_reading.acquisition.feedback_history is history
    assert correction.retained_reading is measured
    assert len(calls) == 4
    np.testing.assert_array_equal(line.get(['skew', 'feedback']), [.0001, .02])


def test_skew_fit_applies_physical_direction_to_accepted_reading(skew_machine, monkeypatch):
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import (
        ChromaticDyAndCouplingCorrection, build_chromatic_dy_and_coupling_correction)
    from fccee_tuning.responses.ip_references import measure_chromatic_columns

    line, reference, feedback, settings, _, _ = skew_machine
    fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=.03,
                                         gains=(.5,), max_iterations=2)
    nominal = ChromaticDyAndCouplingCorrection(line, reference, feedback, settings, fit, nominal=True)
    matrix = measure_chromatic_columns(nominal, slice(None), lambda msg: None)
    line.set('skew', 1e-4)
    feedback.incoming_twiss = line.twiss()
    correction = build_chromatic_dy_and_coupling_correction(
        line, reference, feedback, settings, fit,
        response=dict(matrix=matrix), response_spec=nominal.response_spec)
    direction = correction.correction_direction
    proposals = []

    def record(measured, *, return_info):
        assert return_info and measured is correction.retained_reading
        dk, info = direction(measured, return_info=True)
        proposals.append((measured.acquisition.knob_values[0], dk[0]))
        return dk, info

    monkeypatch.setattr(correction, 'correction_direction', record)
    rows = []
    result = correction.correct(report=rows.append)
    assert result is correction.result
    assert correction.history == rows
    assert result['attempts'] == len(rows) == 2
    assert result['stop_reason'] == 'iteration_limit'
    assert all(row['accepted'] for row in rows)
    assert result['accepted_steps'] == len(proposals) == 2
    assert result['objective'] == correction.objective(correction.retained_reading)
    assert proposals[0] == pytest.approx((1e-4, -1e-4), abs=1e-9)
    assert proposals[1][0] == proposals[0][0] + .5 * proposals[0][1]
    assert line['skew'] == proposals[1][0] + .5 * proposals[1][1]
    np.testing.assert_array_equal(correction.retained_knobs, [line['skew']])
    for row in rows:
        assert row['trials'][0]['predicted'] == pytest.approx(row['objective'])


def test_infeasible_skew_direction_stops_before_gain_scan(skew_machine, monkeypatch):
    from fccee_tuning.corrections import corr_chromatic_dy_and_coupling as skew

    line, reference, feedback, settings, _, _ = skew_machine
    fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=.03)
    nominal = skew.ChromaticDyAndCouplingCorrection(
        line, reference, feedback, settings, fit, nominal=True)
    matrix = np.zeros((nominal.optimizer.n_rows, 1))

    def build(matrix):
        return skew.build_chromatic_dy_and_coupling_correction(
            line, reference, feedback, settings, fit,
            response=dict(matrix=matrix), response_spec=nominal.response_spec)

    with pytest.raises(ValueError, match='Response shape'):
        build(matrix[:-1])
    correction = build(matrix)
    failure = dict(success=False, rejected='Nonlinear constraints')
    monkeypatch.setattr(skew.ChromaticDyAndCouplingCorrection, '_search_endpoints', lambda *args, **kwargs: (None, failure))
    monkeypatch.setattr(correction, 'measure', lambda: pytest.fail('Unexpected trial'))
    rows = []
    result = correction.correct(report=rows.append)
    assert result['attempts'] == len(correction.history) == 1
    assert not rows[0]['accepted']
    assert result['initial_objective'] == result['objective']
    assert result['stop_reason'] == 'no_feasible_proposal'
    assert result['accepted_steps'] == 0
    assert rows[0]['trials'] == [] and rows[0]['solver'] == failure
    assert correction.retained_reading is correction.initial_reading
    with pytest.raises(RuntimeError, match='No feasible'):
        correction.correction_direction(correction.retained_reading)


def test_zero_factors_give_finite_search_gradient():
    with np.errstate(all='raise'):
        value, gradient = coupling_and_gradient(np.array([[0., 0., 0.], [0., .01, 0.],
                                                          [0., 0., .02]]), .04)
    assert value == 0.
    np.testing.assert_array_equal(gradient, 0.)


@pytest.mark.parametrize('margin, limits', [(-.01, LIMITS), (1., LIMITS), (np.nan, LIMITS), (0., ())])
def test_phase_margin_requires_valid_bounds(margin, limits):
    with pytest.raises(ValueError, match='Phase prediction'):
        ChromaticDyAndCouplingSettings(phase_margin=margin, bpm_rdt_limits=limits)


def test_bpm_coupling_observable_gradient_and_tune_refresh():
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import BPMCoupling

    rng = np.random.default_rng(76)
    values = rng.normal(size=28)*.002
    model = BPMCoupling(SimpleNamespace(qx=170.25, qy=138.125))
    value = model(values)
    gradient = model.gradient(values)
    h = 1e-8
    fd = [(model(values + h*d) - model(values - h*d))/(2*h) for d in np.eye(len(values))]
    np.testing.assert_allclose(gradient, fd, rtol=1e-6, atol=1e-10)
    model.update_tunes(SimpleNamespace(qx=170.25, qy=138.1875))
    assert model(values) == pytest.approx(value/2)
    np.testing.assert_allclose(model.gradient(values), gradient/2)
    np.testing.assert_array_equal(model.gradient(np.zeros_like(values)), 0.)


def skew_problem(machine, *, initial, **options):
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import (
        ChromaticDyAndCouplingCorrection, build_chromatic_dy_and_coupling_correction)
    from fccee_tuning.responses.ip_references import measure_chromatic_columns

    line, reference, feedback, settings, _, _ = machine
    fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, **options)
    line.set('skew', 0.)
    feedback.incoming_twiss = line.twiss()
    nominal = ChromaticDyAndCouplingCorrection(line, reference, feedback, settings, fit, nominal=True)
    matrix = measure_chromatic_columns(nominal, slice(None), lambda _: None)
    line.set('skew', initial)
    feedback.incoming_twiss = line.twiss()
    return build_chromatic_dy_and_coupling_correction(
        line, reference, feedback, settings, fit,
        response=dict(matrix=matrix), response_spec=nominal.response_spec)


def test_skew_continues_after_repair_then_checks_cminus(skew_machine, monkeypatch):
    _, _, _, _, machine, _ = skew_machine
    machine.c_minus = .0006
    correction = skew_problem(skew_machine, initial=.0004, gains=(.5,))
    # The first half step brings |f1001| below .0003 at higher cost.
    # The second makes a small improvement from a feasible point.
    def cost(measured):
        return 9. if measured is correction.initial_reading else 10. + measured.acquisition.knob_values[0]

    monkeypatch.setattr(correction, 'objective', cost)
    result = correction.correct()
    first, second = correction.history
    assert first['accepted'] and second['accepted']
    assert first['objective'] > second['objective'] > result['initial_objective']
    assert result['stop_reason'] == 'small_improvement'
    assert result['fit_failures'] == []
    assert result['failures'] == result['verification_failures']
    assert [(f['observable'], f['delta']) for f in result['failures']] == [('c_minus', 0.)]


def test_skew_rejected_gains_restore_trims_and_feedback(skew_machine, monkeypatch):
    line, _, feedback, _, _, history = skew_machine
    correction = skew_problem(skew_machine, initial=.0001)
    trials = []

    def correct_feedback():
        trials.append(line['skew'])
        line['feedback'] = len(trials)
        return line.twiss(), history

    monkeypatch.setattr(feedback, 'correct', correct_feedback)
    monkeypatch.setattr(correction, '_search_endpoints', lambda reading: (np.array([.0001]), dict(success=True)))
    result = correction.correct()
    assert result['stop_reason'] == 'stalled'
    assert result['attempts'] == 1 and result['accepted_steps'] == 0
    assert result['objective'] == result['initial_objective']
    assert correction.retained_reading is correction.initial_reading
    np.testing.assert_allclose(trials, [.0002, .00015, .000125])
    np.testing.assert_array_equal(line.get(['skew', 'feedback']), [.0001, 0.])


def test_skew_direction_checks_repaired_step(skew_machine, monkeypatch):
    correction = skew_problem(skew_machine, initial=.009, bpm_repair_fractions=(.75,))
    measured = correction.retained_reading
    failed = dict(success=False)
    step = np.array([-.001])
    info = dict(success=True, bpm_repair_fraction=.75)
    monkeypatch.setattr(correction, '_search_endpoints', lambda reading: (None, failed))
    monkeypatch.setattr(correction, 'repair_proposal', lambda reading, failure: (step, info))
    np.testing.assert_array_equal(correction.correction_direction(measured), step)
    dk, solver = correction.correction_direction(measured, return_info=True)
    np.testing.assert_array_equal(dk, step)
    assert solver == info
    step[0] = np.inf
    for return_info in (False, True):
        with pytest.raises(ValueError, match='Non-finite correction direction'):
            correction.correction_direction(measured, return_info=return_info)


@pytest.mark.parametrize('incoming_beta', [.003, .00574, 1.2])
def test_skew_proposal_uses_the_same_waist_limits_as_twiss(skew_machine, monkeypatch, incoming_beta):
    line, reference, *_ = skew_machine
    twiss = line.twiss

    def with_waist_error(**kwargs):
        tw = twiss(**kwargs)
        tw.alfx[reference.ip_indices] = .038
        tw.betx[reference.ip_indices] *= 1 + incoming_beta
        return tw

    monkeypatch.setattr(line, 'twiss', with_waist_error)
    with np.errstate(all='raise'):
        correction = skew_problem(skew_machine, initial=0.)
    limits = {c.tag: c for c in correction.constraints}
    for name in ('ip_alfx', 'ip_alfy'):
        assert limits[name].limit[0] == pytest.approx(.039)
    for key in ('betx', 'bety'):
        bound = limits['ip_log_'+key]
        delta = bound.center[0] - np.log(reference.twiss[key][reference.ip_indices[0]])
        tol = max(.005, incoming_beta) + .0001
        assert np.expm1(delta + bound.limit[0]) == pytest.approx(tol)
        assert np.expm1(delta - bound.limit[0]) == pytest.approx(-min(tol, 1.))


def test_skew_reload_uses_absolute_waist_limits_without_changing_fit(skew_machine, monkeypatch):
    line, reference, feedback, ip, _, _ = skew_machine
    twiss = line.twiss
    incoming = ip.waist_alpha_tolerance + .01

    def missed_waist(**kwargs):
        tw = twiss(**kwargs)
        tw.alfx[reference.ip_indices] = incoming
        return tw

    monkeypatch.setattr(line, 'twiss', missed_waist)
    feedback.errors = lambda tw: dict(x=0., y=0.)
    correction = skew_problem(skew_machine, initial=0.)
    original = correction.retained_reading
    assert correction.check_goals() == []
    assert correction.settings is correction.optimizer.settings
    assert correction.ip_settings is ip
    assert correction.preservation_limits.waist_alpha_tolerance == pytest.approx(incoming + .001)
    absolute = correction.check_goals(absolute=True)
    assert [issue['observable'] for issue in absolute] == ['max_ip_alpha']
    assert absolute[0]['limit'] == ip.waist_alpha_tolerance
    correction.result = dict(failures=[])

    # The same waist passes the preservation bound but misses the absolute target.
    reloaded = SimpleNamespace(twiss=missed_waist, get=line.get)
    monkeypatch.setattr('fccee_tuning.machine.machine_preparation.load_correction_line', lambda *a, **kw: reloaded)
    check = correction.validate_checkpoint('candidate.json.gz')
    assert check['waist_preservation_limits']['max_ip_alpha'] == pytest.approx(incoming + .001)
    assert not check['target_met']
    assert len(check['acceptance_failures']) == 1
    assert check['acceptance_failures'][0]['observable'] == 'max_ip_alpha'
    assert correction.line is line and correction.retained_reading is original
    assert correction.check_goals() == []


def test_skew_prediction_margins_leave_measured_limits_intact(skew_machine):
    correction = skew_problem(skew_machine, initial=.00027, skew_margin=.2)
    opt = correction.optimizer
    for declared, bound in zip(correction.constraints, opt.constraints, strict=True):
        factor = .8 if declared.tag in ('ip_dy', 'f1001', 'f1010') else 1.
        np.testing.assert_array_equal(bound.limit, np.broadcast_to(declared.limit * factor, np.shape(bound.limit)))
    # The incoming f1001 is within the measured limit but outside the prediction margin.
    assert .8 * correction.ip_settings.ip_rdt_tolerance < .00027 < correction.ip_settings.ip_rdt_tolerance
    assert not correction.violations(correction.retained_reading).any()
    assert not correction.check_goals(correction.retained_reading, verify_c_minus=False)


def test_skew_separates_cminus_from_other_nonlinear_constraints(skew_machine, monkeypatch):
    from fccee_tuning.corrections.constraints import Constraint
    from fccee_tuning.corrections import corr_chromatic_dy_and_coupling as skew

    line, reference, *_ = skew_machine
    twiss = line.twiss
    optimizer = skew.CorrectionOptimizer

    def with_dispersion(**kwargs):
        tw = twiss(**kwargs)
        if kwargs.get('delta0'):
            tw.dy[reference.bpm_indices] = line['skew']
        return tw

    def with_dy_window(*, targets, constraints, **kwargs):
        dy = next(target for target in targets if target.tag == 'off_+0.0030_dy')
        constraints.append(Constraint.nonlinear(
            targets=dy, function=lambda v: (v.mean() - .0002)**2,
            gradient=lambda v: np.full_like(v, 2*(v.mean() - .0002)/len(v)),
            upper=.0001**2, tag='dy_window'))
        return optimizer(targets=targets, constraints=constraints, **kwargs)

    monkeypatch.setattr(line, 'twiss', with_dispersion)
    monkeypatch.setattr(skew, 'CorrectionOptimizer', with_dy_window)
    correction = skew_problem(skew_machine, initial=.0002, max_iterations=1)
    # Changing a tag must have no effect on the C- model or its diagnostics.
    correction.c_minus_constraints[0.].tag = 'synchronous'
    correction.c_minus_constraints[.003].tag = 'off_momentum'
    result = correction.correct()
    assert result['accepted_steps'] == 1
    row, = correction.history
    assert row['solver']['active_constraints'] == ['dy_window']
    assert set(row['solver']['predicted_limits']) == {'synchronous', 'off_momentum', 'dy_window'}
    assert 'active_offsets' not in row['solver']
    # The Dy limit stops the step halfway to zero. Only C- appears in the gain diagnostics.
    assert line['skew'] == pytest.approx(.0001, abs=1e-10)
    trial, = row['trials']
    assert set(trial['predicted_c_minus']) == set(trial['measured_c_minus']) == {'+0.0000', '+0.0030'}
    for d, split in [(0., .1), (.003, .07)]:
        assert correction.c_minus_constraints[d].function is correction.bpm_coupling[d]
        expected = 4 * split * line['skew'] / (1 + 4 * line['skew']**2)
        assert trial['predicted_c_minus'][f'{d:+.4f}'] == pytest.approx(expected)


def test_skew_warning_requires_feasible_descent(skew_machine, monkeypatch):
    correction = skew_problem(skew_machine, initial=.00029, skew_margin=.2)
    opt = correction.optimizer

    def warning(**kwargs):
        return np.array([step]), dict(success=False, active_constraints=[])

    monkeypatch.setattr(opt, 'compute_constrained_lstsq_step', warning)
    # Both steps reduce f1001. Only the larger one satisfies the guarded limit.
    step = -.00001
    dk, info = correction.correction_direction(correction.retained_reading, return_info=True)
    assert dk is None and info['rejected'] == 'No feasible descent step'
    step = -.0002
    dk, info = correction.correction_direction(correction.retained_reading, return_info=True)
    assert dk[0] == step and info['fallback'] == 'feasible descent'


def test_skew_penalty_uses_initial_even_with_a_nominal_response(skew_machine):
    correction = skew_problem(skew_machine, initial=.0001)
    measured = correction.initial_reading
    correction.knob_regularization_weight = 10.
    dk = correction.correction_direction(measured)
    prediction = correction.predicted_objective(measured, dk)
    # Reuse the response with its original clean-machine reference.
    correction.optimizer.response.reference_knobs = (0.,)
    np.testing.assert_array_equal(correction.correction_direction(measured), dk)
    assert correction.predicted_objective(measured, dk) == prediction


def test_wider_endpoint_is_scaled_and_next_proposal_remeasures(skew_machine):
    correction = skew_problem(skew_machine, initial=.003, step_limit=2.)
    dk, info = correction.correction_direction(correction.retained_reading, return_info=True)
    assert not info['first_attempt']['success']
    assert info['search_bound'] == 4.
    assert info['step_fraction'] == pytest.approx(2./info['endpoint_max'])
    assert dk[0] == pytest.approx(-.002)
    correction.set(correction.retained_reading.acquisition.knob_values + dk)
    candidate = correction.measure()
    dk, info = correction.correction_direction(candidate, return_info=True)
    assert info['success'] and 'first_attempt' not in info
    # The second step still penalizes the total change from the initial setting.
    opt = correction.optimizer
    residual = np.concatenate([(np.asarray(t.tar(candidate)) - t.value) * t.weight for t in opt.targets])
    weights = np.concatenate([np.broadcast_to(t.weight, np.shape(t.tar(candidate))) for t in opt.targets])
    column = opt.response.matrix[:, 0] * opt.vary[0].weight * weights
    ridge = correction.knob_regularization_weight
    expected = -(column @ residual - 2.*ridge**2) / (column @ column + ridge**2)
    assert dk[0] == pytest.approx(expected * opt.vary[0].weight, abs=1e-11)


def test_infeasible_phase_constraint_rejects_both_endpoints(skew_machine):
    correction = skew_problem(skew_machine, initial=.003, step_limit=.5)
    dk, info = correction.correction_direction(correction.retained_reading, return_info=True)
    assert dk is None
    assert info['rejected'] == info['first_attempt']['rejected'] == 'Nonlinear constraints'
    assert info['search_bound'] == 1.
    assert correction.line['skew'] == .003


@pytest.mark.parametrize('interrupted', [False, True])
def test_repair_restores_bpm_limits_even_after_failed_solve(skew_machine, monkeypatch, interrupted):
    from fccee_tuning.corrections import corr_chromatic_dy_and_coupling as skew

    correction = skew_problem(skew_machine, initial=.009, bpm_repair_fractions=(.75,))
    optimizer = correction.optimizer
    measured = correction.retained_reading
    limits = {c: np.copy(c.limit) for c in optimizer.constraints}

    def check(ev, reading):
        assert ev is correction and reading is measured
        changed = [c.tag for c in optimizer.constraints if not np.array_equal(c.limit, limits[c])]
        assert changed == ['bpm_f1001', 'off_+0.0030_bpm_f1001']
        if interrupted:
            raise RuntimeError('solver failed')
        return np.array([-1.]), {}

    monkeypatch.setattr(skew.ChromaticDyAndCouplingCorrection, '_search_endpoints', check)
    def retry():
        return correction.repair_proposal(measured, {})
    if interrupted:
        with pytest.raises(RuntimeError, match='solver failed'):
            retry()
    else:
        _, info = retry()
        assert info['bpm_repair_fraction'] == .75
    for constraint, initial in limits.items():
        np.testing.assert_array_equal(constraint.limit, initial)


def test_skew_declaration_changes_probes_and_objective(skew_machine, monkeypatch):
    from fccee_tuning.corrections import corr_chromatic_dy_and_coupling as skew

    original = skew_problem(skew_machine, initial=.0001)

    def with_extra_target(targets, vary):
        measurement = targets[0].action
        extra = measurement.target(lambda reading: [reading[0.].c_minus_re_0, reading[0.].c_minus_im_0],
                                   value=.0001, weight=1/.0002, tag='global_cminus')
        return [extra, *targets], vary

    patch_fit(monkeypatch, skew, with_extra_target)
    changed = skew_problem(skew_machine, initial=.0001)
    assert changed.response_spec['projection_sha256'] != original.response_spec['projection_sha256']
    assert changed.optimizer.n_objectives == original.optimizer.n_objectives + 2
    np.testing.assert_array_equal(changed.optimizer.response.matrix[2:], original.optimizer.response.matrix)
    assert changed.objective(changed.retained_reading) == pytest.approx(original.objective(original.retained_reading) + .5)


def test_skew_predictions_follow_optimizer_row_order(skew_machine, monkeypatch):
    from fccee_tuning.corrections import corr_chromatic_dy_and_coupling as skew

    original = skew_problem(skew_machine, initial=.009)
    patch_fit(monkeypatch, skew, lambda targets, vary: (targets[::-1], vary))
    reordered = skew_problem(skew_machine, initial=.009)

    # Reorder whole blocks while keeping components within each block in physical order.
    assert reordered.response_spec['projection_sha256'] != original.response_spec['projection_sha256']
    first, second = original.optimizer, reordered.optimizer
    indices = {name: i for i, name in enumerate(first.response.rows)}
    order = [indices[name] for name in second.response.rows]
    np.testing.assert_array_equal(second.response_values(reordered.retained_reading),
                                  first.response_values(original.retained_reading)[order])
    np.testing.assert_array_equal(second.response.matrix, first.response.matrix[order])
    assert original.violations(original.retained_reading).any()
    np.testing.assert_array_equal(reordered.violations(reordered.retained_reading), original.violations(original.retained_reading))
