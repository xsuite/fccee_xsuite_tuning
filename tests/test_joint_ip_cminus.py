"""Phase-sensitive coupling predictions without a lattice."""
from types import SimpleNamespace

import numpy as np
import pytest

from joint_ip_cminus import CouplingConstraint, coupling_and_gradient, phase_constraints
from corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingSettings, propose


LIMITS = ((0., .004, .004), (.003, .005, .005))


@pytest.fixture
def skew_machine(tmp_path, monkeypatch):
    import xtrack as xt
    from corr_ip import Model, IPSettings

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
        data = dict(name=names, qx=2.2, qy=machine.qy + 10*delta0, qs=.01,
                    particle_on_co=None, c_minus=machine.c_minus, c_minus_re_0=0., c_minus_im_0=0.)
        for key in ('x', 'y', 'py', 'alfx', 'alfy', 'dx', 'dy', 'dpy', 'mux', 'muy'):
            data[key] = np.zeros(len(names))
        data['f1001'] = np.full(len(names), line['skew'], complex)
        data['f1010'] = np.zeros(len(names), complex)
        data['betx'] = np.ones(len(names))
        data['bety'] = np.ones(len(names))
        return xt.Table(data, col_names=[key for key, val in data.items() if np.ndim(val)])

    monkeypatch.setattr(line, 'twiss', twiss)
    kw = dict(radiation_method='kick_as_co', delta0=0., steps_R_matrix={})
    model = Model(line, twiss(), kw, tmp_path)
    history = [dict(orbit=dict(after=dict(x=0., y=0.)), tune_error=[0., 0.])]
    feedback = SimpleNamespace(settings=SimpleNamespace(joint=False), names=['feedback'], base=twiss(), reset=lambda: None,
                               correct=lambda: (twiss(), history))
    return model, feedback, settings, machine, history


def test_skew_reading_replays_tunes_rdts_and_knobs(skew_machine, monkeypatch):
    from corr_chromatic_dy_and_coupling import (
        ChromaticDyAndCouplingCorrection, build_chromatic_dy_and_coupling_optimizer)
    from ip_references import measure_chromatic_columns

    model, feedback, settings, machine, history = skew_machine
    line = model.line
    fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=.03)
    nominal = ChromaticDyAndCouplingCorrection(model, feedback, settings, None, fit)
    calls = []

    def perturb(data):
        calls.append(True)
        data['f1001'] += 1e-5
        data['uncertainty']['f1001'] = 1e-5

    monkeypatch.setattr(nominal.measurement.optics.coupling_measurement, '_apply_noise', perturb)
    matrix = measure_chromatic_columns(nominal, slice(None), lambda msg: None)
    assert not calls
    correction = ChromaticDyAndCouplingCorrection(
        model, feedback, settings, {.003: line.twiss(delta0=.003)}, fit)
    assert correction.spec == nominal.spec
    opt = build_chromatic_dy_and_coupling_optimizer(correction, dict(matrix=matrix))
    # The phase constraints use the BPM real and imaginary parts. C- itself
    # stays out of the response and of the regularized least-squares fit.
    assert not any('cminus' in tag for tag in opt.response.rows)
    for prefix, limit in [('', .004), ('off_+0.0030_', .005)]:
        for rdt in ('f1001', 'f1010'):
            name = prefix + 'bpm_' + rdt
            group = next(g for g in correction.constraints if g['name'] == name)
            assert len(group['indices']) == 4
            scales = correction.measurement.scales[group['indices']]
            np.testing.assert_allclose(group['radius'] * scales, limit * np.sqrt(2))
    instrument = correction.measurement.optics.coupling_measurement
    monkeypatch.setattr(instrument, '_apply_noise', perturb)
    line.set(['skew', 'feedback'], [.0001, .02])
    acquisition = correction.acquire()
    measured = correction.measurement.from_acquisition(acquisition)
    assert measured[0.]['f1001', 'bpm1'] == pytest.approx(.00011)
    assert measured[.003].uncertainty['f1001'] == 1e-5
    assert measured['value', 0] == measured[0.].qx
    np.testing.assert_array_equal(correction.measurement.from_acquisition(acquisition).vector,
                                  measured.vector)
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
    assert opt.constraints['+0.0030'].function.tune_split == pytest.approx(.02)
    assert not opt.goal(other)
    assert correction.acceptance(other, verify_c_minus=False) == []

    monkeypatch.setattr(line, 'twiss', lambda **kw: pytest.fail('Unexpected Twiss'))
    monkeypatch.setattr(opt.vary[0], 'container', {})
    np.testing.assert_array_equal(correction.correction_direction(measured), step)
    r = (measured.vector - correction.target)[:opt.n_objectives]
    total = (acquisition.knob_values - correction.entrance.acquisition.knob_values) / correction.spec['scales']
    assert correction.objective(measured) == pytest.approx(r @ r + .03**2 * (total @ total))
    assert correction.is_accepted(measured, other) is True
    assert correction.is_accepted(other, measured) is False
    # A feasible point can replace an infeasible one even at higher cost.
    with monkeypatch.context() as patch:
        patch.setattr(correction, 'trial_failures', lambda m: ['ip_dy'] if m is measured else [])
        keep, info = correction.is_accepted(other, measured, return_info=True)
        assert keep and info['failures'] == []
        assert info['objective'] > correction.objective(measured)
        assert correction.is_accepted(measured, other) is False
    assert correction.measured is other
    assert opt.constraints['+0.0030'].function.tune_split == pytest.approx(.07)
    assert opt.compute_metrics(measured) == metrics
    assert opt.goal(measured) and len(calls) == 4
    monkeypatch.setattr(feedback, 'reset', lambda: pytest.fail('Unexpected feedback reset'))
    correction.restore(acquisition)
    assert correction.measured is other
    correction.retain(measured)
    assert correction.last_twiss is acquisition[0.].twiss
    assert correction.last_off[.003] is acquisition[.003].twiss
    assert correction.last_feedback is history[-1]
    assert correction.last_vector is measured.vector
    assert len(calls) == 4
    np.testing.assert_array_equal(line.get(['skew', 'feedback']), [.0001, .02])


def test_skew_fit_applies_physical_direction_to_accepted_reading(skew_machine, monkeypatch):
    from corr_chromatic_dy_and_coupling import (
        ChromaticDyAndCouplingCorrection, fit_chromatic_dy_and_coupling)
    from ip_references import measure_chromatic_columns

    model, feedback, settings, _, _ = skew_machine
    line = model.line
    fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=.03,
                                         gains=(.5,), max_iterations=2)
    nominal = ChromaticDyAndCouplingCorrection(model, feedback, settings, None, fit)
    matrix = measure_chromatic_columns(nominal, slice(None), lambda msg: None)
    clean_off = {.003: line.twiss(delta0=.003)}
    line.set('skew', 1e-4)
    feedback.base = line.twiss()
    correction = ChromaticDyAndCouplingCorrection(model, feedback, settings, clean_off, fit)
    direction = correction.correction_direction
    proposals = []

    def record(measured, *, return_info):
        assert return_info and measured is correction.measured
        dk, info = direction(measured, return_info=True)
        proposals.append((measured.acquisition.knob_values[0], dk[0]))
        return dk, info

    monkeypatch.setattr(correction, 'correction_direction', record)
    rows = []
    result = fit_chromatic_dy_and_coupling(correction, dict(matrix=matrix), rows.append)
    assert result['accepted_steps'] == len(proposals) == 2
    assert result['objective'] == correction.objective(correction.measured)
    assert proposals[0] == pytest.approx((1e-4, -1e-4), abs=1e-9)
    assert proposals[1][0] == proposals[0][0] + .5 * proposals[0][1]
    assert line['skew'] == proposals[1][0] + .5 * proposals[1][1]
    assert result['u'][0] == pytest.approx((line['skew'] - 1e-4) / correction.spec['scales'][0])
    for row in rows:
        assert row['trials'][0]['predicted'] == pytest.approx(row['objective'])


def test_infeasible_skew_direction_stops_before_gain_scan(skew_machine, monkeypatch):
    import corr_chromatic_dy_and_coupling as skew

    model, feedback, settings, _, _ = skew_machine
    fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=.03)
    correction = skew.ChromaticDyAndCouplingCorrection(
        model, feedback, settings, {.003: model.line.twiss(delta0=.003)}, fit)
    response = dict(matrix=np.zeros((len(correction.target), 1)))
    failure = dict(success=False, rejected='Nonlinear C- constraints')
    monkeypatch.setattr(skew, 'propose', lambda *args, **kwargs: (None, failure))
    monkeypatch.setattr(correction, 'measure', lambda: pytest.fail('Unexpected trial'))
    rows = []
    result = skew.fit_chromatic_dy_and_coupling(correction, response, rows.append)
    assert result['stop_reason'] == 'no_feasible_proposal'
    assert result['accepted_steps'] == 0
    assert rows[0]['trials'] == [] and rows[0]['solver'] == failure
    assert correction.measured is correction.entrance
    with pytest.raises(RuntimeError, match='No feasible'):
        correction.correction_direction(correction.measured)


def test_complex_prediction_and_knob_derivative():
    rng = np.random.default_rng(132613)
    n = 15
    matrix = rng.normal(size=(4*n, 4))
    vector = rng.normal(size=4*n)
    scales = [.003, .003, .002, .002]
    rows = [(slice(i*n, (i+1)*n), scale) for i, scale in enumerate(scales)]
    c = CouplingConstraint(matrix, vector, rows, .047, .0005)
    step = rng.normal(size=4)
    fr, fi, gr, gi = [scale*(vector + matrix @ step)[sl] for sl, scale in rows]
    f, g = fr + 1j*fi, gr + 1j*gi
    p = abs(f-g)*abs(f-g.conjugate())
    expected = 4*.047*np.mean(np.sqrt(p)/(1+4*p))
    assert c.evaluate(step) == pytest.approx(expected)
    assert c.remaining(step) == pytest.approx(1 - expected/.0005)
    h = 1e-6
    fd = [(c.remaining(step+h*d) - c.remaining(step-h*d))/(2*h) for d in np.eye(4)]
    np.testing.assert_allclose(c.jacobian(step), fd, rtol=1e-6, atol=1e-9)
    step[:] = 0.
    assert c.evaluate(step) != expected


def test_zero_factors_give_finite_search_gradient():
    with np.errstate(all='raise'):
        value, gradient = coupling_and_gradient(np.array([[0., 0., 0.], [0., .01, 0.],
                                                          [0., 0., .02]]), .04)
    assert value == 0.
    np.testing.assert_array_equal(gradient, 0.)


def test_prediction_reanchors_after_removing_global_rows():
    slices = {}
    for i, prefix in enumerate(('', 'off_-0.0030_')):
        offset = 6*i
        slices[prefix+'global_cminus'] = (slice(offset, offset+2), .0001)
        for j, part in enumerate(('f1001_real', 'f1001_imag', 'f1010_real', 'f1010_imag')):
            k = offset + 2 + j
            slices[prefix+'bpm_'+part] = (slice(k, k+1), .001*(i+1))
    ev = SimpleNamespace(slices=slices, fit_rows=np.tile([False, False, True, True, True, True], 2),
        last_twiss=SimpleNamespace(qx=390.2, qy=331.25),
        last_off={-.003: SimpleNamespace(qx=390.2, qy=331.3)},
        base_off={-.003: SimpleNamespace(c_minus=.0006)},
        fit=ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=.03),
        settings=SimpleNamespace(c_minus_tolerance=.0005, off_coupling_growth=1.2))
    matrix = np.zeros((8, 1))
    vector = np.array([1., 0., 0., 0., 3., 0., 1., 0.])
    constraints = phase_constraints(ev, matrix, vector)
    on, off = constraints['+0.0000'], constraints['-0.0030']
    assert on.limit == pytest.approx(.97*.0005)
    assert off.limit == pytest.approx(.97*1.2*.0006)
    assert on.evaluate(np.zeros(1)) == pytest.approx(.2*.001/(1+4*.001**2))
    assert off.evaluate(np.zeros(1)) == pytest.approx(.4*.004/(1+4*.004**2))
    vector[4] = 2.
    ev.last_off[-.003].qy = 331.25
    updated = phase_constraints(ev, matrix, vector)['-0.0030']
    assert updated.limit == off.limit
    assert updated.evaluate(np.zeros(1)) == pytest.approx(.2*.002/(1+4*.002**2))


@pytest.mark.parametrize('movable', [True, False])
def test_active_constraint_or_infeasible_response(movable):
    rows = [(slice(i, i+1), .001) for i in range(4)]
    target = np.array([3., 0., 0., 0.])
    vector = np.zeros(4) if movable else target.copy()
    matrix = np.eye(4, 1) if movable else np.zeros((4, 1))
    constraint = CouplingConstraint(matrix, vector, rows, .1, .0005)
    fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=0.)
    step, info = propose(dict(matrix=matrix), vector, target, np.zeros(1), [], fit,
                         phase={'+0.0000': constraint})
    assert info['active_offsets'] == ['+0.0000']
    if movable:
        assert info['success']
        assert step[0] == pytest.approx(1.25, rel=1e-5)
        assert constraint.remaining(step) == pytest.approx(0., abs=1e-7)
    else:
        assert step is None and not info['success']
        assert 'fallback' not in info


@pytest.mark.parametrize('margin, limits', [(-.01, LIMITS), (1., LIMITS), (np.nan, LIMITS), (0., ())])
def test_phase_margin_requires_valid_bounds(margin, limits):
    with pytest.raises(ValueError, match='Phase prediction'):
        ChromaticDyAndCouplingSettings(phase_margin=margin, bpm_rdt_limits=limits)


def test_constraining_one_momentum_can_activate_another():
    # The unconstrained optimum has x = y = 3. Limiting x alone makes
    # |x-y| too large at the second momentum, which must then be rechecked.
    matrix = np.zeros((10, 2))
    matrix[:2] = np.eye(2)
    matrix[2] = [.01, 0.]
    matrix[6] = [.01, -.01]
    vector = np.zeros(10)
    target = matrix @ np.array([3., 3.])
    phase = {}
    for offset, i in [('+0.0000', 2), ('-0.0030', 6)]:
        rows = [(slice(j, j+1), .1) for j in range(i, i+4)]
        phase[offset] = CouplingConstraint(matrix, vector, rows, .1, .0005)
    fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=0.)
    step, info = propose(dict(matrix=matrix), vector, target, np.zeros(2), [], fit, phase=phase)
    assert info['active_offsets'] == ['+0.0000', '-0.0030']
    np.testing.assert_allclose(step, [1.25, 2.50], rtol=1e-5)
    assert all(c.remaining(step) >= -1e-7 for c in phase.values())


def test_wider_endpoint_search_scales_all_knobs_and_rechecks_on_next_step():
    matrix = np.eye(4, 2)
    rows = [(slice(i, i+1), .001) for i in range(4)]
    fit = ChromaticDyAndCouplingSettings(step_limit=2., bpm_rdt_limits=LIMITS, phase_margin=0.)
    group = dict(name='bpm_dy', indices=np.array([0]), center=np.zeros(1), radius=.1)
    vector = np.array([-3., 1.5, 0., 0.])

    def solve_at(v, total):
        c = CouplingConstraint(matrix, v, rows, .1, .0005)
        return propose(dict(matrix=matrix), v, np.zeros(4), total, [group], fit,
                       phase={'+0.0000': c})

    step, info = solve_at(vector, np.zeros(2))
    assert not info['first_attempt']['success']
    assert info['search_bound'] == 4.
    assert info['endpoint_max'] > 2.
    assert info['step_fraction'] == pytest.approx(2./info['endpoint_max'])
    np.testing.assert_allclose(step, [2., -1.], atol=1e-5)
    assert abs((vector + matrix @ step)[0]) > group['radius']
    second, info = solve_at(vector + matrix @ step, step)
    assert info['success'] and 'first_attempt' not in info
    assert max(abs(second)) < 2.
    assert abs((vector + matrix @ (step + second))[0]) < group['radius']


def test_wider_search_cannot_bypass_phase_limit():
    matrix = np.eye(4, 1)
    v = np.array([-6., 0., 0., 0.])
    c = CouplingConstraint(matrix, v, [(slice(i, i+1), .001) for i in range(4)], .1, .0005)
    fit = ChromaticDyAndCouplingSettings(step_limit=2., bpm_rdt_limits=LIMITS, phase_margin=0.)
    step, info = propose(dict(matrix=matrix), v, np.zeros(4), np.zeros(1), [], fit,
                         phase={'+0.0000': c})
    assert step is None
    assert not info['success'] and not info['first_attempt']['success']
    assert info['search_bound'] == 4.
    assert info['rejected'] == 'Nonlinear C- constraints'


def test_bpm_coupling_observable_gradient_and_tune_refresh():
    from joint_ip_cminus import BPMCoupling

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


def skew_example():
    import xtrack as xt

    line = xt.Line()
    line.set(['left', 'right'], [.002, -.001])
    # Two objective rows, then one BPM per offset. The fit excludes the raw C- rows.
    slices = {'phase': (slice(0, 2), .01)}
    for i, prefix in enumerate(('', 'off_-0.0030_')):
        start = 2 + 6*i
        slices[prefix+'global_cminus'] = (slice(start, start+2), .0001)
        for j, part in enumerate(('f1001_real', 'f1001_imag', 'f1010_real', 'f1010_imag')):
            k = start + 2 + j
            slices[prefix+'bpm_'+part] = (slice(k, k+1), .1)
    matrix = np.zeros((10, 2))
    matrix[:2] = np.eye(2)
    matrix[2] = [.01, 0.]
    matrix[6] = [.01, -.01]
    tw = SimpleNamespace(qx=170.2, qy=138.1, c_minus=.0003)
    ev = SimpleNamespace(model=SimpleNamespace(line=line), knobs=['left', 'right'],
        spec=dict(scales=[2e-5, 3e-6]), fit_rows=np.isin(np.arange(14), np.r_[0:2, 4:8, 10:14]), slices=slices,
        last_twiss=tw, last_off={-.003: tw}, base_off={-.003: tw},
        target=matrix @ np.array([3., 3.]), last_vector=np.zeros(10),
        fit=ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=.03),
        settings=SimpleNamespace(c_minus_tolerance=.0005, off_coupling_growth=1.2),
        constraints=[dict(name='bpm_f1001', indices=np.array([2, 3]),
                          center=np.zeros(2), radius=.04)])
    return ev, dict(matrix=matrix)


def test_optimizer_matches_phase_proposal_at_two_offsets_after_partial_gain():
    from corr_chromatic_dy_and_coupling import build_chromatic_dy_and_coupling_optimizer

    ev, response = skew_example()
    opt = build_chromatic_dy_and_coupling_optimizer(ev, response)
    assert len(opt.targets) == 10
    assert not any('cminus' in tag for tag in opt.response.rows)
    scales = np.asarray(ev.spec['scales'])
    initial = np.array(opt.response.reference_knobs)
    for total in (np.zeros(2), np.array([.5, .75])):
        ev.model.line.set(ev.knobs, initial + scales*total)
        vector = response['matrix'] @ total
        phase = phase_constraints(ev, response['matrix'], vector)
        expected, old = propose(response, vector, ev.target, total, ev.constraints, ev.fit,
                                phase=phase)
        data = {opt.measurement: vector*opt.measurement.scales}
        dk, info = opt.compute_constrained_lstsq_step(
            action_results=data, knob_regularization_weight=.03,
            knob_regularization_target=initial, max_scaled_step=20., return_info=True)
        assert info['success'] and old['success']
        assert info['active_constraints'] == old['active_offsets'] == ['+0.0000', '-0.0030']
        np.testing.assert_allclose(dk/scales, expected, atol=1e-8)
        status = opt.constraint_status(action_results=data, knob_changes=dk)
        assert status.met.all()
        for key, prediction in phase.items():
            assert status['value', key] == pytest.approx(prediction.evaluate(expected))
            assert status['limit', key] == pytest.approx(.97*.0005)


def test_joint_trials_refresh_tune_split_only_after_acceptance(monkeypatch):
    from correction_optimizer import CorrectionOptimizer
    from corr_chromatic_dy_and_coupling import fit_chromatic_dy_and_coupling

    ev, response = skew_example()
    line = ev.model.line
    initial = np.array(line.get(ev.knobs))
    ev.feedback = SimpleNamespace(names=[])
    ev.last_feedback = None
    ev.fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=LIMITS, phase_margin=.03, max_iterations=2)
    ev.validate = lambda: None
    ev.violations = lambda vector: np.zeros(1)
    ev.acceptance = lambda **kw: []
    ev.metrics = lambda: {}
    ev.set = lambda values: line.set(ev.knobs, values)
    measurements = []
    def evaluate():
        total = (np.array(line.get(ev.knobs))-initial)/ev.spec['scales']
        measurements.append(total)
        ev.last_twiss = SimpleNamespace(qx=170.15, qy=138.1, c_minus=.0004)
        ev.last_off = {-.003: ev.last_twiss}
        ev.last_vector = response['matrix'] @ total
        return ev.last_vector
    ev.evaluate = evaluate
    calls = []
    compute = CorrectionOptimizer.compute_constrained_lstsq_step
    def inspect_step(self, **kwargs):
        calls.append((self.response, self.constraints['+0.0000'].function.tune_split))
        return compute(self, **kwargs)
    monkeypatch.setattr(CorrectionOptimizer, 'compute_constrained_lstsq_step', inspect_step)

    rows = []
    result = fit_chromatic_dy_and_coupling(ev, response, rows.append)
    assert result['accepted_steps'] == len(measurements) == len(calls) == 2
    assert calls[0][0] is calls[1][0]
    np.testing.assert_allclose([c[1] for c in calls], [.1, .05])
    for row in rows:
        assert row['trials'][0]['predicted_c_minus']['+0.0000'] == pytest.approx(.97*.0005)
        assert row['trials'][0]['measured_c_minus']['+0.0000'] == .0004
        assert row['solver']['predicted_limits']['-0.0030'] == pytest.approx(.97*.0005)
