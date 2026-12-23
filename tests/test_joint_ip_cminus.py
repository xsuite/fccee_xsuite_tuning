"""Phase-sensitive coupling predictions without a lattice."""
from types import SimpleNamespace

import numpy as np
import pytest

from joint_ip_cminus import CouplingConstraint, coupling_and_gradient, phase_constraints
from corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingSettings, propose, rdt_fit_rows


LIMITS = ((0., .004, .004), (.003, .005, .005))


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
    ev = SimpleNamespace(slices=slices, fit_rows=rdt_fit_rows(slices, 12),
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
    # Two objective rows, then one BPM per offset. C- rows exist only on disk.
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
        spec=dict(scales=[2e-5, 3e-6]), fit_rows=rdt_fit_rows(slices, 14), slices=slices,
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
