"""Fast tests of the experimental skew fit without a large lattice."""
from types import SimpleNamespace

import numpy as np
import pytest

from corr_chromatic_dy_and_coupling import (ChromaticDyAndCouplingSettings, ChromaticDyAndCouplingEvaluation, fit_chromatic_dy_and_coupling,
                           improves, propose)


def cached(matrix):
    a = np.asarray(matrix, float)
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    return dict(matrix=a, U=u, s=s, Vh=vh)


def test_first_proposal_sees_both_momenta():
    # Two equally useful on-energy knobs, opposite off-energy responses.
    # Merely preserving the off-energy state would split the correction equally.
    a = cached([[1., 1.], [1., -1.]])
    step, info = propose(a, np.array([-2., 1.]), np.zeros(2), np.zeros(2),
                         [], ChromaticDyAndCouplingSettings())
    assert info['success']
    np.testing.assert_allclose(step, [.5, 1.5], atol=.002)


def test_infeasible_linear_step_still_makes_bounded_joint_repair():
    group = dict(name='ip_dy', center=np.zeros(1), radius=.1, indices=np.array([0]))
    step, info = propose(cached([[1.], [1.]]), np.array([-10., -2.]),
                         np.zeros(2), np.zeros(1), [group], ChromaticDyAndCouplingSettings(step_limit=1.))
    assert info['fallback'] == 'cached ridge'
    np.testing.assert_allclose(step, [1.])
    assert group['radius'] == .1


def test_feasibility_and_finite_objective():
    old = ['ip_dy=4 exceeds 1']
    assert improves(old, ['ip_dy=2 exceeds 1'], 3, 1, 10, 7)
    assert not improves(old, ['c_minus=2 exceeds 1'], 3, 1, 10, 7)
    assert improves(old, [], 3, 0, 10, 11)
    assert not improves([], old, 0, 3, 10, 5)
    assert not improves(old, [], 3, 0, 10, np.nan)


class Toy:
    def __init__(self):
        self.values = dict(skew=1., orbit=2., tune=3.)
        self.vars = self.values
        self.slices = {'skew': (slice(0, 2), 1.)}
        self.fit_rows = slice(None)
        self.model = SimpleNamespace(line=self)
        self.knobs = ['skew']
        self.feedback = SimpleNamespace(names=['orbit', 'tune'])
        self.fit = ChromaticDyAndCouplingSettings(max_iterations=3)
        self.spec = dict(scales=[1.])
        self.constraints = []
        self.target = np.zeros(2)
        self.last_vector = np.array([-2., -2.])
        self.last_twiss, self.last_off, self.last_feedback = 1., {}, None
        self.calls = 0

    def get(self, names):
        return [self.values[k] for k in names]

    def set(self, names, values=None):
        if values is None:
            self.values.update(skew=names[0], orbit=10., tune=11.)
        else:
            self.values.update(zip(names, values))

    def evaluate(self):
        self.calls += 1
        self.last_twiss = self.values['skew']
        self.last_feedback = self.calls
        self.last_off = dict(call=self.calls)
        if self.calls > 1:
            self.values.update(orbit=99., tune=98.)
            self.last_vector = np.full(2, np.nan)
            raise ValueError('Bad optics')
        self.last_vector = np.full(2, self.last_twiss - 3.)
        return self.last_vector

    def acceptance(self):
        return [] if abs(self.last_twiss - 3.) < .1 else ['skew']

    def metrics(self):
        return dict(skew=self.last_twiss)

    def violations(self, v):
        return np.maximum(0., abs(v) - .1)

    def validate(self):
        assert np.isfinite(self.last_vector).all()


def test_rejected_trials_restore_feedback_and_optics():
    ev = Toy()
    rows = []
    result = fit_chromatic_dy_and_coupling(ev, cached([[1.], [1.]]), rows.append)
    assert result['stop_reason'] == 'stalled'
    assert result['accepted_steps'] == 1 and not result['failures']
    assert ev.values['skew'] == pytest.approx(3., abs=.002)
    assert ev.values['orbit'] == 10. and ev.values['tune'] == 11.
    assert ev.last_off == dict(call=1) and ev.last_feedback == 1
    assert ev.last_twiss == ev.values['skew']
    assert np.isfinite(ev.last_vector).all()
    assert len(rows[-1]['trials']) == len(ev.fit.gains)


def test_declarations_drive_nominal_probes_step_and_trial_cost(tmp_path, monkeypatch):
    import xtrack as xt
    import corr_chromatic_dy_and_coupling as skew
    import ip_references
    from constraints import Constraint

    settings = SimpleNamespace(response_workers=1)
    model = SimpleNamespace(reference_dir=tmp_path)
    probes = []

    def evaluation(*args):
        ev = Toy()
        ev.model.ref = None
        ev.spec.update(knobs=['skew'], finite_difference_step=.25)
        ev.layout = [('guard', np.array([10.]), 2.), ('first', np.array([-2.]), 1.),
                     ('second', np.array([1.]), 1.)]
        ev.slices = {key: (slice(i, i+1), scale) for i, (key, _, scale) in enumerate(ev.layout)}
        ev.base_off = {}
        ev.measurement = skew.ChromaticDyAndCouplingMeasurement(ev)
        ev.measurement.declare_fit()

        def read():
            u = ev.values['skew'] - 1.
            probes.append(u)
            blocks = [('guard', [10. + 2*u], 2.), ('first', [u-2.], 1.), ('second', [u+1.], 1.)]
            ev.last_vector = skew.ChromaticDyAndCouplingEvaluation.fit_vector(ev, blocks)
            return ev.last_vector
        ev.evaluate = read
        ev.last_vector = read()
        ev.acceptance = lambda: []
        ev.fit = ChromaticDyAndCouplingSettings(max_iterations=1)
        return ev

    monkeypatch.setattr(ip_references, 'nominal_chromatic_evaluation', evaluation)
    monkeypatch.setattr(skew, 'build_chromatic_dy_and_coupling_vary',
                        lambda *_: [xt.Vary('skew', step=.125, weight=1.)])
    monkeypatch.setattr(skew, 'build_chromatic_dy_and_coupling_targets',
                        lambda m: m.targets('first', value=0., scale=1.))
    monkeypatch.setattr(skew, 'build_chromatic_dy_and_coupling_constraints', lambda m: [])

    def prepare(build=True):
        return ip_references.prepare_chromatic_dy_and_coupling_response(
            model, None, settings, allow_build=build, event=lambda *a, **kw: None)

    response, original = prepare()
    assert probes[-2:] == [.125, -.125]
    np.testing.assert_array_equal(response['matrix'], [[1.]])
    first = fit_chromatic_dy_and_coupling(evaluation(), response, lambda row: None)
    assert first['u'][0] == pytest.approx(2/(1+.03**2))

    # Only the constraint declaration changes. It contributes a response
    # row and caps the step, with no penalty for the offset of the guard.
    monkeypatch.setattr(skew, 'build_chromatic_dy_and_coupling_constraints', lambda m: [
        Constraint.norm(m.rows('guard'), center=10., limit=2., tag='guard')])
    with pytest.raises(FileNotFoundError, match='100c'):
        prepare(False)
    response, guarded = prepare()
    assert guarded != original
    np.testing.assert_array_equal(response['matrix'], [[1.], [1.]])
    assert response['U'].shape == (1, 1)
    ev = evaluation()
    rows = []
    result = fit_chromatic_dy_and_coupling(ev, response, rows.append)
    assert list(ev.optimizer.response.rows) == ['first@0', 'guard@0']
    assert ev.optimizer.n_objectives == 1
    assert result['initial_objective'] == first['initial_objective'] == 4.
    assert result['u'][0] == pytest.approx(1.)
    assert result['objective'] == pytest.approx(1.+.03**2)
    assert rows[0]['trials'][0]['predicted'] == pytest.approx(result['objective'])
    # The cached ridge fallback also excludes the guard row.
    monkeypatch.setattr(ev.optimizer, 'compute_constrained_lstsq_step',
                        lambda **kwargs: (np.zeros(1), dict(success=False)))
    step, info = propose(response, np.array([-2., 5.]), ev.target, np.zeros(1),
                         ev.constraints, ev.fit, optimizer=ev.optimizer)
    assert info['fallback'] == 'cached ridge'
    np.testing.assert_allclose(step, first['u'])

    # Add one objective ahead of the existing rows and change its weight.
    monkeypatch.setattr(skew, 'build_chromatic_dy_and_coupling_targets', lambda m: [
        *m.targets('second', value=0., scale=.5), *m.targets('first', value=0., scale=1.)])
    response, expanded = prepare()
    assert expanded != guarded
    np.testing.assert_array_equal(response['matrix'], [[2.], [1.], [1.]])
    ev = evaluation()
    result = fit_chromatic_dy_and_coupling(ev, response, lambda row: None)
    assert result['initial_objective'] == 8.
    assert ev.optimizer.n_objectives == 2
    assert result['u'][0] == pytest.approx(-2/(5+.03**2))
    assert len(ev.optimizer.targets) == 3
    # Move the guard into the objective. Its row must occur only once.
    monkeypatch.setattr(skew, 'build_chromatic_dy_and_coupling_targets', lambda m: [
        *m.targets('second', value=0., scale=.5), *m.targets('first', value=0., scale=1.),
        *m.targets('guard', value=10., scale=2.)])
    response, shared = prepare()
    assert expanded != shared
    assert response['matrix'].shape == response['U'].shape == (3, 1)
    assert evaluation().n_objectives == 3


def test_chromatic_vary_controls_probe_order_steps_and_restoration():
    import xtrack as xt
    from ip_references import measure_chromatic_columns

    line = xt.Line()
    line.set(['left', 'right'], [1., 2.])
    vary = [xt.Vary('right', step=.125, weight=.5), xt.Vary('left', step=.25, weight=2.)]
    knobs = [v.name for v in vary]
    readings = []
    def evaluate():
        right, left = line.get(knobs)
        readings.append((right, left))
        return np.array([right + 3*left])
    ev = SimpleNamespace(model=SimpleNamespace(line=line), knobs=knobs,
                         measurement=SimpleNamespace(vary=vary),
                         evaluate=evaluate, set=lambda values: line.set(knobs, values))
    matrix = measure_chromatic_columns(ev, slice(None), lambda message: None)
    np.testing.assert_array_equal(matrix, [[.5, 6.]])
    assert readings == [(2.125, 1.), (1.875, 1.), (2., 1.25), (2., .75)]
    np.testing.assert_array_equal(line.get(knobs), [2., 1.])
    def fail():
        raise RuntimeError('Probe failed')
    ev.evaluate = fail
    with pytest.raises(RuntimeError, match='Probe failed'):
        measure_chromatic_columns(ev, slice(1, None, 2), lambda message: None)
    np.testing.assert_array_equal(line.get(knobs), [2., 1.])


@pytest.mark.parametrize('failure', [False, True])
def test_repair_only_changes_violated_bpm_predictions(monkeypatch, failure):
    import corr_chromatic_dy_and_coupling as skew
    ev = Toy()
    ev.fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=((0., .003, .003),),
                              bpm_repair_fractions=(.5, .75, 1.))
    ev.slices = {'skew': (slice(0, 2), .01)}
    ev.constraints = [
        dict(name=name, center=np.zeros(1), radius=1., indices=np.array([idx]))
        for name, idx in [('off_+0.0030_bpm_f1001', 0), ('bpm_f1010', 1), ('ip_dy', 0)]]
    ev.last_vector = np.array([4., .5])
    response = cached([[1.], [1.]])
    ev.optimizer = skew.build_chromatic_dy_and_coupling_optimizer(ev, response)
    original = [c.limit for c in ev.optimizer.constraints]
    attempts = []
    def check(response, vector, target, total, groups, fit, *, optimizer, measured):
        assert measured is None
        attempts.append(groups[0]['radius'])
        assert [g['radius'] for g in groups[1:]] == [1., 1.]
        assert [c.limit for c in optimizer.constraints] == [attempts[-1]*.01, .01, .0085]
        assert ev.constraints[0]['radius'] == 1.
        if failure:
            raise RuntimeError('solver failed')
        return (None if len(attempts) == 1 else np.array([-1.])), {}
    monkeypatch.setattr(skew, 'propose', check)
    def retry():
        return ChromaticDyAndCouplingEvaluation.repair_proposal(ev, response, ev.last_vector, np.zeros(1), {})
    if failure:
        with pytest.raises(RuntimeError, match='solver failed'):
            retry()
    else:
        step, info = retry()
        assert attempts == [2., 3.] and step[0] == -1.
        assert info['bpm_repair_fraction'] == .75
    assert [c.limit for c in ev.optimizer.constraints] == original


def test_nonfinite_and_misassigned_modes_are_rejected():
    ev = SimpleNamespace(last_vector=np.array([1.]),
                         clean_off={-.006: dict(qx=170.1, qy=138.2)},
                         last_off={-.006: dict(qx=-44., qy=-.88)})
    with pytest.raises(ValueError, match='modes'):
        ChromaticDyAndCouplingEvaluation.validate(ev)
    ev.last_vector[:] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        ChromaticDyAndCouplingEvaluation.validate(ev)


def test_clean_beta_guard_accepts_repair_and_rejects_deterioration():
    from corr_ip import IPSettings

    ip = IPSettings()
    # The entrance has 10% beta error. A change to 3% is welcome even
    # though the absolute movement exceeds 1%. A change to 12% is rejected.
    row = dict(c_minus=.001, beta_error_rms=dict(betx=.03, bety=.03))
    metrics = dict(dy_rms_m=.002, c_minus=.0002, max_ip_f1001=.0001,
                   max_ip_f1010=.0001, max_ip_dy_m=.5e-6, max_ip_alpha=.003,
                   max_ip_beta_relative_error=.002, off_momentum={'-0.0060': row})
    ev = SimpleNamespace(fit=ChromaticDyAndCouplingSettings(), settings=ip, metrics=lambda: metrics,
                         base_off={-.006: SimpleNamespace(c_minus=.001)},
                         beta_limits={(-.006, k): .11 for k in ('betx', 'bety')})
    assert ChromaticDyAndCouplingEvaluation.acceptance(ev) == []
    row['beta_error_rms']['bety'] = .12
    assert ChromaticDyAndCouplingEvaluation.acceptance(ev) == ['Off-momentum bety error -0.0060']
    row['beta_error_rms']['bety'] = .03
    metrics['dy_rms_m'] = .0031
    assert ChromaticDyAndCouplingEvaluation.acceptance(ev) == ['On-momentum BPM Dy']
    metrics['dy_rms_m'] = .002
    row['c_minus'] = .00121
    assert ChromaticDyAndCouplingEvaluation.acceptance(ev) == ['Off-momentum C- -0.0060']


def test_exception_rolls_back_unaccepted_trial(monkeypatch):
    ev = Toy()

    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(ev, 'evaluate', interrupted)
    with pytest.raises(KeyboardInterrupt):
        fit_chromatic_dy_and_coupling(ev, cached([[1.], [1.]]), lambda row: None)
    assert ev.values == dict(skew=1., orbit=2., tune=3.)
    assert ev.last_twiss == 1. and ev.last_off == {} and ev.last_feedback is None


def test_joint_cache_shape_checked_before_changing_line():
    ev = Toy()
    with pytest.raises(ValueError, match='response shape'):
        fit_chromatic_dy_and_coupling(ev, cached([[1.]]), lambda row: None)
    assert ev.calls == 0
    assert ev.values == dict(skew=1., orbit=2., tune=3.)


def test_joint_repair_only_trades_skew_violations_before_feasibility():
    old = ['max_ip_f1001=0.001 exceeds 0.0003']
    trial = ['c_minus=0.0006 exceeds 0.0005']
    assert improves(old, trial, 5., 2., 10., 7., joint_repair=True)
    assert not improves(old, trial, 5., 6., 10., 7., joint_repair=True)
    assert not improves([], trial, 0., 2., 10., 7., joint_repair=True)
    for failure in ('max_ip_beta_relative_error=0.006 exceeds 0.005',
                    'On-momentum BPM Dy', 'Off-momentum C- -0.0060'):
        assert not improves(old, [failure], 5., 2., 10., 7., joint_repair=True)


@pytest.mark.parametrize('first_error, calls', [(1e-9, 1), (2e-7, 2)])
def test_tune_retry_is_bounded_and_does_not_reset(monkeypatch, first_error, calls):
    from corr_ip import Feedback
    from corr_chromatic_dy_and_coupling import RetryTuneFeedback

    ev = object.__new__(RetryTuneFeedback)
    ev.count = 0

    def both(self):
        self.count += 1
        return self.count, [dict(tune_error=[first_error, 0.])]

    monkeypatch.setattr(Feedback, 'both', both)
    tw, history = ev.both()
    assert ev.count == tw == len(history) == calls
    assert history[-1]['tune_error'][0] == first_error


def test_predictive_margin_does_not_change_actual_off_momentum_guard():
    group = dict(name='off_+0.0030_cminus', center=np.zeros(2), radius=1.,
                 indices=np.arange(2))
    step, info = propose(cached(np.eye(2)), np.zeros(2), np.array([2., 0.]),
                         np.zeros(2), [group], ChromaticDyAndCouplingSettings(off_coupling_margin=.2))
    assert info['success'] or info['fallback'] == 'feasible descent'
    assert np.linalg.norm(step) == pytest.approx(.8, abs=1e-6)
    assert group['radius'] == 1.


def feedback_example(drift):
    from corr_chromatic_dy_and_coupling import JointOrbitTuneFeedback

    fb = object.__new__(JointOrbitTuneFeedback)
    fb.base = SimpleNamespace(qx=170., qy=138.)
    fb.tune_jac = np.eye(2)
    fb.tune_knobs = ['x', 'y']
    fb.values = np.array([6e-6, 2e-5])
    fb.orbit_calls = 0
    fb.drift = 0.

    def adjust(names, values):
        fb.values = values
        fb.drift = drift if fb.orbit_calls == 1 else 0.

    def orbit():
        fb.orbit_calls += 1
        if fb.orbit_calls > 1:
            fb.values[1] += 3.9e-7
        fb.drift = 0.
        return dict(iterations=1)

    fb.line = SimpleNamespace(get=lambda names: fb.values, set=adjust)
    fb.model = SimpleNamespace(twiss=lambda: SimpleNamespace(
        qx=fb.base.qx + fb.values[0], qy=fb.base.qy + fb.values[1], drift=fb.drift))
    fb.orbit = orbit
    fb.errors = lambda tw: dict(x=tw.drift, y=0.)
    return fb


@pytest.mark.parametrize('drift', [5.8e-10, 1e-9])
def test_skip_redundant_orbit_solve_after_tune_trim(drift):
    fb = feedback_example(drift)
    tw, rows = fb.both()
    assert fb.orbit_calls == 1
    assert len(rows) == 2
    assert rows[-1]['orbit']['skipped']
    assert rows[-1]['orbit']['after'] == dict(x=drift, y=0.)
    assert tw.drift == drift
    np.testing.assert_allclose(rows[-1]['tune_error'], 0., atol=2e-9)


def test_recheck_tunes_if_orbit_drift_requires_correction():
    fb = feedback_example(1.1e-9)
    tw, rows = fb.both()
    assert fb.orbit_calls == 2
    # The second orbit correction shifted Qy, but both requirements now pass.
    assert len(rows) == 2
    assert rows[-1]['tune_error'][1] == pytest.approx(3.9e-7)
    assert tw.drift == 0.


def test_nonfinite_feedback_fails_before_another_correction():
    fb = feedback_example(np.nan)
    with pytest.raises(ValueError, match='Nonfinite'):
        fb.both()
    assert fb.orbit_calls == 1


@pytest.mark.parametrize('plane', [0, 1])
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('error, iterations', [(1e-6, 0), (1.01e-6, 1)])
def test_joint_trial_accepts_tune_limit_and_corrects_larger_errors(plane, sign, error, iterations):
    fb = feedback_example(0.)
    # Use zero as the baseline to test the exact floating-point boundary.
    fb.base = SimpleNamespace(qx=0., qy=0.)
    fb.values[:] = [8e-7, -8e-7]
    fb.values[plane] = sign * error
    ev = object.__new__(ChromaticDyAndCouplingEvaluation)
    ev.feedback = fb
    ev.fit_rows = slice(None)
    ev.off_twiss = lambda tw: {'qx': tw.qx}
    ev.blocks = lambda tw, off: [('tunes', np.array([off['qx'], tw.qy]), 1.)]
    expected = fb.values.copy() if iterations == 0 else np.zeros(2)
    np.testing.assert_array_equal(ev.evaluate(), expected)
    assert ev.last_feedback['tune_iterations'] == iterations


def test_joint_feedback_rejects_unconverged_tunes_after_five_adjustments():
    fb = feedback_example(0.)
    fb.tune_jac *= 10.
    ev = object.__new__(ChromaticDyAndCouplingEvaluation)
    ev.feedback = fb
    with pytest.raises(RuntimeError, match='Inner correction failed'):
        ev.evaluate()
    np.testing.assert_allclose(fb.values, np.array([6e-6, 2e-5]) * .9**5, atol=1e-12)


def test_joint_feedback_rejects_persistent_orbit_error():
    fb = feedback_example(0.)
    fb.errors = lambda tw: dict(x=0., y=1.1e-9)
    with pytest.raises(RuntimeError, match='orbit RMS'):
        fb.both()


def test_feedback_options_are_mutually_exclusive():
    with pytest.raises(ValueError, match='only one'):
        ChromaticDyAndCouplingSettings(retry_tunes=True, check_after_tune=True)


def test_bpm_coupling_prediction_reanchors_without_changing_physical_limits():
    from corr_chromatic_dy_and_coupling import proposal_constraints

    names = ('f1001_real', 'f1001_imag', 'f1010_real', 'f1010_imag')
    slices = {'bpm_' + name: (slice(2*i, 2*i+2), .002) for i, name in enumerate(names)}
    global_limit = dict(name='global_cminus', indices=np.array([8, 9]),
                        radius=5e-4 / 3e-4, center=np.zeros(2))
    off = dict(name='off_+0.0030_cminus', radius=1.)
    ev = SimpleNamespace(fit=ChromaticDyAndCouplingSettings(bpm_coupling_margin=.05),
                         settings=SimpleNamespace(c_minus_tolerance=5e-4),
                         last_twiss=SimpleNamespace(c_minus=6e-4),
                         slices=slices, constraints=[global_limit, off])
    v = np.arange(1., 11.)
    groups = proposal_constraints(ev, v)
    assert groups[0] is off and len(groups) == 2
    proxy = groups[1]
    assert proxy['name'] == 'bpm_coupling'
    np.testing.assert_array_equal(proxy['indices'], np.arange(8))
    assert proxy['radius'] == pytest.approx(np.linalg.norm(v[:8]) * .95 * 5 / 6)
    ev.last_twiss.c_minus *= .5
    assert proposal_constraints(ev, v)[1]['radius'] == pytest.approx(2 * proxy['radius'])
    assert ev.constraints == [global_limit, off]
    assert global_limit['radius'] == 5e-4 / 3e-4
    assert proposal_constraints(ev, np.zeros(10)) == ev.constraints
    ev.last_twiss.c_minus = 0.
    assert proposal_constraints(ev, v) == ev.constraints
    ev.last_twiss.c_minus = 6e-4
    ev.fit = ChromaticDyAndCouplingSettings()
    assert proposal_constraints(ev, v) == ev.constraints


@pytest.mark.parametrize('margin', [-.01, 1., np.nan])
def test_invalid_bpm_coupling_margin(margin):
    with pytest.raises(ValueError, match='Invalid joint fit'):
        ChromaticDyAndCouplingSettings(bpm_coupling_margin=margin)


def test_good_bpm_prediction_cannot_override_measured_c_minus(monkeypatch):
    import corr_chromatic_dy_and_coupling

    ev = Toy()
    ev.fit = ChromaticDyAndCouplingSettings(bpm_coupling_margin=.05, gains=(1., .5))
    ev.settings = SimpleNamespace(c_minus_tolerance=5e-4)
    ev.last_twiss = SimpleNamespace(c_minus=4e-4)
    ev.slices = {f'bpm_{rdt}_{part}': (slice(j, j+1), 1.)
                 for rdt in ('f1001', 'f1010') for j, part in enumerate(('real', 'imag'))}
    ev.acceptance = lambda: (['c_minus=0.0006 exceeds 0.0005']
                             if ev.last_twiss.c_minus > ev.settings.c_minus_tolerance else [])

    def trial():
        ev.last_twiss = SimpleNamespace(c_minus=6e-4)
        ev.last_vector = np.zeros(2)
        return ev.last_vector

    ev.evaluate = trial
    monkeypatch.setattr(corr_chromatic_dy_and_coupling, 'propose', lambda *args, **kwargs: (np.array([2.]), {}))
    rows = []
    result = fit_chromatic_dy_and_coupling(ev, cached([[1.], [1.]]), rows.append)
    assert result['accepted_steps'] == 0
    assert ev.last_twiss.c_minus == 4e-4
    full, half = rows[0]['trials']
    assert full['predicted_c_minus_from_bpms'] == 0.
    assert half['predicted_c_minus_from_bpms'] == pytest.approx(2e-4)
    assert full['actual_c_minus'] == half['actual_c_minus'] == 6e-4


def test_off_momentum_prediction_uses_local_rdts_and_fixed_waist_limit():
    from corr_chromatic_dy_and_coupling import proposal_constraints

    names = ('f1001_real', 'f1001_imag', 'f1010_real', 'f1010_imag')
    slices = {}
    for i, prefix in enumerate(('', 'off_-0.0030_', 'off_+0.0030_')):
        for j, name in enumerate(names):
            k = 4*i + j
            slices[prefix + 'bpm_' + name] = (slice(k, k+1), .003 if i else .002)
    settings = SimpleNamespace(c_minus_tolerance=5e-4, off_coupling_growth=1.2)
    ev = SimpleNamespace(fit=ChromaticDyAndCouplingSettings(bpm_coupling_margin=.05, bpm_coupling_off_momentum=True),
        settings=settings, last_twiss=SimpleNamespace(c_minus=.0004), slices=slices,
        base_off={-.003: SimpleNamespace(c_minus=.0001), .003: SimpleNamespace(c_minus=.0006)},
        last_off={-.003: SimpleNamespace(c_minus=.0003), .003: SimpleNamespace(c_minus=.0007)},
        constraints=[dict(name=k) for k in ('global_cminus','off_-0.0030_cminus','off_+0.0030_cminus')])
    v = np.arange(1., 13.)
    groups = {g['name']: g for g in proposal_constraints(ev, v)}
    assert len(groups) == 3
    minus, plus = (groups[f'off_{d:+.4f}_bpm_coupling'] for d in ev.base_off)
    assert minus['radius'] == pytest.approx(np.linalg.norm(v[4:8]) * .95 * 5 / 3)
    assert plus['radius'] == pytest.approx(np.linalg.norm(v[8:]) * .95 * 1.2 * 6 / 7)
    assert ev.constraints[2]['name'] == 'off_+0.0030_cminus'
    with pytest.raises(ValueError, match='bpm_coupling_margin'):
        ChromaticDyAndCouplingSettings(bpm_coupling_off_momentum=True)


def test_fixed_rdt_fit_drops_cminus_from_response_and_ridge_fallback():
    from corr_chromatic_dy_and_coupling import rdt_response
    from ip_response_cache import solve

    slices = {'global_cminus': (slice(1, 3), 3e-4),
              'off_-0.0060_cminus': (slice(4, 6), .001)}
    full = cached([[1., 0.], [1e4, -1e4], [1., 1.], [0., 1.], [7., 8.], [40., -20.]])
    reduced = rdt_response(full, slices)
    assert full['matrix'].shape == (6, 2)
    np.testing.assert_array_equal(reduced['matrix'], np.eye(2))
    residual = np.array([2., -1.])
    np.testing.assert_allclose(solve(reduced, residual, np.zeros(2)), -residual / (1 + .03**2))
    ev = object.__new__(ChromaticDyAndCouplingEvaluation)
    from corr_chromatic_dy_and_coupling import rdt_fit_rows
    ev.fit_rows = rdt_fit_rows(slices, 6)
    np.testing.assert_array_equal(ev.fit_vector([('x', np.arange(6.), 1.)]), [0., 3.])


def test_fixed_rdt_bounds_remap_rows_and_combine_real_and_imaginary_parts():
    from corr_chromatic_dy_and_coupling import rdt_constraints, rdt_fit_rows

    slices = {'global_cminus': (slice(0, 2), 3e-4)}
    start = 2
    for prefix in ('', 'off_-0.0030_', 'off_+0.0030_'):
        for key in ('f1001', 'f1010'):
            for part in ('real', 'imag'):
                slices[prefix+'bpm_'+key+'_'+part] = (slice(start, start+2), .002 * np.sqrt(2))
                start += 2
        if prefix:
            slices[prefix+'cminus'] = (slice(start, start+2), .001)
            start += 2
    keep = rdt_fit_rows(slices, start+1)
    groups = [dict(name='global_cminus'), dict(name='off_-0.0030_cminus'),
              dict(name='ip_dy', indices=np.array([start]))]
    bounds = ((0., .003, .002), (.003, .005, .004))
    fitted = rdt_constraints(groups, slices, keep, [-.003, .003], bounds)
    assert len(fitted) == 7 and fitted[0]['indices'].tolist() == [24]
    np.testing.assert_allclose([g['radius'] for g in fitted[1:]], [1.5, 1., 2.5, 2., 2.5, 2.])
    np.testing.assert_array_equal(np.concatenate([g['indices'] for g in fitted[1:]]), np.arange(24))
    with pytest.raises(ValueError, match='Missing BPM RDT'):
        rdt_constraints(groups, slices, keep, [.006], bounds)


def test_cminus_only_decides_final_verification_with_fixed_rdts():
    from corr_ip import IPSettings

    ev = object.__new__(ChromaticDyAndCouplingEvaluation)
    ev.settings = IPSettings(c_minus_tolerance=5e-4)
    ev.fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=((0., .003, .003), (.003, .004, .004)))
    ev.constraints = [dict(name='bpm_f1001', indices=np.array([0, 1]), radius=1.)]
    ev.last_vector = np.array([.6, .8])
    ev.base_off = {.003: SimpleNamespace(c_minus=.0006)}
    ev.beta_limits = {(.003, 'betx'): .01}
    row = dict(c_minus=.0009, beta_error_rms={'betx': 0.})
    ev.metrics = lambda: dict(c_minus=.0007, max_ip_alpha=0., max_ip_beta_relative_error=0.,
                             max_ip_f1001=0., max_ip_f1010=0., max_ip_dy_m=0., dy_rms_m=0.,
                             off_momentum={'+0.0030': row})
    assert ev.acceptance(verify_c_minus=False) == []
    assert len(ev.acceptance()) == 2
    assert 'Off-momentum C- +0.0030' in ev.acceptance()
    ev.last_vector[0] = .7
    assert ev.acceptance(verify_c_minus=False) == ['BPM RDT=bpm_f1001']
    assert 'BPM RDT=bpm_f1001' in ev.acceptance()
    row['beta_error_rms']['betx'] = .011
    assert 'Off-momentum betx error +0.0030' in ev.acceptance(verify_c_minus=False)


def test_cminus_failure_is_reported_only_after_last_trial():
    ev = Toy()
    ev.fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=((0., .003, .003),), max_iterations=1)
    checks = []

    def acceptance(*, verify_c_minus=True):
        checks.append(verify_c_minus)
        if verify_c_minus:
            return ['c_minus=0.0006 exceeds 0.0005']
        return [] if abs(ev.last_twiss - 3.) < .1 else ['skew']

    ev.acceptance = acceptance
    result = fit_chromatic_dy_and_coupling(ev, cached([[1.], [1.]]), lambda row: None)
    assert checks == [False, False, True]
    assert result['accepted_steps'] == 1
    assert not result['fit_failures']
    assert result['failures'] == result['verification_failures'] == ['c_minus=0.0006 exceeds 0.0005']
