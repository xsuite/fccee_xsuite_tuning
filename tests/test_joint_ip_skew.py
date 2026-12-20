"""Fast tests of the experimental skew fit without a large lattice."""
from types import SimpleNamespace

import numpy as np
import pytest

from joint_ip_skew import (JointFitSettings, JointSkewEvaluation, correct_skew,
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
                         [], JointFitSettings())
    assert info['success']
    np.testing.assert_allclose(step, [.5, 1.5], atol=.002)


def test_infeasible_linear_step_still_makes_bounded_joint_repair():
    group = dict(name='ip_dy', center=np.zeros(1), radius=.1, indices=np.array([0]))
    step, info = propose(cached([[1.], [1.]]), np.array([-10., -2.]),
                         np.zeros(2), np.zeros(1), [group], JointFitSettings(step_limit=1.))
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
        self.model = SimpleNamespace(line=self)
        self.knobs = ['skew']
        self.feedback = SimpleNamespace(names=['orbit', 'tune'])
        self.fit = JointFitSettings(max_iterations=3)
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
    result = correct_skew(ev, cached([[1.], [1.]]), rows.append)
    assert result['stop_reason'] == 'stalled'
    assert result['accepted_steps'] == 1 and not result['failures']
    assert ev.values['skew'] == pytest.approx(3., abs=.002)
    assert ev.values['orbit'] == 10. and ev.values['tune'] == 11.
    assert ev.last_off == dict(call=1) and ev.last_feedback == 1
    assert ev.last_twiss == ev.values['skew']
    assert np.isfinite(ev.last_vector).all()
    assert len(rows[-1]['trials']) == len(ev.fit.gains)


def test_nonfinite_and_misassigned_modes_are_rejected():
    ev = SimpleNamespace(last_vector=np.array([1.]),
                         clean_off={-.006: dict(qx=170.1, qy=138.2)},
                         last_off={-.006: dict(qx=-44., qy=-.88)})
    with pytest.raises(ValueError, match='modes'):
        JointSkewEvaluation.validate(ev)
    ev.last_vector[:] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        JointSkewEvaluation.validate(ev)


def test_clean_beta_guard_accepts_repair_and_rejects_deterioration():
    from corr_ip import IPSettings

    ip = IPSettings()
    # The entrance has 10% beta error. A change to 3% is welcome even
    # though the absolute movement exceeds 1%. A change to 12% is rejected.
    row = dict(c_minus=.001, beta_error_rms=dict(betx=.03, bety=.03))
    metrics = dict(dy_rms_m=.002, c_minus=.0002, max_ip_f1001=.0001,
                   max_ip_f1010=.0001, max_ip_dy_m=.5e-6, max_ip_alpha=.003,
                   max_ip_beta_relative_error=.002, off_momentum={'-0.0060': row})
    ev = SimpleNamespace(fit=JointFitSettings(), settings=ip, metrics=lambda: metrics,
                         base_off={-.006: SimpleNamespace(c_minus=.001)},
                         beta_limits={(-.006, k): .11 for k in ('betx', 'bety')})
    assert JointSkewEvaluation.acceptance(ev) == []
    row['beta_error_rms']['bety'] = .12
    assert JointSkewEvaluation.acceptance(ev) == ['Off-momentum bety error -0.0060']
    row['beta_error_rms']['bety'] = .03
    metrics['dy_rms_m'] = .0031
    assert JointSkewEvaluation.acceptance(ev) == ['On-momentum BPM Dy']
    metrics['dy_rms_m'] = .002
    row['c_minus'] = .00121
    assert JointSkewEvaluation.acceptance(ev) == ['Off-momentum C- -0.0060']


def test_exception_rolls_back_unaccepted_trial(monkeypatch):
    ev = Toy()

    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(ev, 'evaluate', interrupted)
    with pytest.raises(KeyboardInterrupt):
        correct_skew(ev, cached([[1.], [1.]]), lambda row: None)
    assert ev.values == dict(skew=1., orbit=2., tune=3.)
    assert ev.last_twiss == 1. and ev.last_off == {} and ev.last_feedback is None


def test_joint_cache_shape_checked_before_changing_line():
    ev = Toy()
    with pytest.raises(ValueError, match='response shape'):
        correct_skew(ev, cached([[1.]]), lambda row: None)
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
    from joint_ip_skew import RetryTuneFeedback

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
                         np.zeros(2), [group], JointFitSettings(off_coupling_margin=.2))
    assert info['success'] or info['fallback'] == 'feasible descent'
    assert np.linalg.norm(step) == pytest.approx(.8, abs=1e-6)
    assert group['radius'] == 1.
