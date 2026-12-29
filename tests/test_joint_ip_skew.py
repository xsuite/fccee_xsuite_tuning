"""Skew acceptance, chromatic probes and joint orbit/tune feedback."""
from types import SimpleNamespace

import numpy as np
import pytest

from fccee_tuning.corrections.orbit_tune_feedback import CHROMATIC_FEEDBACK, IPOrbitTuneFeedback
from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import (
    ChromaticDyAndCouplingSettings, ChromaticDyAndCouplingCorrection)


def accepts_trial(previous, trial, old_violation, violation, cost, trial_cost):
    """Exercise the stage's decision with controlled measured failures and costs."""
    current = SimpleNamespace(issues=previous, violation=old_violation, cost=cost)
    candidate = SimpleNamespace(issues=trial, violation=violation, cost=trial_cost)
    correction = SimpleNamespace(validate_reading=lambda m: None,
                                 check_goals=lambda m, **kw: m.issues,
                                 violations=lambda m: [m.violation],
                                 objective=lambda m: m.cost)
    return ChromaticDyAndCouplingCorrection.is_accepted(correction, candidate, current)


def test_feasibility_and_finite_objective():
    old = [dict(observable='max_ip_dy_m', delta=0., value=4.)]
    assert accepts_trial(old, [dict(old[0], value=2.)], 3, 1, 10, 7)
    assert not accepts_trial(old, [dict(observable='dy_rms_m', delta=0.)], 3, 1, 10, 7)
    assert accepts_trial(old, [], 3, 0, 10, 11)
    assert not accepts_trial([], old, 0, 3, 10, 5)
    assert not accepts_trial(old, [], 3, 0, 10, np.nan)


def test_chromatic_vary_controls_probe_order_steps_and_restoration():
    import xtrack as xt
    from fccee_tuning.responses.ip_references import measure_chromatic_columns

    line = xt.Line()
    line.set(['left', 'right'], [1., 2.])
    vary = [xt.Vary('right', step=.125, weight=.5), xt.Vary('left', step=.25, weight=2.)]
    knobs = [v.name for v in vary]
    readings = []
    def evaluate(*, ideal):
        assert ideal
        right, left = line.get(knobs)
        readings.append((right, left))
        return np.array([right + 3*left])
    ev = SimpleNamespace(line=line, knobs=knobs,
                         vary=vary, set=lambda values: line.set(knobs, values),
                         measurement=SimpleNamespace(measure=evaluate),
                         optimizer=SimpleNamespace(n_rows=1, response_values=lambda m: m))
    matrix = measure_chromatic_columns(ev, slice(None), lambda message: None)
    np.testing.assert_array_equal(matrix, [[1., 3.]])
    assert readings == [(2.125, 1.), (1.875, 1.), (2., 1.25), (2., .75)]
    np.testing.assert_array_equal(line.get(knobs), [2., 1.])
    def fail(*, ideal):
        raise RuntimeError('Probe failed')
    ev.measurement.measure = fail
    with pytest.raises(RuntimeError, match='Probe failed'):
        measure_chromatic_columns(ev, slice(1, None, 2), lambda message: None)
    np.testing.assert_array_equal(line.get(knobs), [2., 1.])


def test_nonfinite_and_misassigned_modes_are_rejected():
    ev = SimpleNamespace(momentum_offsets=(-.006,), reference_reading={-.006: dict(qx=170.1, qy=138.2)},
                         retained_reading={-.006: dict(qx=-44., qy=-.88)},
                         optimizer=SimpleNamespace(response_values=lambda m: [m[-.006]['qx']]))
    with pytest.raises(ValueError, match='modes'):
        ChromaticDyAndCouplingCorrection.validate_reading(ev)
    ev.retained_reading[-.006]['qx'] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        ChromaticDyAndCouplingCorrection.validate_reading(ev)


def test_clean_beta_guard_accepts_repair_and_rejects_deterioration():
    from fccee_tuning.commissioning.commissioning_settings import IPSettings

    ip = IPSettings(momentum_offsets=(-.006,))
    # The initial reading has 10% beta error. A change to 3% is welcome even
    # though the absolute movement exceeds 1%. A change to 12% is rejected.
    rdts = dict(f1001=0., f1010=0.)
    row = dict(c_minus=.001, bpm_rdt_rms=rdts, beta_error_rms=dict(betx=.03, bety=.03))
    metrics = dict(dy_rms_m=.002, bpm_rdt_rms=rdts, c_minus=.0002, max_ip_f1001=.0001,
                   max_ip_f1010=.0001, max_ip_dy_m=.5e-6, max_ip_alpha=.003,
                   max_ip_beta_relative_error=.002, off_momentum={'-0.0060': row})
    initial = dict(off_momentum={'-0.0060': dict(c_minus=.001, beta_error_rms=dict(betx=.1, bety=.1))})
    ev = SimpleNamespace(settings=ChromaticDyAndCouplingSettings(), preservation_limits=ip,
                         initial_reading=initial, metrics=lambda reading: initial if reading is initial else metrics,
                         retained_reading=None)
    def failures():
        return [(i['observable'], i['delta']) for i in ChromaticDyAndCouplingCorrection.check_goals(ev)]

    assert failures() == []
    row['beta_error_rms']['bety'] = .12
    assert failures() == [('bety_error_rms', -.006)]
    row['beta_error_rms']['bety'] = .03
    metrics['dy_rms_m'] = .0031
    assert failures() == [('dy_rms_m', 0.)]
    metrics['dy_rms_m'] = .002
    row['c_minus'] = .00121
    assert failures() == [('c_minus', -.006)]


def test_joint_repair_only_trades_skew_violations_before_feasibility():
    old = [dict(observable='max_ip_f1001', delta=0.)]
    trial = [dict(observable='c_minus', delta=0.)]
    assert accepts_trial(old, trial, 5., 2., 10., 7.)
    assert not accepts_trial(old, trial, 5., 6., 10., 7.)
    assert not accepts_trial(old, trial, 5., .999 * 5., 10., 7.)
    assert not accepts_trial(old, trial, 5., 2., 10., 10.)
    assert not accepts_trial([], trial, 0., 2., 10., 7.)
    for name, delta in [('max_ip_beta_relative_error', 0.), ('dy_rms_m', 0.), ('c_minus', -.006)]:
        assert not accepts_trial(old, [dict(observable=name, delta=delta)], 5., 2., 10., 7.)


def test_skew_repair_respects_momentum_and_ignores_diagnostic_text():
    old = [dict(observable='betx_error_rms', delta=-.003, message='same')]
    for observable in ('bpm_f1001_rms', 'bpm_f1010_rms'):
        assert accepts_trial(old, [dict(observable=observable, delta=.006)], 5., 2., 10., 7.)
    assert accepts_trial(old, [dict(old[0], message='changed')], 5., 2., 10., 7.)
    assert not accepts_trial(old, [dict(old[0], delta=.003)], 5., 2., 10., 7.)


def feedback_example(drift):
    fb = object.__new__(IPOrbitTuneFeedback)
    fb.settings = CHROMATIC_FEEDBACK
    fb.incoming_twiss = SimpleNamespace(qx=170., qy=138.)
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
    fb.reference = SimpleNamespace(twiss_kwargs={}, twiss=SimpleNamespace(name=['bpm']))
    fb.line.twiss = lambda: SimpleNamespace(name=['bpm'],
        qx=fb.incoming_twiss.qx + fb.values[0], qy=fb.incoming_twiss.qy + fb.values[1], drift=fb.drift)
    from fccee_tuning.corrections.correction import Correction
    from fccee_tuning.corrections.corr_tune import TuneMeasurement
    tunes = SimpleNamespace(
        vary=[SimpleNamespace(name=name) for name in ('x', 'y')],
        correction_direction=lambda tw, knob_values, **kw: -knob_values)
    fb.tune_correction = Correction(fb.line, measurement=TuneMeasurement(fb.line), optimizer=tunes)
    fb._retain = lambda tw: None
    fb.orbit = orbit
    fb.errors = lambda tw: dict(x=tw.drift, y=0.)
    return fb


@pytest.mark.parametrize('drift', [5.8e-10, 1e-9])
def test_skip_redundant_orbit_solve_after_tune_trim(drift):
    fb = feedback_example(drift)
    tw, rows = fb.correct()
    assert fb.orbit_calls == 1
    assert len(rows) == 2
    assert rows[-1]['orbit']['skipped']
    assert rows[-1]['orbit']['after'] == dict(x=drift, y=0.)
    assert tw.drift == drift
    np.testing.assert_allclose(rows[-1]['tune_error'], 0., atol=2e-9)


def test_recheck_tunes_if_orbit_drift_requires_correction():
    fb = feedback_example(1.1e-9)
    tw, rows = fb.correct()
    assert fb.orbit_calls == 2
    # The second orbit correction shifted Qy, but both requirements now pass.
    assert len(rows) == 2
    assert rows[-1]['tune_error'][1] == pytest.approx(3.9e-7)
    assert tw.drift == 0.


def test_nonfinite_feedback_fails_before_another_correction():
    fb = feedback_example(np.nan)
    with pytest.raises(ValueError, match='Nonfinite'):
        fb.correct()
    assert fb.orbit_calls == 1


@pytest.mark.parametrize('plane', [0, 1])
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('error, iterations', [(1e-6, 0), (1.01e-6, 1)])
def test_joint_trial_accepts_tune_limit_and_corrects_larger_errors(plane, sign, error, iterations):
    fb = feedback_example(0.)
    # Use zero as the baseline to test the exact floating-point boundary.
    fb.incoming_twiss = SimpleNamespace(qx=0., qy=0.)
    fb.values[:] = [8e-7, -8e-7]
    fb.values[plane] = sign * error
    expected = fb.values.copy() if iterations == 0 else np.zeros(2)
    tw, rows = fb.correct()
    np.testing.assert_array_equal([tw.qx, tw.qy], expected)
    assert len(rows) - 1 == iterations


def test_joint_feedback_rejects_unconverged_tunes_after_five_adjustments():
    fb = feedback_example(0.)
    fb.tune_correction.optimizer.correction_direction = lambda tw, knob_values, **kw: -.1 * knob_values
    with pytest.raises(RuntimeError, match='Inner correction failed'):
        fb.correct()
    np.testing.assert_allclose(fb.values, np.array([6e-6, 2e-5]) * .9**5, atol=1e-12)


def test_joint_feedback_rejects_persistent_orbit_error():
    fb = feedback_example(0.)
    fb.errors = lambda tw: dict(x=0., y=1.1e-9)
    with pytest.raises(RuntimeError, match='orbit RMS'):
        fb.correct()


def test_cminus_only_decides_final_verification_with_fixed_rdts():
    from fccee_tuning.commissioning.commissioning_settings import IPSettings

    ev = object.__new__(ChromaticDyAndCouplingCorrection)
    ev.preservation_limits = IPSettings(c_minus_tolerance=5e-4, momentum_offsets=(.003,))
    ev.settings = ChromaticDyAndCouplingSettings(bpm_rdt_limits=((0., .003, .003), (.003, .004, .004)))
    rdts = dict(f1001=.003, f1010=0.)
    ev.initial_reading = dict(off_momentum={'+0.0030': dict(c_minus=.0006, beta_error_rms=dict(betx=0., bety=0.))})
    row = dict(c_minus=.0009, bpm_rdt_rms=rdts, beta_error_rms=dict(betx=0., bety=0.))
    ev.metrics = lambda m: ev.initial_reading if m is ev.initial_reading else dict(c_minus=.0007, bpm_rdt_rms=rdts,
                             max_ip_alpha=0., max_ip_beta_relative_error=0.,
                             max_ip_f1001=0., max_ip_f1010=0., max_ip_dy_m=0., dy_rms_m=0.,
                             off_momentum={'+0.0030': row})
    def missed(verify=True):
        return {(i['observable'], i['delta']) for i in ev.check_goals(verify_c_minus=verify)}

    assert not missed(False)
    assert missed() == {('c_minus', 0.), ('c_minus', .003)}
    rdts['f1001'] = .0031
    assert missed(False) == {('bpm_f1001_rms', 0.)}
    assert ('bpm_f1001_rms', 0.) in missed()
    row['beta_error_rms']['betx'] = .011
    assert ('betx_error_rms', .003) in missed(False)
