"""Exercise the coupling/optics sequence with inner tunes and final-state readiness."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from fccee_tuning.corrections import corr_coupling
from fccee_tuning.commissioning.commissioning_correction import CommissioningCorrection
from measurement_helpers import SyntheticMeasurement
from fccee_tuning.corrections.orbit_tune_feedback import FeedbackSettings


class SyntheticCorrection(CommissioningCorrection):
    """Exercise the real correction loop with synthetic stages and readings."""

    def __init__(self, line):
        self.line = line
        self.enabled = SimpleNamespace(coupling=True, optics=True, chromaticity=False)

    @property
    def knob_names(self):
        return ['revision']


class SyntheticStage:
    def __init__(self, name, measurement=None):
        self.name = name
        self.measurement = measurement


@pytest.mark.parametrize('mode', ['converge', 'stall', 'interrupt', 'polish'])
def test_sequence_rechecks_goals_after_tunes(mode):
    state = dict(c_minus=.001, dy=.001, phase=.001, tune=.02, revision=0)
    if mode == 'polish':
        state.update(phase=.0001, tune=0.)
    calls, draws = [], []

    def twiss():
        return SimpleNamespace(**state, particle_on_co=object(), bx=np.zeros(2), by=np.zeros(2), kick=2e-6)

    def reading(tw):
        draws.append(tw)
        return {}

    def coupling_metrics(tw):
        return dict(c_minus=tw.c_minus, dy_rms=tw.dy, coupling_rms=np.zeros(2), coupling_ip=0., dy_ip=0.)

    def optics_metrics(meas):
        return dict(phase_rms=np.full(2, meas.twiss.phase), dx_rms=0.,
                    tune_error=np.full(2, meas.twiss.tune))

    class Stage(SyntheticStage):
        def correct(self, **kwargs):
            calls.append(self.name)
            assert kwargs['max_iterations'] == 1
            feedback = kwargs['orbit_tune_feedback']
            assert feedback.measurement is self.measurement
            assert feedback.orbit_correction is orbit_correction
            assert feedback.tune_correction is correction.tune_correction
            assert feedback.tune_gains == (1.,)
            assert feedback.settings is settings.feedback
            assert feedback.orbit_corrector_strength_weight == 100.
            assert feedback.orbit_only_if_needed == (mode == 'polish')
            if self.name == 'coupling':
                assert kwargs['min_iterations'] == 0 and coupling.dy_rms_tol == .003
                assert 'c_minus_tol' not in kwargs and 'dispersion_rms_tol' not in kwargs
            current = kwargs['reading'].twiss
            changed = False
            if mode == 'polish' and self.name == 'coupling':
                assert coupling.c_minus_tol == 3e-4
                state['c_minus'] = .0002
                changed = True
            if mode == 'converge':
                if self.name == 'optics' and state['phase'] > .0003:
                    # The combined optics/orbit/tune step disturbs acceptable coupling.
                    state.update(phase=.0001, tune=0., c_minus=.004, dy=.004)
                    changed = True
                elif self.name == 'coupling' and state['c_minus'] > .003:
                    state.update(c_minus=.001, dy=.001)
                    changed = True
            if changed:
                state['revision'] += 1
                current = twiss()
            report = dict(status='interrupted' if mode == 'interrupt' else 'converged',
                          iterations_attempted=int(changed), orbit_failures=0, trials=[])
            result = SimpleNamespace(twiss=current, report=report)
            result.retained_reading = self.measurement.from_twiss(current) if changed else kwargs['reading']
            return result

    current = twiss()
    line = SimpleNamespace(get=lambda names: [state[name] for name in names])
    coupling = SimpleNamespace(compute_metrics=coupling_metrics,
        settings=SimpleNamespace(c_minus_tol=.003, dispersion_rms_tol=.003),
        c_minus_tol=.003, dy_rms_tol=.003)
    coupling.goal = partial(corr_coupling.goal, coupling)
    optics = SimpleNamespace(compute_metrics=optics_metrics,
        goal=lambda m, *, metrics=None: m.twiss.phase < .0003 and abs(m.twiss.tune) < 1e-5)
    orbit_correction = SimpleNamespace(measurement=SyntheticMeasurement(line),
        optimizers=[SimpleNamespace(plane=p, monitor_indices=np.arange(2), knob_names=['kick']) for p in 'xy'],
        settings=SimpleNamespace(max_bpm_rms=100e-6, max_bpm_abs=.002))

    correction = SyntheticCorrection(line)
    correction.orbit_correction = orbit_correction
    correction.coupling_optimizer = coupling
    correction.optics_optimizer = optics
    correction.tune_optimizer = SimpleNamespace(goal=lambda tw: abs(tw.tune) < 1e-5)
    correction.tune_correction = Stage('tunes', SyntheticMeasurement(line))
    correction.coupling_correction = Stage('coupling', SyntheticMeasurement(line))
    correction.optics_correction = Stage('optics', SyntheticMeasurement(line, readout=reading))
    settings = SimpleNamespace(coupling=SimpleNamespace(gains=(.5,), rescale_tunes=True),
        optics=SimpleNamespace(gains=(1.,), noise_margin_sigma=3.),
        tunes=SimpleNamespace(gains=(1.,)), alternate_tunes=True, feedback=FeedbackSettings())
    if mode == 'polish':
        reading = correction.optics_correction.measurement.from_twiss(current)
        assert correction.check_goals(reading)['coupling_target_met']
        correction.coupling_optimizer.c_minus_tol = 3e-4
        assert not correction.check_goals(reading)['coupling_target_met']
    result = correction.correct(twiss=current, settings=settings, max_iterations=4,
        orbit_corrector_strength_weight=100., orbit_only_if_needed=(mode == 'polish'))
    assert coupling.settings.c_minus_tol == .003
    report = result.report
    assert result.metrics['coupling'] == report['coupling']
    assert result.metrics['on_momentum_ready'] == report['on_momentum_ready']
    assert result.twiss is result.retained_reading.twiss
    if mode == 'polish':
        assert calls == ['coupling', 'optics']
        assert report['status'] == 'converged' and report['on_momentum_ready']
        assert report['c_minus_tol'] == 3e-4
        assert report['coupling']['c_minus'] == .0002
    elif mode == 'converge':
        assert calls == ['coupling', 'optics'] * 2
        assert report['status'] == 'converged' and report['on_momentum_ready']
        assert not report['history'][0]['coupling_target_met']
        assert report['history'][0]['optics_target_met']
        assert len(draws) == 3  # Initial, combined optics step, coupling; skips reuse snapshots.
    else:
        assert report['status'] == ('stalled' if mode == 'stall' else 'interrupted')
        assert calls == (['coupling', 'optics'] if mode == 'stall' else ['coupling'])
        assert not report['on_momentum_ready'] and len(draws) == 1


@pytest.mark.parametrize('failures, limit, allowances, expected_status', [
    ([3, 3], 6, [6, 3], 'failed'),
    ([2, 1, 3], 6, [6, 4, 3], 'failed'),
    ([3, 3], None, [None, None], 'stalled'),
])
def test_orbit_failure_allowance_spans_stages_and_resets_per_destination(
        monkeypatch, failures, limit, allowances, expected_status):
    state = dict(revision=0)
    line = SimpleNamespace(get=lambda names: [state[name] for name in names])
    calls, draws = [], []
    measurement = SyntheticMeasurement(line, readout=lambda tw: draws.append(tw) or {})
    twiss = SimpleNamespace(particle_on_co=object())

    class Stage(SyntheticStage):
        def correct(self, **kwargs):
            index = len(calls)
            assert kwargs['max_orbit_failures'] == allowances[index]
            assert kwargs['max_consecutive_orbit_failures'] == 3
            calls.append(self.name)
            count = failures[index]
            # A stage may make progress after fewer than three failed gains.
            if count < 3:
                state['revision'] += 1
            status = ('failed' if limit is not None and count >= allowances[index]
                      else 'stalled')
            return SimpleNamespace(twiss=twiss, retained_reading=kwargs['reading'],
                report=dict(status=status, orbit_failures=count))

    coupling_settings = SimpleNamespace(c_minus_tol=.003, dispersion_rms_tol=.003,
                                         gains=(.5,), rescale_tunes=True)

    correction = SyntheticCorrection(line)
    correction.orbit_correction = SimpleNamespace(measurement=measurement)
    correction.coupling_optimizer = SimpleNamespace(settings=coupling_settings, c_minus_tol=.003)
    correction.optics_optimizer = SimpleNamespace()
    correction.tune_optimizer = None
    correction.tune_correction = Stage('tunes')
    correction.coupling_correction = Stage('coupling', measurement)
    correction.optics_correction = Stage('optics', measurement)
    monkeypatch.setattr(correction, 'check_goals', lambda reading: dict(
        coupling=dict(c_minus=.01, dy_rms=.01),
        phase_optics=dict(phase_rms=[.01, .01], dx_rms=.01, tune_error=[.01, .01]),
        on_momentum_ready=False, all_targets_met=False, chromaticity=None))
    settings = SimpleNamespace(coupling=coupling_settings,
        optics=SimpleNamespace(gains=(1.,), noise_margin_sigma=3.),
        tunes=SimpleNamespace(gains=(1.,)), alternate_tunes=True, feedback=FeedbackSettings())

    for destination in range(2):
        calls.clear()
        result = correction.correct(twiss=twiss, settings=settings, max_iterations=4,
            orbit_corrector_strength_weight=100., max_orbit_failures=limit,
            max_consecutive_orbit_failures=3)
        assert calls == ['coupling', 'optics', 'coupling'][:len(failures)]
        assert result.report['status'] == expected_status
        assert result.report['orbit_failures'] == sum(failures)
        assert result.report['stop_reason'] == ('orbit_failure_limit' if limit else None)
        assert len(draws) == destination + 1  # No fresh phase acquisition on exhaustion.


@pytest.mark.parametrize('disabled_stage', [None, 'coupling', 'optics'])
def test_disabled_stage_goal_does_not_block_enabled_goals(disabled_stage):
    state = dict(c_minus=.001 if disabled_stage == 'coupling' else .0002, revision=0)
    line = SimpleNamespace(get=lambda names: [state[name] for name in names])
    calls = []
    twiss = SimpleNamespace(**state, particle_on_co=object(), bx=np.zeros(2), by=np.zeros(2), kick=2e-6)
    phase = SyntheticMeasurement(line)
    coupling = SimpleNamespace(c_minus_tol=.0003,
        compute_metrics=lambda m: dict(c_minus=m.c_minus, dy_rms=0., coupling_rms=np.zeros(2)),
        goal=lambda m, *, metrics=None: m.c_minus < .0003)
    optics = SimpleNamespace(goal=lambda m, *, metrics=None: disabled_stage != 'optics',
        compute_metrics=lambda m: dict(phase_rms=np.zeros(2), dx_rms=0., tune_error=np.zeros(2)))

    class Stage(SyntheticStage):
        def correct(self, *, reading, **kwargs):
            calls.append(self.name)
            return SimpleNamespace(twiss=reading.twiss, retained_reading=reading,
                report=dict(status='converged', orbit_failures=0))

    correction = SyntheticCorrection(line)
    correction.coupling_optimizer, correction.optics_optimizer = coupling, optics
    correction.tune_optimizer = SimpleNamespace(goal=lambda m: True)
    correction.orbit_correction = SimpleNamespace(measurement=phase,
        optimizers=[SimpleNamespace(plane=p, monitor_indices=np.arange(2), knob_names=['kick']) for p in 'xy'],
        settings=SimpleNamespace(max_bpm_rms=1e-4, max_bpm_abs=.002))
    correction.tune_correction = Stage('tunes', phase)
    correction.coupling_correction = Stage('coupling', SyntheticMeasurement(line))
    correction.optics_correction = Stage('optics', phase)
    if disabled_stage is not None:
        setattr(correction.enabled, disabled_stage, False)
    settings = SimpleNamespace(coupling=SimpleNamespace(gains=(1.,), rescale_tunes=True),
        optics=SimpleNamespace(gains=(1.,), noise_margin_sigma=3.), alternate_tunes=True, feedback=FeedbackSettings(),
        tunes=SimpleNamespace(gains=(1.,)))
    result = correction.correct(twiss=twiss, settings=settings, max_iterations=3,
                                orbit_corrector_strength_weight=100.)
    assert result.report['status'] == 'converged' and result.metrics['all_targets_met']
    assert calls == [stage for stage in ('coupling', 'optics') if stage != disabled_stage]
    assert result.metrics['on_momentum_ready'] == (disabled_stage is None)
    if disabled_stage is not None:
        assert not result.metrics[disabled_stage + '_target_met']


@pytest.mark.parametrize('enabled', [False, True])
def test_chromaticity_waits_for_on_momentum_and_rechecks_after_trim(monkeypatch, enabled):
    state = dict(c_minus=.01, dqx=1., revision=0)
    line = SimpleNamespace(get=lambda names: [state[name] for name in names])
    calls, reads = [], []
    def twiss():
        return SimpleNamespace(**state, particle_on_co=object(), bx=np.zeros(2), by=np.zeros(2), kick=2e-6)
    phase = SyntheticMeasurement(line)
    coupling = SimpleNamespace(c_minus_tol=.003,
        compute_metrics=lambda m: dict(c_minus=m.c_minus, dy_rms=0., coupling_rms=np.zeros(2)),
        goal=lambda m, *, metrics=None: m.c_minus < .003)
    optics = SimpleNamespace(goal=lambda m, *, metrics=None: True,
        compute_metrics=lambda m: dict(phase_rms=np.zeros(2), dx_rms=0., tune_error=np.zeros(2)))
    qprime = SyntheticMeasurement(line, readout=lambda tw: reads.append(tw.c_minus) or {})
    chromaticity = SimpleNamespace(goal=lambda m, *, metrics=None: abs(m.dqx) < .1,
        compute_metrics=lambda m: dict(chromaticity_error=[m.dqx, 0.], objective=m.dqx**2))
    class Stage(SyntheticStage):
        def correct(self, *, reading, **kwargs):
            calls.append(self.name)
            if self.name == 'coupling':
                # Leave the first pass unready; Q' must neither measure nor correct.
                state['c_minus'] = .005 if calls.count('coupling') == 1 else .001
            elif self.name == 'chromaticity':
                assert state['c_minus'] < .003
                assert 'orbit_tune_feedback' not in kwargs
                assert 'max_orbit_failures' not in kwargs
                assert 'max_consecutive_orbit_failures' not in kwargs
                assert kwargs['max_iterations'] == 1
                if abs(state['dqx']) > .1:
                    state.update(dqx=0., c_minus=.01)  # Q' improves but disturbs coupling.
            state['revision'] += 1
            reading = phase.from_twiss(twiss())
            return SimpleNamespace(twiss=reading.twiss, retained_reading=reading,
                report=dict(status='converged', orbit_failures=0))

    correction = SyntheticCorrection(line)
    correction.coupling_optimizer, correction.optics_optimizer = coupling, optics
    correction.tune_optimizer = SimpleNamespace(goal=lambda m: True)
    correction.orbit_correction = SimpleNamespace(measurement=phase,
        optimizers=[SimpleNamespace(plane=p, monitor_indices=np.arange(2), knob_names=['kick']) for p in 'xy'],
        settings=SimpleNamespace(max_bpm_rms=1e-4, max_bpm_abs=.002))
    correction.tune_correction = Stage('tunes', phase)
    correction.coupling_correction = Stage('coupling', phase)
    correction.optics_correction = Stage('optics', phase)
    correction.chromaticity_optimizer, correction.chromaticity_correction = chromaticity, Stage('chromaticity', qprime)
    correction.enabled.chromaticity = enabled
    checked_readings = []
    check_goals = correction.check_goals
    def record(reading):
        checked_readings.append(reading)
        return check_goals(reading)
    monkeypatch.setattr(correction, 'check_goals', record)
    settings = SimpleNamespace(coupling=SimpleNamespace(gains=(1.,), rescale_tunes=True),
        optics=SimpleNamespace(gains=(1.,), noise_margin_sigma=3.), alternate_tunes=True, feedback=FeedbackSettings(),
        tunes=SimpleNamespace(gains=(1.,)), chromaticity=SimpleNamespace(gains=(1.,)))
    result = correction.correct(twiss=twiss(), settings=settings, max_iterations=4,
                                orbit_corrector_strength_weight=100., max_orbit_failures=6,
                                max_consecutive_orbit_failures=3)
    assert result.metrics['all_targets_met']
    assert calls[:4] == ['coupling', 'optics', 'coupling', 'optics']
    # Reuse the readiness check when Q' is skipped, recheck after each new reading.
    assert len(checked_readings) == (5 if enabled else 2)
    assert checked_readings[-1] is result.retained_reading
    if enabled:
        assert calls[4:] == ['chromaticity', 'coupling', 'optics', 'chromaticity']
        assert all(value < .003 for value in reads)
        assert not result.report['history'][1]['on_momentum_ready']
        assert result.metrics['chromaticity_target_met']
        last = result.report['history'][-1]['stages']
        assert correction.coupling_result.report is last['coupling']
        assert correction.optics_result.report is last['optics']
        assert correction.chromaticity_result.report is last['chromaticity']
    else:
        assert not reads and len(calls) == 4
        assert correction.chromaticity_result is None
        assert result.metrics['chromaticity'] is None
