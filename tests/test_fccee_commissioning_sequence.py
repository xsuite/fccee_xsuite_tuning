"""Exercise the coupling/optics sequence with inner tunes and final-state readiness."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from measurement_helpers import SyntheticMeasurement


@pytest.mark.parametrize('mode', ['converge', 'stall', 'interrupt', 'polish'])
def test_sequence_rechecks_goals_after_tunes(tmp_path, mode, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('commissioning_correction')
    state = dict(c_minus=.001, dy=.001, phase=.001, tune=.02, revision=0)
    if mode == 'polish':
        state.update(phase=.0001, tune=0.)
    calls, draws = [], []

    def twiss():
        return SimpleNamespace(**state, particle_on_co=object(), bx=np.zeros(2), by=np.zeros(2))

    def measured(tw):
        draws.append(tw)
        return {}

    def coupling_metrics(tw):
        return dict(c_minus=tw.c_minus, dy_rms=tw.dy, coupling_rms=np.zeros(2), coupling_ip=0., dy_ip=0.)

    def optics_metrics(meas):
        return dict(phase_rms=np.full(2, meas.twiss.phase), dx_rms=0.,
                    tune_error=np.full(2, meas.twiss.tune))

    class Stage:
        knob_names = ['revision']

        def __init__(self, name):
            self.name = name

        def correct(self, **kwargs):
            calls.append(self.name)
            assert kwargs['max_iterations'] == 1 and kwargs['alternate_orbit']
            assert kwargs['alternate_tunes'] and kwargs['tune_gains'] == (1.,)
            assert kwargs['orbit_corrector_strength_weight'] == 100.
            if self.name == 'coupling':
                assert kwargs['min_iterations'] == 0 and coupling.dy_rms_tol == .003
                assert 'c_minus_tol' not in kwargs and 'dispersion_rms_tol' not in kwargs
            current = kwargs['measured'].twiss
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
            measurement = optics.measurement if self.name == 'optics' else coupling.measurement
            result.measurement = measurement.from_twiss(current) if changed else kwargs['measured']
            return result

    current = twiss()
    line = SimpleNamespace(get=lambda names: [state[name] for name in names])
    coupling = SimpleNamespace(measurement=SyntheticMeasurement(line), compute_metrics=coupling_metrics,
        settings=SimpleNamespace(c_minus_tol=.003, dispersion_rms_tol=.003),
        c_minus_tol=.003, dy_rms_tol=.003, rdt_rms_tol=np.inf, rdt_ip_tol=np.inf, dy_ip_tol=np.inf)
    coupling.goal = lambda measured: module.corr_coupling.goal(coupling, measured)
    optics = SimpleNamespace(compute_metrics=optics_metrics,
        goal=lambda m: m.twiss.phase < .0003 and abs(m.twiss.tune) < 1e-5,
        measurement=SyntheticMeasurement(line, readout=measured))
    orbit_cleanup = SimpleNamespace(measurement=SyntheticMeasurement(line),
        settings=SimpleNamespace(max_bpm_rms=100e-6, max_bpm_abs=.002))
    def prepare(self, **kwargs):
        self.orbit_cleanup = orbit_cleanup
        self.coupling_optimizer = coupling
        self.optics_optimizer = optics
        self.tune_optimizer = SimpleNamespace(measurement=SyntheticMeasurement(line),
            goal=lambda tw: abs(tw.tune) < 1e-5)
        self.tune_correction = Stage('tunes')
        self.coupling_correction = Stage('coupling')
        self.optics_correction = Stage('optics')
        self.knob_names = ['revision']
    monkeypatch.setattr(module.CommissioningCorrection, 'build_optimizers', prepare)
    correction = module.CommissioningCorrection(line, settings=None, measurement_rngs=None)
    settings = SimpleNamespace(coupling=SimpleNamespace(gains=(.5,), rescale_tunes=True),
        optics=SimpleNamespace(gains=(1.,), noise_margin_sigma=3.),
        tunes=SimpleNamespace(gains=(1.,)), alternate_tunes=True)
    if mode == 'polish':
        measured = optics.measurement.from_twiss(current)
        assert correction.evaluate(measured)['coupling_target_met']
        correction.coupling_optimizer.c_minus_tol = 3e-4
        assert not correction.evaluate(measured)['coupling_target_met']
    result = correction.correct(twiss=current, settings=settings, max_iterations=4,
        orbit_corrector_strength_weight=100.)
    assert coupling.settings.c_minus_tol == .003
    report = result.report
    assert result.metrics['coupling'] == report['coupling']
    assert result.metrics['on_momentum_ready'] == report['on_momentum_ready']
    assert result.twiss is result.measurement.twiss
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
    module = importlib.import_module('commissioning_correction')
    state = dict(revision=0)
    line = SimpleNamespace(get=lambda names: [state[name] for name in names])
    calls, draws = [], []
    measurement = SyntheticMeasurement(line, readout=lambda tw: draws.append(tw) or {})
    twiss = SimpleNamespace(particle_on_co=object())

    class Stage:
        knob_names = ['revision']

        def __init__(self, name):
            self.name = name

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
            return SimpleNamespace(twiss=twiss, measurement=kwargs['measured'],
                report=dict(status=status, orbit_failures=count))

    coupling_settings = SimpleNamespace(c_minus_tol=.003, dispersion_rms_tol=.003,
                                         gains=(.5,), rescale_tunes=True)
    def prepare(self, **kwargs):
        self.orbit_cleanup = None
        self.coupling_optimizer = SimpleNamespace(measurement=measurement, settings=coupling_settings, c_minus_tol=.003)
        self.optics_optimizer = SimpleNamespace(measurement=measurement)
        self.tune_optimizer = None
        self.tune_correction = Stage('tunes')
        self.coupling_correction = Stage('coupling')
        self.optics_correction = Stage('optics')
        self.knob_names = ['revision']
    monkeypatch.setattr(module.CommissioningCorrection, 'build_optimizers', prepare)
    correction = module.CommissioningCorrection(line, settings=None, measurement_rngs=None)
    monkeypatch.setattr(correction, 'evaluate', lambda measured: dict(
        coupling=dict(c_minus=.01, dy_rms=.01),
        phase_optics=dict(phase_rms=[.01, .01], dx_rms=.01, tune_error=[.01, .01]),
        on_momentum_ready=False, all_targets_met=False, chromaticity=None))
    settings = SimpleNamespace(coupling=coupling_settings,
        optics=SimpleNamespace(gains=(1.,), noise_margin_sigma=3.),
        tunes=SimpleNamespace(gains=(1.,)), alternate_tunes=True)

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


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('disabled_stage', [None, 'coupling', 'optics'])
def test_chromatic_stage_is_optional_and_all_goals_are_rechecked(monkeypatch, enabled, disabled_stage):
    module = importlib.import_module('commissioning_correction')
    state = dict(c_minus=.001 if disabled_stage == 'coupling' else .0002, g_minus=.8, revision=0)
    line = SimpleNamespace(get=lambda names: [state[name] for name in names])
    calls, chromatic_reads = [], []
    def twiss():
        return SimpleNamespace(**state, particle_on_co=object(), bx=np.zeros(2), by=np.zeros(2))
    phase = SyntheticMeasurement(line)
    coupling = SimpleNamespace(measurement=SyntheticMeasurement(line), c_minus_tol=.0003,
        compute_metrics=lambda m: dict(c_minus=m.c_minus, dy_rms=0., coupling_rms=np.zeros(2)),
        goal=lambda m: m.c_minus < .0003)
    optics = SimpleNamespace(measurement=phase, goal=lambda m: disabled_stage != 'optics',
        compute_metrics=lambda m: dict(phase_rms=np.zeros(2), dx_rms=0., tune_error=np.zeros(2)))
    chromatic_measurement = SyntheticMeasurement(line,
        readout=lambda tw: chromatic_reads.append(tw) or dict(g_plus=0j))

    class Stage:
        def __init__(self, name):
            self.name = name
            self.measurement = chromatic_measurement
            self.knob_names = ['revision']
            self.optimizer = SimpleNamespace(preparation_report={})
        def goal(self, measured):
            return abs(measured.g_minus) < .05
        def correct(self, *, measured, max_iterations, **kwargs):
            calls.append(self.name)
            assert max_iterations == 1
            changed = False
            if self.name == 'coupling' and state['c_minus'] > .0003:
                # On-momentum correction disturbs a previously satisfactory slope.
                state.update(c_minus=.0002, g_minus=.2)
                changed = True
            elif self.name == 'chromatic_coupling':
                assert 'alternate_orbit' not in kwargs and 'alternate_tunes' not in kwargs
                state['g_minus'] = .01
                if calls.count(self.name) == 1:
                    state['c_minus'] = .001  # Direct acceptance must not imply global readiness.
                changed = True
            if changed:
                state['revision'] += 1
                measured = (chromatic_measurement if self.name == 'chromatic_coupling'
                            else coupling.measurement).from_twiss(twiss())
            return SimpleNamespace(twiss=measured.twiss, measurement=measured,
                report=dict(status='converged', orbit_failures=0, trials=[]))

    def prepare(self, **kwargs):
        self.coupling_optimizer, self.optics_optimizer = coupling, optics
        self.tune_optimizer = SimpleNamespace(measurement=SyntheticMeasurement(line), goal=lambda m: True)
        self.orbit_cleanup = SimpleNamespace(measurement=SyntheticMeasurement(line),
            settings=SimpleNamespace(max_bpm_rms=1e-4, max_bpm_abs=.002))
        self.coupling_correction, self.optics_correction = Stage('coupling'), Stage('optics')
        self.chromatic_coupling = Stage('chromatic_coupling')
        self.knob_names = ['revision']
    monkeypatch.setattr(module.CommissioningCorrection, 'build_optimizers', prepare)
    correction = module.CommissioningCorrection(line, settings=None, measurement_rngs=None)
    correction.enabled.chromatic_coupling = enabled
    if disabled_stage is not None:
        setattr(correction.enabled, disabled_stage, False)
    settings = SimpleNamespace(coupling=SimpleNamespace(gains=(1.,), rescale_tunes=True),
        optics=SimpleNamespace(gains=(1.,), noise_margin_sigma=3.), alternate_tunes=True,
        tunes=SimpleNamespace(gains=(1.,)), chromatic_coupling=SimpleNamespace(gains=(1.,)))
    result = correction.correct(twiss=twiss(), settings=settings, max_iterations=3,
                                orbit_corrector_strength_weight=100.)
    assert result.report['status'] == 'converged' and result.metrics['all_targets_met']
    stages = [stage for stage in ('coupling', 'optics') if stage != disabled_stage]
    passes = 1
    if enabled:
        stages.append('chromatic_coupling')
        passes = 1 if disabled_stage == 'coupling' else 2
        first = result.report['history'][0]
        assert first['chromatic_coupling_target_met'] and not first['on_momentum_ready']
        assert first['all_targets_met'] == (disabled_stage == 'coupling')
        assert len(chromatic_reads) == 2 * passes
    else:
        assert not chromatic_reads
        assert result.metrics['chromatic_coupling'] is None
    assert calls == stages * passes
    assert result.metrics['on_momentum_ready'] == (disabled_stage is None)
    if disabled_stage is not None:
        assert not result.metrics[disabled_stage + '_target_met']


@pytest.mark.parametrize('enabled', [False, True])
def test_chromaticity_waits_for_on_momentum_and_rechecks_after_trim(monkeypatch, enabled):
    module = importlib.import_module('commissioning_correction')
    state = dict(c_minus=.01, dqx=1., revision=0)
    line = SimpleNamespace(get=lambda names: [state[name] for name in names])
    calls, reads = [], []
    def twiss():
        return SimpleNamespace(**state, particle_on_co=object(), bx=np.zeros(2), by=np.zeros(2))
    phase = SyntheticMeasurement(line)
    coupling = SimpleNamespace(measurement=phase, c_minus_tol=.003,
        compute_metrics=lambda m: dict(c_minus=m.c_minus, dy_rms=0., coupling_rms=np.zeros(2)),
        goal=lambda m: m.c_minus < .003)
    optics = SimpleNamespace(measurement=phase, goal=lambda m: True,
        compute_metrics=lambda m: dict(phase_rms=np.zeros(2), dx_rms=0., tune_error=np.zeros(2)))
    qprime = SyntheticMeasurement(line, readout=lambda tw: reads.append(tw.c_minus) or {})
    chromaticity = SimpleNamespace(measurement=qprime, goal=lambda m: abs(m.dqx) < .1,
        compute_metrics=lambda m: dict(chromaticity_error=[m.dqx, 0.], objective=m.dqx**2))
    class Stage:
        def __init__(self, name):
            self.name = name
        def correct(self, *, measured, **kwargs):
            calls.append(self.name)
            if self.name == 'coupling':
                # Leave the first pass unready; Q' must neither measure nor correct.
                state['c_minus'] = .005 if calls.count('coupling') == 1 else .001
            elif self.name == 'chromaticity':
                assert state['c_minus'] < .003
                assert 'alternate_orbit' not in kwargs and 'alternate_tunes' not in kwargs
                assert kwargs['max_iterations'] == 1
                if abs(state['dqx']) > .1:
                    state.update(dqx=0., c_minus=.01)  # Q' improves but disturbs coupling.
            state['revision'] += 1
            measured = phase.from_twiss(twiss())
            return SimpleNamespace(twiss=measured.twiss, measurement=measured,
                report=dict(status='converged', orbit_failures=0))
    def prepare(self, **kwargs):
        self.coupling_optimizer, self.optics_optimizer = coupling, optics
        self.tune_optimizer = SimpleNamespace(measurement=phase, goal=lambda m: True)
        self.orbit_cleanup = SimpleNamespace(measurement=phase,
            settings=SimpleNamespace(max_bpm_rms=1e-4, max_bpm_abs=.002))
        self.coupling_correction, self.optics_correction = Stage('coupling'), Stage('optics')
        self.chromaticity_optimizer, self.chromaticity_correction = chromaticity, Stage('chromaticity')
        self.knob_names = ['revision']
    monkeypatch.setattr(module.CommissioningCorrection, 'build_optimizers', prepare)
    correction = module.CommissioningCorrection(line, settings=None, measurement_rngs=None)
    correction.enabled.chromaticity = enabled
    settings = SimpleNamespace(coupling=SimpleNamespace(gains=(1.,), rescale_tunes=True),
        optics=SimpleNamespace(gains=(1.,), noise_margin_sigma=3.), alternate_tunes=True,
        tunes=SimpleNamespace(gains=(1.,)), chromaticity=SimpleNamespace(gains=(1.,)))
    result = correction.correct(twiss=twiss(), settings=settings, max_iterations=4,
                                orbit_corrector_strength_weight=100.)
    assert result.metrics['all_targets_met']
    assert calls[:4] == ['coupling', 'optics', 'coupling', 'optics']
    if enabled:
        assert calls[4:] == ['chromaticity', 'coupling', 'optics', 'chromaticity']
        assert all(value < .003 for value in reads)
        assert not result.report['history'][1]['on_momentum_ready']
        assert result.metrics['chromaticity_target_met']
    else:
        assert not reads and len(calls) == 4
        assert result.metrics['chromaticity'] is None
