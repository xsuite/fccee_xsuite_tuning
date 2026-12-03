"""Exercise the coupling/optics sequence with inner tunes and final-state readiness."""

import json
import importlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize('mode', ['converge', 'stall', 'interrupt'])
def test_sequence_rechecks_goals_after_tunes(tmp_path, mode, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('commissioning_workflow')
    state = dict(c_minus=.001, dy=.001, phase=.001, tune=.02, revision=0)
    calls, saved, draws = [], [], []

    def twiss():
        return SimpleNamespace(**state, particle_on_co=object(), bx=np.zeros(2), by=np.zeros(2))

    def measured(tw):
        draws.append(tw)
        return SimpleNamespace(twiss=tw)

    def coupling_metrics(tw):
        return dict(c_minus=tw.c_minus, dy_rms=tw.dy, coupling_rms=np.zeros(2))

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
                assert kwargs['min_iterations'] == 0 and kwargs['dispersion_rms_tol'] == .003
            current = kwargs['measured'].twiss if self.name == 'optics' else kwargs['twiss']
            changed = False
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
                          iterations_attempted=int(changed), trials=[])
            result = SimpleNamespace(twiss=current, report=report)
            if self.name == 'optics':
                result.measurement = measured(current) if changed else kwargs['measured']
            return result

    monkeypatch.setattr(module.corr_coupling, 'CouplingCorrection', lambda *a, **kw: Stage('coupling'))
    monkeypatch.setattr(module.corr_optics, 'OpticsCorrection', lambda *a, **kw: Stage('optics'))
    monkeypatch.setattr(module.corr_tune, 'TuneCorrection', lambda *a, **kw: Stage('tunes'))
    current = twiss()
    namespace = dict(SimpleNamespace=SimpleNamespace, Path=Path, np=np, json=json,
        perf_counter=perf_counter, started=perf_counter(), result=SimpleNamespace(),
        report=dict(status='converged', ready_for_optics=True, correction_seconds=1.),
        initial_twiss=current, initial_twiss_seconds=0., correction=Stage('coupling'), weight=100.,
        corr_coupling=SimpleNamespace(CouplingCorrection=lambda **kw: Stage('coupling')),
        corr_optics=SimpleNamespace(OpticsCorrection=lambda **kw: Stage('optics')),
        corr_tune=SimpleNamespace(TuneCorrection=lambda **kw: Stage('tunes')),
        coupling=SimpleNamespace(compute_metrics=coupling_metrics),
        optics=SimpleNamespace(compute_metrics=optics_metrics,
            goal=lambda m: m.twiss.phase < .0003 and abs(m.twiss.tune) < 1e-5),
        tunes=SimpleNamespace(goal=lambda tw: abs(tw.tune) < 1e-5),
        phase_measurement=SimpleNamespace(from_twiss=measured),
        measurement=SimpleNamespace(from_twiss=lambda tw: tw), orbit_cleanup=object(),
        line=SimpleNamespace(get=lambda names: [state[name] for name in names]),
        COUPLING_SETTINGS=SimpleNamespace(c_minus_tol=.003, dispersion_rms_tol=.003),
        ORBIT_SETTINGS=SimpleNamespace(max_bpm_rms=100e-6, max_bpm_abs=.002),
        OPTICS_SETTINGS=SimpleNamespace(), TUNE_SETTINGS=SimpleNamespace(),
        MAX_OUTER_ITERATIONS=4, COUPLING_GAINS=(.5,), OPTICS_GAINS=(1.,), TUNE_GAINS=(1.,),
        ALTERNATE_TUNES=True,
        RESCALE_TUNES=True, NOISE_MARGIN_SIGMA=3., PHASE_NOISE_STD=1e-4, PHASE_NOISE_SEED=12346,
        INPUT=tmp_path/'input.json', OUTPUT_DIR=tmp_path, correction_dir=tmp_path/'correction',
        cleanup_dir=tmp_path/'cleanup', coupling_dir=tmp_path/'coupling',
        preparation_seconds=1., cleanup_seconds=1., SHOW_PLOTS=False,
        plt=SimpleNamespace(close=lambda *args: None),
        save_combined_correction=lambda line, optics, result, directory: saved.append(result))
    namespace['CommissioningCorrection'] = module.CommissioningCorrection
    namespace['coupling'].settings = namespace['COUPLING_SETTINGS']
    namespace['optics'].measurement = namespace['phase_measurement']
    namespace['orbit_cleanup'] = SimpleNamespace(measurement=namespace['measurement'],
                                                settings=namespace['ORBIT_SETTINGS'])
    namespace['commissioning'] = module.CommissioningCorrection(namespace['line'],
        orbit_cleanup=namespace['orbit_cleanup'], coupling_optimizer=namespace['coupling'],
        optics_optimizer=namespace['optics'], tune_optimizer=namespace['tunes'])
    script = Path(__file__).resolve().parents[1] / '102_correct_coupling.py'
    source = script.read_text().split('# Alternate coupling and optics,', 1)[1].split('\n', 1)[1]
    exec(compile(source, str(script), 'exec'), namespace)
    report = namespace['report']
    assert saved[0] is namespace['result']
    assert saved[0].twiss is namespace['measured_optics'].twiss
    assert namespace['summary']['ready_for_squeeze'] is False
    if mode == 'converge':
        assert calls == ['coupling', 'optics'] * 2
        assert report['status'] == 'converged' and report['on_momentum_ready']
        assert not report['history'][0]['coupling_target_met']
        assert report['history'][0]['optics_target_met']
        assert len(draws) == 3  # Initial, combined optics step, coupling; skips reuse snapshots.
    else:
        assert report['status'] == ('stalled' if mode == 'stall' else 'interrupted')
        assert calls == (['coupling', 'optics'] if mode == 'stall' else ['coupling'])
        assert not report['on_momentum_ready'] and len(draws) == 1
