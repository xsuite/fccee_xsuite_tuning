"""Commissioning gates use BPM readout and preserve other workflows' goals."""

from types import SimpleNamespace

import numpy as np
import pytest

from commissioning_readiness import CommissioningReadiness
from correction_workflow import FCCeeCorrection


@pytest.fixture
def state():
    correction = object.__new__(FCCeeCorrection)
    tw = SimpleNamespace(x=np.array([1e-3]), y=np.array([30e-6]),
                         c_minus=.002, dy_rms=.0005)
    alignment = {'bpm': dict(shift_x='dx', shift_y='dy', rot_s_rad='roll')}
    line = SimpleNamespace(env=dict(dx=1e-3, dy=0., roll=np.pi/2))
    opts = {}
    for plane in 'xy':
        opts['orbit_' + plane] = SimpleNamespace(
            line=line, alignment_variables=alignment, monitor_names=['bpm'],
            monitor_indices=[0], plane=plane, goal=lambda tw: False)
    opts['coupling'] = SimpleNamespace(goal=lambda tw: False,
        compute_metrics=lambda tw: dict(c_minus=tw.c_minus, dy_rms=tw.dy_rms,
                                        coupling_rms=np.array([1., 1.])))
    for name in ('optics', 'tunes', 'chromaticity'):
        opts[name] = SimpleNamespace(goal=lambda tw: True)
    correction.optimizers = SimpleNamespace(**opts)
    correction.commissioning_readiness = CommissioningReadiness()
    return correction, tw


def test_readiness_uses_offset_and_roll_bpm_readout_not_true_orbit(state):
    correction, tw = state
    assert correction.goals_met(tw)
    # Legacy orbit/coupling goals fail, while the agreed commissioning ones pass.
    del correction.commissioning_readiness
    assert not correction.goals_met(tw)


@pytest.mark.parametrize('reading,expected', [(100e-6, True), (101e-6, False),
                                            (np.nan, False), (np.inf, False)])
def test_orbit_rms_boundary_and_nonfinite(state, reading, expected):
    correction, tw = state
    tw.y[:] = reading
    assert correction.goal_status(tw)['orbit_x_rms'] is expected


def test_peak_gate_is_independent_of_rms(state):
    correction, tw = state
    # One outlier in a large BPM set can meet RMS while violating peak.
    count = 1000
    tw.x = np.full(count, 1e-3)
    tw.y = np.zeros(count)
    tw.y[0] = 2.1e-3
    for plane in 'xy':
        opt = getattr(correction.optimizers, 'orbit_' + plane)
        opt.monitor_names = ['bpm'] * count
        opt.monitor_indices = np.arange(count)
    goals = correction.goal_status(tw)
    assert goals['orbit_x_rms'] and not goals['orbit_x_peak']
    tw.y[0] = 2e-3
    assert correction.goals_met(tw)


@pytest.mark.parametrize('cminus,dy,ready', [(.002, .0009, True),
    (.002, .001, True), (.002, .002999, True), (.002, .003, False),
    (.003, .0009, False), (np.nan, .0009, False), (.002, np.nan, False)])
def test_coupling_ignores_rdt_gate_but_requires_dispersion(state, cminus, dy, ready):
    correction, tw = state
    tw.c_minus, tw.dy_rms = cminus, dy
    policy = correction.commissioning_readiness
    assert policy.coupling_goal(correction.optimizers.coupling, tw) is ready
    assert correction.goals_met(tw) is ready


def test_chromaticity_gate_and_other_goals_remain_required(state):
    correction, tw = state
    correction.optimizers.chromaticity.goal = lambda tw: False
    assert correction.goals_met(tw, chrom=False)
    assert not correction.goals_met(tw, chrom=True)
    correction.optimizers.optics.goal = lambda tw: False
    assert not correction.goals_met(tw, chrom=False)


def test_log_reports_active_orbit_bounds(state):
    correction, tw = state
    messages = []
    correction.log = lambda *parts: messages.append(' '.join(map(str, parts)))
    for optimizer in vars(correction.optimizers).values():
        optimizer.print_metrics = lambda *a, **kw: None
    correction.log_iteration(1, tw)
    assert any('readiness bounds 100 um / 2 mm' in msg for msg in messages)
    assert not any('goal 10' in msg for msg in messages)


def test_squeeze_rejects_explicitly_not_ready_checkpoint(monkeypatch, tmp_path):
    import importlib.util
    import json
    from pathlib import Path
    import sys

    source = Path(__file__).resolve().parents[1] / '104_squeeze.py'
    spec = importlib.util.spec_from_file_location('squeeze_entry', source)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    entry.HERE = tmp_path
    optics_dir = tmp_path / 'analysis/desqueeze/squeeze'
    optics_dir.mkdir(parents=True)
    (optics_dir / 'manifest.json').write_text(json.dumps(dict(status='complete', n_optics=2)))
    for i in range(2):
        (optics_dir / f'optics_{i:03d}.json').write_text('{}')
    monkeypatch.setattr(sys, 'argv', [str(source), '--max-position', '1'])
    calls = []
    def load(path):
        calls.append(path)
        return SimpleNamespace(metadata={'phase_correction': {'ready_for_squeeze': False}})
    monkeypatch.setattr(entry.xt, 'load', load)
    with pytest.raises(ValueError, match='not ready for squeeze'):
        entry.main()
    assert len(calls) == 1
