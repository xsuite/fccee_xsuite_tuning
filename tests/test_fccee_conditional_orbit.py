"""Conditional cleanup preserves good readings and still enforces both bounds."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize('only_if_needed, case, skip', [
    (False, 'good', False),
    (True, 'good', True),
    (True, 'at_target', True),
    (True, 'x_rms', False),
    (True, 'y_rms', False),
    (True, 'peak', False),
    (True, 'nonfinite', False),
])
def test_conditional_cleanup(only_if_needed, case, skip, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('correction_with_orbit')
    orbit = dict(bx=np.zeros(10000), by=np.zeros(10000), kx=1e-6, ky=2e-6)
    if case == 'at_target':
        orbit['bx'][:] = 50e-6
    elif case in ('x_rms', 'y_rms'):
        orbit['b' + case[0]][:] = 60e-6
    elif case == 'peak':
        orbit['by'][0] = 2.1e-3  # RMS is still below target.
    elif case == 'nonfinite':
        orbit['bx'][0] = np.nan
    calls, acquisitions = [], []
    particle = object()

    def clean(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(orbit=SimpleNamespace(particle_on_co=particle), report=dict(ready=True))

    cleanup = SimpleNamespace(measurement=object(), correct_orbit_at_fixed_weight=clean,
        optimizers=[SimpleNamespace(plane=p, monitor_indices=np.arange(10000), knob_names=['k'+p])
                    for p in 'xy'],
        settings=SimpleNamespace(bpm_scale=50e-6, kick_scale=100e-6,
            target_bpm_rms=50e-6, max_bpm_rms=100e-6, max_bpm_abs=2e-3))
    measured = SimpleNamespace(acquisition=SimpleNamespace(get=lambda measurement: orbit))
    corrected_measurement = object()

    def measure(*, co_guess):
        acquisitions.append(co_guess)
        return corrected_measurement

    correction = object.__new__(module.CorrectionWithOrbit)
    correction.orbit_correction = cleanup
    correction.orbit_only_if_needed = only_if_needed
    correction.orbit_corrector_strength_weight = 100.
    correction._measure = measure
    result, report = correction._clean_orbit(measured)
    if skip:
        assert result is measured  # No new noise draw or change of accepted readings.
        assert calls == acquisitions == []
        assert report['ready'] and report['endpoint_target_met']
        assert report['iterations_attempted'] == 0
        assert report['stop_reason'] == 'already_at_orbit_target'
    else:
        assert result is corrected_measurement
        assert len(calls) == 1 and calls[0]['orbit'] is orbit
        assert calls[0]['corrector_strength_weight'] == 100. and calls[0]['require_ready']
        assert acquisitions == [particle]
