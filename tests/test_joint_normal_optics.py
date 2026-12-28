"""Chromatic optics waist limits and validation grid."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import corr_chromatic_optics as normal
from commissioning_settings import make_commissioning_settings
from commissioning_settings import commissioning_ip_settings, commissioning_skew_settings
from correction_quality import target_issues


IP = commissioning_ip_settings()
FIT = commissioning_skew_settings(make_commissioning_settings())


def test_joint_guards_stay_anchored_at_waist():
    settings = replace(IP, momentum_offsets=(-.003, .003))
    waist = dict(off_momentum={key: dict(c_minus=c, beta_error_rms=dict(betx=.04, bety=.02))
                               for key, c in [('-0.0030', .0006), ('+0.0030', .0002)]})
    metrics = dict(dy_rms_m=.003, bpm_rdt_rms=dict(f1001=.0028, f1010=.0028),
                   off_momentum={k: dict(c_minus=c, beta_error_rms=dict(betx=.05, bety=.03),
                                         bpm_rdt_rms=dict(f1001=.004, f1010=.0039))
                                 for k, c in [('-0.0030', .0006*1.2), ('+0.0030', .0005)]})
    metrics.update(dict.fromkeys(settings.limits(), 0.))
    assert target_issues('chromatic_optics', metrics, settings, FIT, waist) == []
    metrics['dy_rms_m'] = .00301
    metrics['off_momentum']['-0.0030']['c_minus'] = .00073
    metrics['off_momentum']['+0.0030']['c_minus'] = .00051
    metrics['off_momentum']['+0.0030']['beta_error_rms']['bety'] = .0301
    metrics['off_momentum']['-0.0030']['bpm_rdt_rms']['f1010'] = .0041
    issues = target_issues('chromatic_optics', metrics, settings, FIT, waist)
    assert {(issue['observable'], issue['delta']) for issue in issues} == {
        ('dy_rms_m', 0.), ('bpm_f1010_rms', -.003), ('c_minus', -.003),
        ('c_minus', .003), ('bety_error_rms', .003)}

    metrics['off_momentum']['-0.0030']['bpm_rdt_rms']['f1010'] = np.nan
    with pytest.raises(ValueError, match='f1010'):
        target_issues('chromatic_optics', metrics, settings, FIT, waist)


def test_optics_growth_limits_stay_at_initial_after_accepting_a_step():
    correction = object.__new__(normal.ChromaticOpticsCorrection)
    correction.settings = normal.ChromaticOpticsSettings()
    correction.ip_settings = IP
    correction.momentum_offsets = (.003,)
    correction.optimizer = SimpleNamespace(constraints={
        'off_+0.0030_cminus': SimpleNamespace(limit=.0005),
        'off_+0.0030_dy': SimpleNamespace(limit=.006)})

    def metrics(dy, beta):
        row = dict(c_minus=.0001, dy_rms_m=dy, beta_error_rms=dict(betx=beta, bety=0.))
        return dict(tune_change=0., beta_change_rms=dict(x=0.), dx_change_rms_m=0.,
                    phase_change_rms=dict(x=0.), orbit_change_rms_m=dict(x=0.),
                    off_momentum={'+0.0030': row})

    correction.initial_reading = SimpleNamespace(metrics=metrics(.005, .04))
    correction.retained_reading = SimpleNamespace(metrics=metrics(.0059, .043))
    assert correction.preservation_issues(correction.retained_reading.metrics) == []
    # Both values would pass if the last accepted step had moved the limits.
    issues = correction.preservation_issues(metrics(.0061, .045))
    assert [(i['observable'], i['delta']) for i in issues] == [('off_dy_growth', .003), ('off_betx_growth', .003)]


def test_validation_reuses_fitted_momenta_and_records_invalid_modes():
    class Twiss(SimpleNamespace):
        def __getitem__(self, name):
            return getattr(self, name)

    good = Twiss(qx=170.13, qy=138.2, c_minus=.0002, dy=np.array([.002, .003]))
    calls = []

    def off(*, starting_twiss, offsets, line):
        calls.append(offsets)
        return {offsets[0]: Twiss(qx=170.13, qy=139.2)}

    from measurement import Acquisition, ChromaticOpticsReading
    measurement = object.__new__(normal.MultiMomentumMeasurement)
    measurement.off_momentum_twiss = off
    ev = SimpleNamespace(settings=SimpleNamespace(validation_offsets=(0., -.006, .009)), measurement=measurement,
                         reference=SimpleNamespace(bpm_indices=np.array([0])))
    scan = Acquisition(good)
    scan.line, scan.off_momentum_acquisitions = object(), {-.006: Acquisition(good)}
    measured = ChromaticOpticsReading(scan, SimpleNamespace(read=lambda acquisition: acquisition))
    rows = normal.ChromaticOpticsCorrection.validation_grid(ev, measured)
    assert calls == [(.009,)]
    assert rows['-0.0060']['dy_rms_m'] == pytest.approx(.002)
    assert 'Inconsistent tunes' in rows['+0.0090']['error']
