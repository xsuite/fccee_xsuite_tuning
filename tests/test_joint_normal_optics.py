"""Chromatic optics waist limits and validation grid."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import corr_chromatic_optics as normal
from commissioning_settings import make_commissioning_settings
from commissioning_settings import commissioning_ip_settings, commissioning_joint_fit
from correction_quality import joint_limits


IP = commissioning_ip_settings()
FIT = commissioning_joint_fit(make_commissioning_settings())


def failures(metrics, waist, settings):
    return [label for _, _, value, limit, rtol, label in joint_limits(metrics, waist, settings, FIT)
            if not value <= limit * (1 + rtol)]


def test_joint_guards_stay_anchored_at_waist():
    settings = replace(IP, momentum_offsets=(-.003, .003))
    waist = dict(off_momentum={key: dict(c_minus=c, beta_error_rms=dict(betx=.04, bety=.02))
                               for key, c in [('-0.0030', .0006), ('+0.0030', .0002)]})
    metrics = dict(dy_rms_m=.003, bpm_rdt_rms=dict(f1001=.0028, f1010=.0028),
                   off_momentum={k: dict(c_minus=c, beta_error_rms=dict(betx=.05, bety=.03),
                                         bpm_rdt_rms=dict(f1001=.004, f1010=.0039))
                                 for k, c in [('-0.0030', .0006*1.2), ('+0.0030', .0005)]})
    assert failures(metrics, waist, settings) == []
    metrics['dy_rms_m'] = .00301
    metrics['off_momentum']['-0.0030']['c_minus'] = .00073
    metrics['off_momentum']['+0.0030']['c_minus'] = .00051
    metrics['off_momentum']['+0.0030']['beta_error_rms']['bety'] = .0301
    metrics['off_momentum']['-0.0030']['bpm_rdt_rms']['f1010'] = np.nan
    assert set(failures(metrics, waist, settings)) == {
        'On-momentum BPM Dy', 'BPM f1010 -0.0030', 'Waist C- -0.0030', 'Waist C- +0.0030',
        'Waist bety +0.0030'}


def test_validation_reuses_fitted_momenta_and_records_invalid_modes():
    class Twiss(SimpleNamespace):
        def __getitem__(self, name):
            return getattr(self, name)

    good = Twiss(qx=170.13, qy=138.2, c_minus=.0002, dy=np.array([.002, .003]))
    calls = []

    def off(tw, offsets):
        calls.append(offsets)
        return {offsets[0]: Twiss(qx=170.13, qy=139.2)}

    ev = SimpleNamespace(settings=SimpleNamespace(validation_offsets=(0., -.006, .009)),
                         last_twiss=good, last_off={-.006: good}, off=off,
                         reference=SimpleNamespace(bpm_indices=np.array([0])))
    rows = normal.ChromaticOpticsCorrection.validation_grid(ev)
    assert calls == [(.009,)]
    assert rows['-0.0060']['dy_rms_m'] == pytest.approx(.002)
    assert 'Inconsistent tunes' in rows['+0.0090']['error']
