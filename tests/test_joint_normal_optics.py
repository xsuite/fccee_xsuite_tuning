"""Additional guards in the no-retaper chromatic optics experiment."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import experiment_joint_normal_optics as experiment
from experiment_joint_ip_skew import IP, FIT


def test_joint_guards_stay_anchored_at_waist():
    settings = replace(IP, momentum_offsets=(-.003, .003))
    waist = dict(off_momentum={key: dict(c_minus=c, beta_error_rms=dict(betx=.04, bety=.02))
                               for key, c in [('-0.0030', .0006), ('+0.0030', .0002)]})
    metrics = dict(dy_rms_m=.003, bpm_rdt_rms=dict(f1001=.0028, f1010=.0028),
                   off_momentum={k: dict(c_minus=c, beta_error_rms=dict(betx=.05, bety=.03),
                                         bpm_rdt_rms=dict(f1001=.0042, f1010=.0039))
                                 for k, c in [('-0.0030', .0006*1.2), ('+0.0030', .0005)]})
    assert experiment.joint_failures(metrics, waist, settings, FIT) == []
    metrics['dy_rms_m'] = .00301
    metrics['off_momentum']['-0.0030']['c_minus'] = .00073
    metrics['off_momentum']['+0.0030']['c_minus'] = .00051
    metrics['off_momentum']['+0.0030']['beta_error_rms']['bety'] = .0301
    metrics['off_momentum']['-0.0030']['bpm_rdt_rms']['f1010'] = np.nan
    assert set(experiment.joint_failures(metrics, waist, settings, FIT)) == {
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
                         last=good, last_off={-.006: good}, off=off,
                         model=SimpleNamespace(obs=np.array([0])))
    rows = experiment.validation(ev)
    assert calls == [(.009,)]
    assert rows['-0.0060']['dy_rms_m'] == pytest.approx(.002)
    assert 'Inconsistent tunes' in rows['+0.0090']['error']


@pytest.mark.parametrize('failure', [None, 'IP', 'grid', 'objective', 'no_step'])
def test_reload_and_retention(tmp_path, monkeypatch, failure):
    from dataclasses import asdict
    import json

    incoming = dict(qx=170.13, qy=138.2, max_ip_alpha=.02, max_ip_beta_relative_error=.001,
                    max_ip_dy_m=.3e-6, max_ip_f1001=.0001, max_ip_f1010=.0001, c_minus=.0004)
    final = dict(incoming, max_ip_alpha=.04 if failure == 'IP' else .01)
    source = tmp_path/'input'
    source.mkdir()
    machine = source/'candidate.json.gz'
    machine.write_bytes(b'joint')
    (source/'progress.json').write_text(json.dumps(dict(seed=1, status='completed', reload_checked=True,
        ip=asdict(IP), settings=asdict(FIT), before={}, after=incoming)))
    loaded = []

    def load(path, clean):
        loaded.append(path)
        line = SimpleNamespace(to_json=lambda name: name.write_bytes(b'normal'), get=lambda knobs: [.2])
        return SimpleNamespace(line=line, twiss=lambda: incoming if path == machine else final)

    ev = SimpleNamespace(knobs=['q'], scales=np.ones(1), fit=np.array([True]),
        target=np.zeros(1), off=lambda tw: {}, last=incoming,
        vector=lambda *args: np.array([2. if failure == 'objective' else .5]))
    ev.metrics = lambda: ev.last
    def readback():
        ev.last = ev.model.twiss()
        ev.measured = ev.vector()
        return ev.measured
    ev.readback = readback
    ev.objective = lambda measured: float(measured @ measured)
    ev.failures = lambda: IP.acceptance_failures(ev.last)
    monkeypatch.setattr(experiment.skew, 'load_model', load)
    monkeypatch.setattr(experiment, 'IPOrbitTuneFeedback', lambda *args, **kwargs: None)
    monkeypatch.setattr(experiment, 'ChromaticOpticsEvaluation', lambda *args, **kwargs: ev)
    monkeypatch.setattr(experiment.normal, 'fit_chromatic_optics', lambda *args: dict(
        initial_objective=1., objective=.5, accepted_steps=int(failure != 'no_step'),
        u=np.ones(1), values=np.zeros(1), stop_reason='no_improving_trial'))
    monkeypatch.setattr(experiment, 'validation', lambda ev: {
        '+0.0090': dict(error='unstable') if failure == 'grid' else dict(qx=170.14)})
    out = tmp_path/'normal'
    experiment.run(1, source, out, (None, {}, {}, 'cache'), None)
    p = experiment.read(out/'progress.json')
    assert machine.read_bytes() == b'joint'
    assert p['retained_input'] == (failure is not None)
    assert p['after'] == (incoming if failure else final)
    candidate = out/'normal_candidate.json.gz'
    assert loaded == ([machine] if failure == 'no_step' else [machine, candidate])
    assert p['output'] == str(machine if failure else candidate)
    if failure != 'no_step':
        assert json.loads((out/'normal_trims.json').read_text()) == {'q': dict(before=0., after=.2)}
    if failure == 'IP':
        assert 'IP restoration needed' in p['failures']
