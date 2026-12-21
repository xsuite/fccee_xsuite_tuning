"""Exercise the 101 handoff, response selection and rollback without a ring."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

import commissioning_run as runner
from commissioning_settings import make_commissioning_settings
import corr_ip
from corr_joint_ip import commissioning_ip_settings, commissioning_joint_fit
import corr_off_momentum_optics as normal
import ip_response_cache as cache


def test_joint_cache_uses_existing_chromatic_rows(tmp_path, monkeypatch):
    ref = object()
    model = SimpleNamespace(ref=ref, twiss=lambda: ref)
    monkeypatch.setattr(corr_ip, 'nominal_model', lambda *args: model)
    monkeypatch.setattr(corr_ip, 'orbit_response_data', lambda *args: {})
    monkeypatch.setattr(corr_ip, 'Feedback', lambda *args: None)
    stages = []
    def evaluation(model, stage, feedback, settings):
        stages.append(stage)
        return SimpleNamespace(spec=dict(stage=stage), base_off={.003: ref},
            slices={'global_cminus': (slice(1, 3), .001)})
    monkeypatch.setattr(corr_ip, 'make_evaluation', evaluation)
    def forbidden(*args, **kwargs):
        pytest.fail('Correction must use the prepared matrices')
    monkeypatch.setattr(corr_ip, 'measure_response', forbidden)
    matrix = np.arange(8.).reshape(4, 2)
    for name in ('waist', 'chromatic_coupling_dispersion'):
        spec = dict(stage=name)
        path = tmp_path/'ip_responses'/cache.fingerprint(spec)/f'{name}.npz'
        cache.save(path, spec, matrix)
    _, responses, definitions = corr_ip.prepare_ip_responses(tmp_path, joint=True, allow_build=False)
    assert stages == ['waist', 'chromatic_coupling_dispersion']
    np.testing.assert_array_equal(responses['joint_skew']['matrix'], matrix[[0, 3]])
    assert responses['joint_skew']['clean_off'][.003] is ref
    assert definitions['joint_skew']['stage'] == 'chromatic_coupling_dispersion'
    with pytest.raises(FileNotFoundError, match='coupling_dispersion.npz'):
        corr_ip.prepare_ip_responses(tmp_path, allow_build=False)


@pytest.mark.parametrize('case', ['accepted', 'retained', 'skew_failed', 'legacy'])
def test_101_entry_and_final_selection(monkeypatch, tmp_path, case):
    calls = []
    waist = {'off_momentum': {}}
    line = SimpleNamespace(set=lambda *a: None, twiss4d=lambda **kw: None,
                           to_json=lambda p: p.write_bytes(b'global'))
    result = SimpleNamespace(twiss=None, report={'status':'completed'})
    workflow = SimpleNamespace(combined_correction=None, run=lambda **kw: result)
    monkeypatch.setattr(runner, 'prepare_machine', lambda *a, **kw: line)
    monkeypatch.setattr(runner, 'OpticsScan', lambda *a: SimpleNamespace(
        beta_star_scales=np.array([1.]), strengths=lambda *a: {}))
    monkeypatch.setattr(runner, 'CommissioningWorkflow', lambda *a, **kw: workflow)
    for name in ('OpticsResponseCache','thread_trajectory','close_trajectory','start_progress_log'):
        monkeypatch.setattr(runner, name, lambda *a, **kw: None)
    def prepare(*a, **kw):
        assert kw['allow_build'] is False
        return 'preloaded'
    monkeypatch.setattr(runner, 'prepare_normal_responses', prepare)
    def ip(source, out, ref, *, settings, joint_fit):
        calls.append('ip')
        assert source.read_bytes() == b'global'
        assert settings == commissioning_ip_settings(joint=case!='legacy')
        if case=='legacy':
            assert joint_fit is None
        else:
            assert joint_fit == commissioning_joint_fit(make_commissioning_settings())
            assert joint_fit.joint_repair and joint_fit.check_after_tune
        out.mkdir()
        target = out/'corrected_machine.json.gz'
        target.write_bytes(b'skew')
        return target, dict(status='incomplete' if case=='skew_failed' else 'completed',
                            history=[dict(stage='waist'),dict(stage='joint_skew',before=waist)])
    def improve(source, out, ref, **kw):
        calls.append('normal')
        assert source.read_bytes() == b'skew'
        assert kw['prepared']=='preloaded'
        assert kw['waist_metrics'] is (None if case=='legacy' else waist)
        assert (kw['joint_fit'] is None) == (case=='legacy')
        out.mkdir()
        trial = out/'trial'
        trial.write_bytes(b'normal')
        return trial, dict(retained_input=case=='retained')
    monkeypatch.setattr(runner, 'run_ip_correction', ip)
    monkeypatch.setattr(runner, 'run_normal_optics', improve)
    entry = Path(runner.__file__).with_name('101_correct.py')
    script = tmp_path/entry.name
    source = entry.read_text()
    if case=='legacy':
        source = source.replace('USE_JOINT_IP = True', 'USE_JOINT_IP = False')
    script.write_text(source)
    ns = runpy.run_path(str(script))
    assert ns['USE_JOINT_IP'] == (case!='legacy')
    assert ns['RUN_OFF_MOMENTUM_OPTICS']
    final = ns['OUTPUT_DIR']/'final_machine.json.gz'
    if case=='skew_failed':
        assert calls==['ip'] and not final.exists()
        assert ns['output'].read_bytes()==b'global'
    else:
        assert calls==['ip','normal'] and ns['output']==final
        assert final.read_bytes()==(b'skew' if case=='retained' else b'normal')


@pytest.mark.parametrize('case', ['pass', 'grid', 'no_step', 'guard', 'objective', 'exception'])
def test_joint_normal_only_exports_verified_improvement(tmp_path, monkeypatch, case):
    ip = commissioning_ip_settings()
    fit = commissioning_joint_fit(make_commissioning_settings())
    source=tmp_path/'input.json.gz'
    source.write_bytes(b'accepted skew')
    out=tmp_path/'normal'
    metrics=dict(max_ip_alpha=.01, max_ip_beta_relative_error=.001, max_ip_dy_m=1e-7,
                 c_minus=.0004, max_ip_f1001=.0001, max_ip_f1010=.0001)
    line=SimpleNamespace(to_json=lambda p:p.write_bytes(b'trial'),build_tracker=lambda:None,
        tracker=SimpleNamespace(track_flags=SimpleNamespace()),configure_radiation=lambda **kw:None)
    model=SimpleNamespace(line=line,twiss=lambda:None)
    ev=SimpleNamespace(knobs=['q'],scales=np.ones(1),fit=np.ones(1,dtype=bool),target=np.zeros(1),
        last=None,last_off={},off=lambda tw:{},metrics=lambda:metrics,
        vector=lambda *a:np.array([2. if case=='objective' else .1]))
    checks=iter([[], ['Waist C-'] if case=='guard' else []])
    ev.failures=lambda:next(checks)
    def forbidden(*a,**kw):
        pytest.fail('A joint fit must not retaper or rerun IP correction')
    for name in ('prepare_radiating_line','run_ip_correction'):
        monkeypatch.setattr(normal,name,forbidden)
    monkeypatch.setattr(normal,'load_radiating_checkpoint',lambda *a:model)
    monkeypatch.setattr(normal,'orbit_response_data',lambda *a:{})
    monkeypatch.setattr(normal,'JointOrbitTuneFeedback',lambda *a:None)
    monkeypatch.setattr(normal,'JointNormalEvaluation',lambda *a,**kw:ev)
    monkeypatch.setattr(normal.xt,'load',lambda *a,**kw:line)
    def optimize(*args):
        if case=='exception':raise RuntimeError('unstable')
        return dict(initial_objective=1.,objective=.5,accepted_steps=int(case!='no_step'),
                    stop_reason='test',u=np.ones(1),values=np.zeros(1))
    monkeypatch.setattr(normal,'fit_normal_optics',optimize)
    monkeypatch.setattr(normal,'validation',lambda ev:{'+0.0090':dict(error='mode') if case=='grid' else dict(qx=170.13)})
    result,report=normal.run_normal_optics(source,out,tmp_path,ip_settings=ip,joint_fit=fit,
                                           waist_metrics={},prepared=(None,{}, {},'cache'))
    assert source.read_bytes()==b'accepted skew'
    assert report['retained_input']==(case!='pass')
    assert report['status']==('completed' if case=='pass' else 'retained')
    assert (out/'corrected_machine.json.gz').exists()==(case=='pass')
    assert result.read_bytes()==(b'trial' if case=='pass' else b'accepted skew')
    if case in ('grid','guard','objective'):
        assert report['stop_reason']=='validation_failed'


@pytest.mark.parametrize('offsets, reason', [
    ((), 'nonzero offsets'),
    ((-.009, .009), 'BPM RDT limits'),
    ((-.003, .003), 'matching momentum offsets'),
])
def test_incompatible_joint_settings_fail_before_global_work(tmp_path, offsets, reason):
    from dataclasses import replace
    config = runner.CommissioningRunConfig(123, tmp_path, tmp_path/'out',
                                            use_joint_ip=True, run_off_momentum_optics=True)
    ip = replace(commissioning_ip_settings(), momentum_offsets=offsets)
    with pytest.raises(ValueError, match=reason):
        runner.run_commissioning(config, ip_settings=ip)
    assert not config.output_dir.exists()


def test_joint_stage_incomplete_waist_does_not_run_skew(tmp_path, monkeypatch):
    import corr_joint_ip
    ip = commissioning_ip_settings()
    fit = commissioning_joint_fit(make_commissioning_settings())
    metrics = dict(qx=170.12, qy=138.24, qs=.03, max_ip_alpha=.1, max_ip_beta_relative_error=.01)
    line = SimpleNamespace(get=lambda names: [0.], to_json=lambda p: p.write_bytes(b'waist'))
    model = SimpleNamespace(twiss=lambda:None, metrics=lambda tw:metrics, target=lambda *a:np.zeros(1))
    spec = dict(knobs=['q'],scales=[.1])
    nominal = SimpleNamespace(ref=SimpleNamespace(qx=170.12),kw={})
    monkeypatch.setattr(corr_ip, 'prepare_ip_responses',lambda *a,**kw:
                        (nominal,{'waist':{}},{'waist':spec}))
    monkeypatch.setattr(corr_ip, 'prepare_radiating_line',lambda *a,**kw:(line,None))
    monkeypatch.setattr(corr_ip, 'Model',lambda *a:model)
    monkeypatch.setattr(corr_ip, 'orbit_response_data',lambda *a:{})
    monkeypatch.setattr(corr_ip, 'Feedback',lambda *a:None)
    monkeypatch.setattr(corr_ip, 'make_evaluation',lambda *a:SimpleNamespace(spec=spec))
    monkeypatch.setattr(corr_ip, 'correct_stage',lambda *a,**kw:dict(
        u=np.zeros(1),target_met=False,metrics=metrics,stop_reason='stalled'))
    monkeypatch.setattr(corr_joint_ip, 'run_joint_skew',lambda *a:pytest.fail('waist failed'))
    candidate, report = corr_ip.run_ip_correction(tmp_path/'global',tmp_path/'out',tmp_path,
                                                   settings=ip,joint_fit=fit)
    assert candidate.read_bytes()==b'waist'
    assert report['status']=='incomplete' and not report['accepted']
    assert report['history'][-1]['stop_reason']=='waist_targets_unmet'
