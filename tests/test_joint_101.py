"""Exercise the 101 handoff, response selection and rollback without a ring."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

import commissioning_run as runner
import commissioning_workflow as workflow
from commissioning_settings import make_commissioning_settings
import corr_ip
from corr_joint_ip import commissioning_ip_settings, commissioning_joint_fit, skew_preservation_settings
import corr_chromatic_optics as normal
import ip_response_cache as cache


def test_previous_campaign_switch_survives_recovery_config_copy(tmp_path):
    from dataclasses import replace
    config = runner.CommissioningRunConfig(seed=1, reference_dir=tmp_path, output_dir=tmp_path,
                                           run_off_momentum_optics=True)
    assert config.run_chromatic_optics
    assert replace(config, output_dir=tmp_path/'recovery').run_chromatic_optics


def test_joint_cache_uses_existing_chromatic_rows(tmp_path, monkeypatch):
    import ip_references
    ref = object()
    model = SimpleNamespace(ref=ref, twiss=lambda: ref, reference_dir=tmp_path)
    monkeypatch.setattr(corr_ip, 'nominal_model', lambda *args: model)
    monkeypatch.setattr(corr_ip, 'orbit_response_data', lambda *args: {})
    monkeypatch.setattr(corr_ip, 'Feedback', lambda *args: SimpleNamespace(base=ref))
    stages = []
    monkeypatch.setattr(corr_ip, 'build_waist_corr_optimizer', lambda *a, **kw: object())
    def cached_waist(optimizer, **kwargs):
        assert not kwargs['allow_build']
        stages.append('waist')
        return {}, dict(stage='waist')
    monkeypatch.setattr(ip_references, 'prepare_waist_response', cached_waist)
    def evaluation(model, feedback, settings):
        stage = 'chromatic_coupling_dispersion'
        stages.append(stage)
        return SimpleNamespace(spec=dict(stage=stage), base_off={.003: ref},
            slices={'global_cminus': (slice(1, 3), .001)})
    monkeypatch.setattr(ip_references, 'nominal_chromatic_evaluation', evaluation)
    monkeypatch.setattr(corr_ip, 'make_evaluation', lambda *a: SimpleNamespace(spec={}))
    def forbidden(*args, **kwargs):
        pytest.fail('Correction must use the prepared matrices')
    monkeypatch.setattr(corr_ip, 'measure_response', forbidden)
    monkeypatch.setattr(ip_references, 'measure_chromatic_columns', forbidden)
    matrix = np.arange(8.).reshape(4, 2)
    name = 'chromatic_coupling_dispersion'
    spec = dict(stage=name)
    path = tmp_path/'ip_responses'/cache.fingerprint(spec)/f'{name}.npz'
    cache.save(path, spec, matrix)
    _, responses, definitions = corr_ip.prepare_ip_responses(tmp_path, joint=True, allow_build=False)
    assert stages == ['waist', 'chromatic_coupling_dispersion']
    np.testing.assert_array_equal(responses['chromatic_dy_and_coupling']['matrix'], matrix[[0, 3]])
    assert responses['chromatic_dy_and_coupling']['clean_off'][.003] is ref
    assert definitions['chromatic_dy_and_coupling']['stage'] == 'chromatic_coupling_dispersion'
    with pytest.raises(FileNotFoundError, match='coupling_dispersion.npz'):
        corr_ip.prepare_ip_responses(tmp_path, allow_build=False)


@pytest.mark.parametrize('case', ['accepted', 'retained', 'normal_failed', 'skew_failed', 'warning',
                                  'legacy', 'resolved', 'recovered', 'rejected', 'recovery_failed'])
def test_101_entry_and_final_selection(monkeypatch, tmp_path, case):
    calls = []
    waist = {'off_momentum': {}}
    retry = case in ('recovered', 'rejected', 'recovery_failed')
    warnings = [dict(stage='chromatic_dy_and_coupling', observable='max_ip_f1001', delta=0.,
                     value=.001, warning_limit=.0006)] if retry or case == 'resolved' else []
    # Exercise the real workflow and rollback on a single mutable machine.
    trims = dict(orbit=0., tune=0., normal=0.)
    circuits = dict(orbit=dict(x=dict(knobs=['orbit']), y=dict(knobs=[])),
                    optics=dict(knobs=['normal']), tunes=dict(knobs=['tune']),
                    coupling=dict(knobs=[]), chromaticity=dict(knobs=[]))
    reference = SimpleNamespace(name=np.array(['bpm']))
    def set_values(names, values=None):
        trims.update(names if values is None else zip(names, values))
    machine = SimpleNamespace(build_tracker=lambda: None, set=set_values, get=lambda names: [trims[k] for k in names],
        metadata=dict(correction_knobs=circuits), get_table=lambda: reference,
        to_json=lambda p: p.write_bytes(b'global'))
    model = SimpleNamespace(line=machine, twiss=lambda: trims.copy())
    monkeypatch.setattr(runner, 'prepare_machine', lambda *a, **kw: machine)
    monkeypatch.setattr(runner, 'OpticsScan', lambda *a: SimpleNamespace(
        beta_star_scales=np.array([1.]), strengths=lambda *a: {}, knob_names=[]))
    monkeypatch.setattr(runner, 'OpticsResponseCache', lambda *a: SimpleNamespace(
        load_references=lambda *a: None, references={1.: reference}, lattice_digest='test'))
    monkeypatch.setattr(runner, 'apply_fixed_taper', lambda line, *a: line.build_tracker())
    monkeypatch.setattr(runner, 'start_progress_log', lambda *a, **kw: None)
    monkeypatch.setattr(runner, 'load_ip_references', lambda *a, **kw: ('clean', {}, {}))
    monkeypatch.setattr(runner, 'load_chromatic_optics_references', lambda *a: 'preloaded')
    monkeypatch.setattr(workflow, 'load_radiating_checkpoint', lambda *a: model)
    monkeypatch.setattr(workflow.xt, 'load', lambda *a, **kw: machine)
    for name in ('thread_trajectory','close_trajectory'):
        monkeypatch.setattr(workflow, name, lambda *a, **kw: None)
    monkeypatch.setattr(workflow.CommissioningWorkflow, 'initial_correction', lambda *a: None)
    def polish(self):
        self.report['status'] = 'completed'
        self.accepted_twiss, self.accepted_metrics = model.twiss(), {}
    monkeypatch.setattr(workflow.CommissioningWorkflow, 'polish', polish)
    def retry_skew(self, out, fit):
        calls.append('retry')
        assert fit.bpm_repair_fractions == (.5, .75, 1.)
        out.mkdir(parents=True)
        target = out/'after_joint_skew.json.gz'
        target.write_bytes(b'retry')
        return target
    monkeypatch.setattr(workflow.IPCorrection, 'retry_chromatic_dy_and_coupling', retry_skew)
    def ip(self, source, out, ref, *, settings, joint_fit, line, prepared, waist_reference=None):
        if waist_reference is not None:
            calls.append('refit')
            assert line is None and waist_reference is waist and source.read_bytes() == b'retry'
            assert joint_fit.bpm_repair_fractions
            trial = SimpleNamespace(get=lambda names: [6.]*len(names))
            self.model = SimpleNamespace(line=trial, twiss=lambda: dict(orbit=6.))
            self.waist_correction = self.chromatic_dy_and_coupling_correction = 'recovered'
            out.mkdir()
            target = out/'corrected_machine.json.gz'
            target.write_bytes(b'refit')
            return target, dict(status='completed', after={}, waist_reference=waist,
                                history=[dict(stage='chromatic_dy_and_coupling', before={})])
        assert line is machine and prepared[0] == 'clean'
        self.model = model
        self.waist_correction = self.chromatic_dy_and_coupling_correction = None
        trims.update(orbit=1., tune=2.)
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
                            after={}, issues=[dict(stage='chromatic_dy_and_coupling',message='RDT')] if case=='warning' else [],
                            history=[dict(stage='waist'),dict(stage='chromatic_dy_and_coupling',before=waist,issues=warnings)])
    def improve(source, out, ref, **kw):
        calls.append('normal')
        if source.read_bytes() == b'refit':
            assert kw['waist_metrics'] is waist
            if case == 'recovery_failed':
                raise RuntimeError('Invalid trial')
            kw['correction'].chromatic_optics_correction = 'recovered'
            out.mkdir()
            target = out/'trial'
            target.write_bytes(b'recovered')
            return target, dict(after={}, retained_input=False, issues=[] if case=='recovered' else warnings)
        assert source.read_bytes() == b'skew'
        assert kw['prepared']=='preloaded'
        assert kw['correction'].model.line is machine
        kw['correction'].chromatic_optics_correction = None
        trims.update(orbit=3., tune=4., normal=5.)
        if case == 'normal_failed':
            raise RuntimeError('Normal trial failed')
        assert kw['waist_metrics'] is (None if case=='legacy' else waist)
        assert (kw['joint_fit'] is None) == (case=='legacy')
        out.mkdir()
        trial = out/'trial'
        trial.write_bytes(b'normal')
        return trial, dict(after={}, retained_input=case=='retained', issues=warnings if retry else [])
    monkeypatch.setattr(workflow.IPCorrection, 'run', ip)
    monkeypatch.setattr(workflow, 'run_chromatic_optics', improve)
    entry = Path(runner.__file__).with_name('101_correct.py')
    script = tmp_path/entry.name
    source = entry.read_text()
    if case=='legacy':
        source = source.replace('USE_JOINT_IP = True', 'USE_JOINT_IP = False')
    script.write_text(source)
    if case == 'normal_failed':
        with pytest.raises(RuntimeError, match='Normal trial failed'):
            runpy.run_path(str(script))
        assert trims == dict(orbit=1., tune=2., normal=0.)
        assert not (tmp_path/'experiments/commissioning_132504/final_machine.json.gz').exists()
        return
    ns = runpy.run_path(str(script))
    assert ns['USE_JOINT_IP'] == (case!='legacy')
    assert ns['RUN_CHROMATIC_OPTICS']
    final = ns['OUTPUT_DIR']/'final_machine.json.gz'
    if case=='skew_failed':
        assert calls==['ip'] and not final.exists()
        assert ns['output'].read_bytes()==b'global'
    else:
        assert calls == ['ip', 'normal'] + (['retry', 'refit', 'normal'] if retry else [])
        assert ns['output']==final
        assert ns['quality']['tracking_ready']
        recovery = ns['workflow'].recovery
        if retry:
            assert recovery.before == warnings and recovery.accepted == (case == 'recovered')
            assert ns['quality']['final_warnings'] == ([] if recovery.accepted else warnings)
            if case == 'recovered':
                assert ns['line'] is not machine and ns['twiss'] == dict(orbit=6.)
                assert ns['chromatic_optics_correction'] == ns['waist_correction'] == 'recovered'
                assert ns['chromatic_dy_and_coupling_correction'] == 'recovered'
                assert ns['chromatic_optics_report'] is ns['workflow'].chromatic_optics_report
                assert final.read_bytes() == b'recovered'
                return
            assert ns['chromatic_optics_correction'] is None
        else:
            assert recovery is None
        assert ns['line'] is machine and ns['twiss'] == trims
        assert trims == (dict(orbit=1., tune=2., normal=0.) if case=='retained'
                         else dict(orbit=3., tune=4., normal=5.))
        assert ns['quality']['targets_met'] == (case!='warning')
        assert final.read_bytes()==(b'skew' if case=='retained' else b'normal')


@pytest.mark.parametrize('case', ['pass', 'grid', 'no_step', 'guard', 'objective', 'exception', 'invalid_input'])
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
        entrance=SimpleNamespace(vector=np.array([1.])),
        readback=lambda:np.array([2. if case=='objective' else .1]))
    checks=iter([[], ['Waist C-'] if case=='guard' else []])
    ev.failures=lambda:next(checks)
    ev.incoming_issues=[]
    ev.issues=lambda actual:[]
    def forbidden(*a,**kw):
        pytest.fail('A joint fit must not retaper or rerun IP correction')
    for name in ('load_correction_line','run_ip_correction'):
        monkeypatch.setattr(normal,name,forbidden)
    monkeypatch.setattr(normal,'load_radiating_checkpoint',lambda *a:model)
    monkeypatch.setattr(normal,'orbit_response_data',lambda *a:{})
    monkeypatch.setattr(normal,'JointOrbitTuneFeedback',lambda *a:None)
    monkeypatch.setattr(normal,'ChromaticOpticsEvaluation',lambda *a,**kw:ev)
    monkeypatch.setattr(normal.xt,'load',lambda *a,**kw:line)
    def optimize(*args):
        if case=='exception':raise RuntimeError('unstable')
        return dict(initial_objective=1.,objective=.5,accepted_steps=int(case!='no_step'),
                    stop_reason='test',u=np.ones(1),values=np.zeros(1))
    monkeypatch.setattr(normal,'fit_chromatic_optics',optimize)
    validations=iter([case=='invalid_input',case=='grid'])
    monkeypatch.setattr(normal,'validation',lambda ev:{'+0.0090':dict(error='mode') if next(validations) else dict(qx=170.13)})
    if case in ('exception','invalid_input'):
        import json
        with pytest.raises((RuntimeError,ValueError), match='unstable|Invalid input optics'):
            normal.run_chromatic_optics(source,out,tmp_path,ip_settings=ip,joint_fit=fit,
                                     waist_metrics={},prepared=(None,{}, {},'cache'))
        assert json.loads((out/'progress.json').read_text())['status']=='failed'
        assert not (out/'corrected_machine.json.gz').exists()
        return
    result,report=normal.run_chromatic_optics(source,out,tmp_path,ip_settings=ip,joint_fit=fit,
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
                                            use_joint_ip=True, run_chromatic_optics=True)
    ip = replace(commissioning_ip_settings(), momentum_offsets=offsets)
    with pytest.raises(ValueError, match=reason):
        runner.run_commissioning(config, ip_settings=ip)
    assert not config.output_dir.exists()


def test_joint_stage_incomplete_waist_continues_with_warning(tmp_path, monkeypatch):
    import corr_joint_ip
    ip = commissioning_ip_settings()
    fit = commissioning_joint_fit(make_commissioning_settings())
    metrics = dict(qx=170.12, qy=138.24, qs=.03, max_ip_alpha=.1, max_ip_beta_relative_error=.01)
    line = SimpleNamespace(get=lambda names: [0.], to_json=lambda p: p.write_bytes(b'waist'))
    model = SimpleNamespace(line=line, twiss=lambda:None, metrics=lambda tw:metrics, target=lambda *a:np.zeros(1))
    model.kw = dict(delta0=0., radiation_method='kick_as_co')
    line.metadata = dict(commissioning=dict(fixed_taper_sha256='fixed'))
    spec = dict(knobs=['q'], scales=[.1], steps=[.025], taper='fixed', **model.kw)
    monkeypatch.setattr(corr_ip, 'build_waist_corr_optimizer', lambda *a, **kw:
        SimpleNamespace(correction=SimpleNamespace(), vary=[SimpleNamespace(step=.025)],
                        set_response=lambda response: None))
    nominal = SimpleNamespace(ref=SimpleNamespace(qx=170.12),kw={})
    monkeypatch.setattr(corr_ip, 'prepare_ip_responses',lambda *a,**kw:
                        (nominal,{'waist':{},'chromatic_dy_and_coupling':{}},{'waist':spec,'chromatic_dy_and_coupling':{}}))
    monkeypatch.setattr(corr_ip, 'load_correction_line',lambda *a,**kw:line)
    monkeypatch.setattr(corr_ip, 'Model',lambda *a:model)
    monkeypatch.setattr(corr_ip, 'orbit_response_data',lambda *a:{})
    monkeypatch.setattr(corr_ip, 'Feedback',lambda *a:None)
    monkeypatch.setattr(corr_ip, 'make_evaluation',lambda *a:SimpleNamespace(spec=spec))
    monkeypatch.setattr(corr_ip, 'correct_stage',lambda *a,**kw:dict(
        u=np.zeros(1),target_met=False,metrics=metrics,stop_reason='stalled'))
    def skew(source, output, *args):
        assert source.read_bytes()==b'waist'
        candidate=output/'skew.json.gz'
        candidate.write_bytes(b'skew')
        m=joint_metrics(ip)
        return candidate,dict(before=m,metrics=m,reload_checked=True,
            reloaded_orbit_rms_m={'x':0.,'y':0.},reloaded_tune_errors=[0.,0.],
            accepted_steps=1,acceptance_failures=[],target_met=True)
    monkeypatch.setattr(corr_joint_ip, 'run_chromatic_dy_and_coupling',skew)
    candidate, report = corr_ip.run_ip_correction(tmp_path/'global',tmp_path/'out',tmp_path,
                                                   settings=ip,joint_fit=fit)
    assert candidate.read_bytes()==b'skew'
    assert report['status']=='completed' and not report['targets_met']
    assert [i['observable'] for i in report['issues']]==['max_ip_alpha','max_ip_beta_relative_error']


def joint_metrics(ip):
    return dict(qx=170.12,qy=138.24,qs=.03,max_ip_alpha=.01,max_ip_beta_relative_error=.001,
                c_minus=.0002,max_ip_f1001=.0001,max_ip_f1010=.0001,max_ip_dy_m=1e-7,
                dy_rms_m=.001,bpm_rdt_rms=dict(f1001=.002,f1010=.002),
                off_momentum={f'{d:+.4f}':dict(c_minus=.001,beta_error_rms=dict(betx=.01,bety=.02),
                    bpm_rdt_rms=dict(f1001=.003,f1010=.003)) for d in ip.momentum_offsets})


def test_inherited_misses_do_not_allow_other_or_larger_misses():
    from correction_quality import target_issues, regressions
    ip=commissioning_ip_settings()
    fit=commissioning_joint_fit(make_commissioning_settings())
    waist=joint_metrics(ip)
    metrics=joint_metrics(ip)
    def issues():
        return target_issues('chromatic_optics',metrics,ip,fit,waist)
    metrics['max_ip_alpha']=.04
    metrics['off_momentum']['-0.0030']['bpm_rdt_rms']['f1001']=.00421
    initial=issues()
    assert len(initial)==2
    assert initial[-1]['relative_excess']==pytest.approx(.00421/.004-1)
    metrics['max_ip_alpha']=.035
    assert not regressions(initial,issues())
    metrics['off_momentum']['+0.0030']['bpm_rdt_rms']['f1001']=.00421
    metrics['max_ip_alpha']=.041
    assert [i['delta'] for i in regressions(initial,issues())]==[0.,.003]
    metrics['c_minus']=np.nan
    with pytest.raises(ValueError,match='Invalid numerical result'):
        issues()


def test_skew_recovery_requires_fewer_warnings_without_regression():
    from correction_quality import needs_coupling_recovery, recovery_improves, warning_issues
    warning = dict(observable='bpm_f1001_rms', delta=.003, value=.009, warning_limit=.008)
    beta = dict(warning, observable='max_ip_beta_relative_error', delta=0.)
    assert not needs_coupling_recovery(warning_issues([beta, dict(warning, value=.008)]))
    assert needs_coupling_recovery([warning])
    assert recovery_improves([warning, beta], [warning])
    assert not recovery_improves([warning], [warning])
    assert not recovery_improves([warning, beta], [dict(warning, value=.010)])
    assert not recovery_improves([warning, beta], [dict(warning, delta=-.003)])


def test_refit_cannot_move_the_original_waist_reference():
    ip = commissioning_ip_settings()
    fit = commissioning_joint_fit(make_commissioning_settings())
    original, refit = joint_metrics(ip), joint_metrics(ip)
    refit['off_momentum']['+0.0030']['c_minus'] = .002
    skew = dict(metrics=refit, before=refit, target_met=True, reload_checked=True,
                reloaded_orbit_rms_m={'x': 0., 'y': 0.}, reloaded_tune_errors=[0., 0.])
    progress = dict(waist_reference=original, history=[dict(metrics=refit, target_met=True), skew])
    corr_ip.record_joint_quality(progress, ip, fit)
    assert [(w['observable'], w['delta']) for w in skew['warnings']] == [('c_minus', .003)]


def test_polishing_miss_requires_valid_nominal_optics():
    report=dict(status='polishing_incomplete',nominal_reached=True,polishing=dict(status='stalled'))
    assert runner.global_ready(report,True)
    assert not runner.global_ready(report,False)
    assert not runner.global_ready(dict(report,nominal_reached=False),True)
    assert not runner.global_ready(dict(report,polishing=dict(status='failed')),True)


def test_failure_removes_stale_final_and_keeps_checkpoint(tmp_path):
    checkpoint=tmp_path/'global_machine.json.gz'
    checkpoint.write_bytes(b'global')
    final=tmp_path/'final_machine.json.gz'
    final.write_bytes(b'old')
    report=runner.publish_failure(tmp_path,ValueError('No closed orbit'))
    assert report['status']=='failed' and not report['tracking_ready']
    assert not final.exists() and checkpoint.read_bytes()==b'global'
    assert runner.publish_failure(tmp_path,runner.SqueezeIncomplete('minimum step'))['status']=='squeeze_incomplete'


def test_normal_guards_allow_inherited_excess_but_keep_other_guards(monkeypatch):
    ip=commissioning_ip_settings()
    fit=commissioning_joint_fit(make_commissioning_settings())
    metrics=joint_metrics(ip)
    metrics.update(max_ip_alpha=.045,tune_change=0.)
    ev=object.__new__(normal.ChromaticOpticsEvaluation)
    ev.ip_settings,ev.joint_fit,ev.waist=ip,fit,joint_metrics(ip)
    ev.metrics=lambda measured:metrics
    ev.clean_off,ev.measured={},{0.:None}
    ev.feedback=SimpleNamespace(tune_tolerance=1e-6,orbit_tolerance_m=1e-9,
                                errors=lambda tw:dict(x=0.,y=0.))
    ev.incoming_issues=ev.issues(metrics)
    extra=[]
    monkeypatch.setattr(normal.NormalEvaluation,'change_failures',
                        lambda self, metrics:list(extra))
    assert ev.failures()==[]
    metrics['max_ip_alpha']=.04
    assert ev.failures()==[]
    extra.append('On-momentum Dx change')
    assert ev.failures()==extra
    metrics['max_ip_alpha']=.05
    assert ev.failures()==extra+['max_ip_alpha +0.0000']


def test_unverified_skew_cannot_be_downgraded_to_warning():
    with pytest.raises(ValueError,match='not verified'):
        corr_ip.record_joint_quality(dict(history=[{},dict(reload_checked=False)]),None,None)


@pytest.mark.parametrize('alpha,beta,expected', [
    (.02, .003, (.031, .0051)), (.035, .00574, (.036, .00584))])
def test_skew_preservation_is_independent_of_absolute_quality(alpha, beta, expected):
    ip = commissioning_ip_settings()
    incoming = dict(max_ip_alpha=alpha, max_ip_beta_relative_error=beta)
    guard = skew_preservation_settings(ip, incoming)
    assert (guard.waist_alpha_tolerance, guard.waist_beta_relative_tolerance) == pytest.approx(expected)
    assert (ip.waist_alpha_tolerance, ip.waist_beta_relative_tolerance) == (.03, .005)
    trial = dict(joint_metrics(ip), max_ip_alpha=expected[0], max_ip_beta_relative_error=expected[1])
    assert not guard.acceptance_failures(trial)
    assert len(ip.acceptance_failures(trial)) == 2
    trial['max_ip_alpha'] += .0001
    trial['max_ip_beta_relative_error'] += .00001
    assert len(guard.acceptance_failures(trial)) == 2
    with pytest.raises(ValueError, match='incoming waist'):
        skew_preservation_settings(ip, dict(incoming, max_ip_alpha=np.nan))


def test_rounded_limits_and_separate_warning_thresholds(tmp_path):
    from correction_quality import target_issues, warning_issues
    ip = commissioning_ip_settings()
    fit = commissioning_joint_fit(make_commissioning_settings())
    assert fit.bpm_rdt_limits == ((0., .003, .003), (.003, .004, .004), (.006, .008, .008))
    waist, metrics = joint_metrics(ip), joint_metrics(ip)
    metrics.update(max_ip_beta_relative_error=.0056, max_ip_alpha=.06,
                   max_ip_dy_m=2e-6, c_minus=.001, dy_rms_m=.006)
    for d, row in metrics['off_momentum'].items():
        value = .008 if abs(float(d)) == .003 else .016
        row['bpm_rdt_rms'] = dict(f1001=value, f1010=value)
    def score():
        return target_issues('chromatic_dy_and_coupling', metrics, ip, fit, waist)
    issues = score()
    assert len(issues) == 13 and not warning_issues(issues)
    final = tmp_path/'final_machine.json.gz'
    final.touch()
    quality = runner.publish_quality(tmp_path, dict(status='completed'),
        dict(issues=issues, history=[dict(issues=issues)]), None, final)
    assert quality['tracking_ready'] and not quality['targets_met']
    assert quality['issues'] == quality['final_issues'] == issues
    assert quality['warnings'] == quality['final_warnings'] == []
    metrics['off_momentum']['-0.0060']['bpm_rdt_rms']['f1010'] += .00001
    metrics['off_momentum']['+0.0030']['c_minus'] = .00121
    metrics['off_momentum']['+0.0060']['beta_error_rms']['betx'] = .0201
    metrics['max_ip_dy_m'] = 2.01e-6
    assert {(i['observable'], i['delta']) for i in warning_issues(score())} == {
        ('max_ip_dy_m', 0.), ('c_minus', .003), ('betx_error_rms', .006),
        ('bpm_f1010_rms', -.006)}


@pytest.mark.parametrize('incoming_beta', [.003, .00574, 1.2])
@pytest.mark.parametrize('commissioning', [False, True])
def test_skew_proposal_uses_the_same_waist_limits_as_twiss(incoming_beta, commissioning):
    from corr_chromatic_dy_and_coupling import (ChromaticDyAndCouplingEvaluation,
        ChromaticDyAndCouplingMeasurement, ChromaticDyAndCouplingSettings,
        build_chromatic_dy_and_coupling_constraints)
    ev = object.__new__(ChromaticDyAndCouplingEvaluation)
    ev.settings = skew_preservation_settings(commissioning_ip_settings(),
        dict(max_ip_beta_relative_error=incoming_beta, max_ip_alpha=.038))
    ev.model = SimpleNamespace(ii=np.array([0]), ref=dict(betx=np.array([.4]), bety=np.array([.0008])))
    ev.base_off = {}
    keys = ['ip_alfx', 'ip_alfy', 'ip_log_betx', 'ip_log_bety', 'ip_dy',
            'ip_f1001_real', 'ip_f1001_imag', 'ip_f1010_real', 'ip_f1010_imag', 'global_cminus']
    if commissioning:
        ev.fit = ChromaticDyAndCouplingSettings(bpm_rdt_limits=((0., .003, .003),))
        ev.fit_rows = slice(None)
        ev.baseline = None
        ev.model.norm = 1.
        keys.extend(['bpm_dy', 'bpm_f1001_real', 'bpm_f1001_imag', 'bpm_f1010_real', 'bpm_f1010_imag'])
    ev.slices = {key:(slice(i,i+1), .005) for i,key in enumerate(keys)}
    ev.target = np.zeros(len(keys))
    ev.target[2:4] = np.log([.4, .0008]) / .005
    with np.errstate(all='raise'):
        if commissioning:
            measurement = ChromaticDyAndCouplingMeasurement(ev)
            measurement.readings = [measurement.rows(key)[0] for key in keys]
            measurement.bind_limits(build_chromatic_dy_and_coupling_constraints(measurement))
            groups = {g['name']:g for g in ev.constraints}
        else:
            groups = {g['name']:g for g in ev.make_constraints()}
    for name in ('ip_alfx', 'ip_alfy'):
        assert groups[name]['radius'] * .005 == pytest.approx(.039)
    for name in ('ip_log_betx', 'ip_log_bety'):
        g = groups[name]
        delta = (g['center'][0] - ev.target[g['indices'][0]]) * .005
        tol = max(.005, incoming_beta) + .0001
        assert np.expm1(delta + g['radius'] * .005) == pytest.approx(tol)
        assert np.expm1(delta - g['radius'] * .005) == pytest.approx(-min(tol, 1.))
