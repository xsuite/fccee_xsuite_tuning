"""Exercise the 101 handoff, response selection and rollback without a ring."""
from dataclasses import replace
from pathlib import Path
import json
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

import commissioning_run as runner
import commissioning_workflow as workflow
from commissioning_settings import make_commissioning_settings
from correction_quality import record_joint_quality
from commissioning_settings import commissioning_ip_settings, commissioning_skew_settings
from corr_chromatic_dy_and_coupling import skew_preservation_settings
import corr_chromatic_optics as normal
import response_cache as cache


def ip_workflow(line, directory, ip, fit):
    """Use the regular workflow with a one-knob machine for checkpoint tests."""
    line.metadata = dict(correction_knobs=dict(
        orbit=dict(x=dict(knobs=[]), y=dict(knobs=[])), optics=dict(knobs=['q']),
        coupling=dict(knobs=[]), tunes=dict(knobs=[]), chromaticity=dict(knobs=[])))
    return workflow.CommissioningWorkflow(
        line, optics_scan=SimpleNamespace(knob_names=[]), measurement_rngs=None, response_cache=None,
        settings=make_commissioning_settings(), config=runner.CommissioningRunConfig(123, directory, directory),
        ip_settings=ip, skew_settings=fit, chromatic_optics_settings=normal.ChromaticOpticsSettings())


def test_ip_progress_formats_trials_without_changing_history(tmp_path):
    from correction_progress import CorrectionProgress

    good = dict(gain=.5, accepted=True, objective=1., metrics={'x': 2.}, error=None)
    failed = dict(gain=1., accepted=False, objective=None, metrics=None, error='closed orbit')
    step = dict(iteration=0, trials=[failed, good], accepted_steps=1)
    waist = CorrectionProgress('waist', tmp_path, dict(history=[]))
    waist.record_iteration(step)
    saved = waist.row['iterations'][0]
    assert 'trials' not in saved
    assert saved['trial_errors'] == [dict(gain=1., error='closed orbit')]

    skew = CorrectionProgress('chromatic_dy_and_coupling', tmp_path, dict(history=[]))
    skew.record_iteration(step)
    assert skew.row['iterations'][0]['trials'] == [
        dict(gain=1., error='closed orbit'), dict(gain=.5, objective=1.)]
    assert step['trials'][1]['metrics'] == {'x': 2.}
    assert step['trials'][0]['objective'] is None
    assert 'trial_errors' not in step


def test_skew_progress_formats_structured_issues_only_on_output(tmp_path):
    from correction_progress import CorrectionProgress
    import json

    rdt = dict(observable='bpm_f1010_rms', delta=-.003, value=.006, limit=.004)
    beta = dict(observable='betx_error_rms', delta=.006, value=.03, limit=.02)
    coupling = dict(observable='c_minus', delta=0., value=.0007, limit=.0005)
    trial = dict(gain=.5, accepted=True, objective=1., metrics={}, failures=[rdt, beta])
    step = dict(iteration=0, accepted_steps=1, failures=trial['failures'], trials=[trial])
    progress = CorrectionProgress('chromatic_dy_and_coupling', tmp_path, dict(history=[]))
    progress.record_iteration(step)
    saved = json.loads((tmp_path/'progress.json').read_text())['history'][0]['iterations'][0]
    expected = ['BPM RDT=off_-0.0030_bpm_f1010', 'Off-momentum betx error +0.0060']
    assert saved['failures'] == saved['trials'][0]['failures'] == expected
    assert step['failures'] == trial['failures'] == [rdt, beta]

    result = dict(fit_failures=[rdt], verification_failures=[rdt, coupling],
                  failures=[rdt, coupling], acceptance_failures=[rdt, coupling, rdt])
    row = progress.record_result(result)
    assert row['fit_failures'] == [expected[0]]
    assert row['failures'] == row['acceptance_failures'] == [expected[0], 'c_minus=0.0007 exceeds 0.0005']
    assert result['acceptance_failures'] == [rdt, coupling, rdt]


def test_chromatic_optics_progress_preserves_trial_and_checkpoint_labels(tmp_path):
    from correction_progress import CorrectionProgress
    import json

    progress = CorrectionProgress('chromatic_optics', tmp_path, dict(settings={}, iterations=[], before={}))
    change = dict(observable='off_dy_growth', delta=-.006, value=.005, limit=.003)
    inherited = dict(observable='max_ip_alpha', delta=0., value=.05, limit=.03)
    trial = dict(gain=.25, failures=[change, inherited])
    progress.record_iteration(dict(iteration=2, trials=[trial], acceptance_failures=[change]))
    progress.retain_input(tmp_path/'trial.json', [dict(observable='invalid_optics', delta=.009)])
    saved = json.loads((tmp_path/'progress.json').read_text())
    assert saved['iterations'][0]['acceptance_failures'] == ['Dy -0.006']
    assert saved['iterations'][0]['trials'][0]['failures'] == ['Dy -0.006', 'max_ip_alpha +0.0000']
    assert saved['acceptance_failures'] == ['Invalid optics at +0.0090']
    assert trial['failures'] == [change, inherited]


def test_ip_preparation_requires_only_waist_and_chromatic_dy_and_coupling(tmp_path, monkeypatch):
    import json
    import ip_references
    ref = object()
    reference = SimpleNamespace(twiss=ref, reference_dir=tmp_path)
    monkeypatch.setattr(ip_references, 'nominal_ip_line', lambda *args: (None, reference))
    monkeypatch.setattr(ip_references, 'orbit_response_data', lambda *a: {})
    monkeypatch.setattr(ip_references, 'nominal_feedback', lambda *args: SimpleNamespace(base=ref))
    reference.twiss_kwargs = {}
    ip = replace(commissioning_ip_settings(), response_workers=1)
    monkeypatch.setattr(ip_references, 'ip_directory', lambda *_: (tmp_path, {}))
    monkeypatch.setattr(ip_references, 'build_waist_corr_optimizer', lambda *a, **kw: object())
    monkeypatch.setattr(ip_references, 'prepare_waist_response', lambda *a, **kw: ({}, dict(stage='waist')))
    name = 'chromatic_dy_and_coupling'
    spec = dict(stage=name)
    def evaluation(line, reference, feedback, settings):
        reference.off_momentum = dict.fromkeys(settings.momentum_offsets, ref)
        return SimpleNamespace(spec=spec, knobs=['skew'])
    monkeypatch.setattr(ip_references, 'nominal_chromatic_evaluation', evaluation)
    saved = []
    monkeypatch.setattr(ip_references, 'save_twiss', lambda path, tw, **kw: saved.append(tw))
    matrix = np.arange(8.).reshape(4, 2)
    path = tmp_path/f'{name}.npz'
    monkeypatch.setattr(ip_references, 'measure_chromatic_columns', lambda *a: matrix)
    ip_references.prepare_ip_responses(tmp_path, settings=ip)
    definitions = json.loads((tmp_path/'references.json').read_text())['definitions']
    assert definitions == {'waist': dict(stage='waist'), name: spec}
    assert saved == [ref] * (1 + len(ip.momentum_offsets))
    assert list(tmp_path.rglob('*.npz')) == [path]
    np.testing.assert_array_equal(cache.load_ip_response(path, spec)['matrix'], matrix)

    # Repeat preparation without remeasuring. Reject a stale matrix in place.
    monkeypatch.setattr(ip_references, 'measure_chromatic_columns', lambda *a: pytest.fail('Unexpected probes'))
    ip_references.prepare_ip_responses(tmp_path, settings=ip)
    spec['knobs'] = ['different_skew']
    with pytest.raises(ValueError, match='metadata mismatch'):
        ip_references.prepare_ip_responses(tmp_path, settings=ip)


@pytest.mark.parametrize('case', ['accepted', 'retained', 'normal_failed', 'skew_failed', 'incomplete', 'warning', 'polish_failed',
                                  'resolved', 'recovered', 'rejected', 'recovery_failed', 'retry_bad_orbit', 'wrong_origin'])
def test_101_entry_and_final_selection(monkeypatch, tmp_path, case, caplog):
    caplog.set_level('INFO', logger=workflow.__name__)
    calls = []
    waist = {'off_momentum': {}}
    retry = case in ('recovered', 'rejected', 'recovery_failed', 'retry_bad_orbit')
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
    machine.twiss = trims.copy
    clean = SimpleNamespace(twiss=reference, reference_dir=tmp_path, twiss_kwargs={})
    monkeypatch.setattr(runner, 'prepare_machine', lambda *a, **kw: machine)
    monkeypatch.setattr(runner, 'OpticsScan', lambda *a: SimpleNamespace(
        beta_star_scales=np.array([1.]), strengths=lambda *a: {}, knob_names=[]))
    monkeypatch.setattr(runner, 'OpticsResponseCache', lambda *a: SimpleNamespace(
        load_references=lambda *a: None, references={1.: reference},
        beta_star_scales=np.array([1.]), lattice_digest='test'))
    monkeypatch.setattr(runner, 'apply_fixed_taper', lambda line, *a: line.build_tracker())
    monkeypatch.setattr(runner, 'start_progress_log', lambda *a, **kw: None)
    monkeypatch.setattr(runner, 'load_ip_references', lambda *a, **kw: (clean, {}, {}))
    monkeypatch.setattr(runner, 'load_chromatic_optics_references', lambda *a: (clean, {}, 'response', 'preloaded'))
    monkeypatch.setattr(workflow.xt, 'load', lambda *a, **kw: machine)
    machine._radiation_model = 'mean'
    monkeypatch.setattr(workflow, 'thread_trajectory', lambda *a, **kw: SimpleNamespace(longitudinal=.01))
    monkeypatch.setattr(workflow, 'close_trajectory', lambda *a, **kw: SimpleNamespace(longitudinal=.02))

    @workflow._timed
    def initial_correction(self, co_guess):
        assert self.report['one_turn_change'] == dict(threading=.01, closure=.02)

    @workflow._timed
    def polish(self):
        if case == 'polish_failed':
            self.report.update(status='polishing_incomplete', polishing=dict(status='failed'))
        else:
            self.report['status'] = 'completed'
        self.accepted_twiss, self.accepted_metrics = machine.twiss(), {}

    monkeypatch.setattr(workflow.CommissioningWorkflow, 'initial_correction', initial_correction)
    monkeypatch.setattr(workflow.CommissioningWorkflow, 'polish', polish)
    retry_twiss = reference
    retry_model = SimpleNamespace(twiss=lambda: retry_twiss)
    def load_retry(source, directory, *, start):
        assert source.read_bytes() == b'waist' and directory == tmp_path and start == 'bpm'
        return retry_model

    def fit_retry(self, current, out, report, *, baseline):
        assert baseline is retry_twiss
        calls.append('retry')
        assert self.skew_settings.bpm_repair_fractions == (.5, .75, 1.)
        assert current is retry_model and self.line is None
        report(dict(iteration=0, accepted=True, objective=.2))
        target = out/'after_joint_skew.json.gz'
        target.write_bytes(b'retry')
        return None, target, dict(reload_checked=True, reloaded_tune_errors=[0., 0.],
            reloaded_orbit_rms_m=dict(x=2e-6 if case=='retry_bad_orbit' else 0., y=0.),
            orbit_tolerance_m=1e-6)

    @workflow._timed
    def prepare_ip(self):
        self.ip_orbit_data = {}
        if 'waist_reference' in self.ip_report:
            calls.append('refit')
            assert not self.stage_seconds  # A retry must not overwrite the original stage timings.
            assert self.line is None and self.output.read_bytes() == b'retry'
            assert self.ip_report['waist_reference'] is waist
            assert self.skew_settings.bpm_repair_fractions
            self.line = SimpleNamespace(get=lambda names: [6.]*len(names), set=lambda *a: None,
                                         to_json=lambda path: path.write_bytes(b'recovered'))
            self.line.twiss = lambda: dict(orbit=6.)
        else:
            calls.append('ip')
            assert self.line is machine and self.ip_prepared[0] is clean
            assert self.output.read_bytes() == b'global'
            assert self.ip_settings == commissioning_ip_settings()
            assert self.skew_settings == commissioning_skew_settings(make_commissioning_settings())

    @workflow._timed
    def correct_waist(self):
        calls.append('waist')
        self.waist_correction = 'original' if self.line is machine else 'recovered'
        (self.ip_dir/'after_waist.json.gz').write_bytes(b'waist')
        self.ip_report['history'].append(dict(stage='waist'))

    @workflow._timed
    def correct_chromatic_dy_and_coupling(self):
        calls.append('skew')
        assert self.waist_correction
        if case == 'skew_failed':
            raise ValueError('Skew validation failed')
        if case == 'incomplete':
            self.ip_report.update(status='incomplete')
            return
        first = self.line is machine
        self.chromatic_dy_and_coupling_correction = SimpleNamespace(
            source=self.waist_correction, measured=SimpleNamespace(off_momentum={.003: self.line}))
        if first:
            trims.update(orbit=1., tune=2.)
            self.line.to_json = lambda p: p.write_bytes(b'normal')
        target = self.ip_dir/'corrected_machine.json.gz'
        target.write_bytes(b'skew' if first else b'refit')
        self.ip_report.update(status='completed', after={},
            issues=[dict(stage='chromatic_dy_and_coupling', message='RDT')] if case=='warning' else [])
        self.ip_report['history'].append(dict(stage='chromatic_dy_and_coupling',
                                             before=waist if first else {}, issues=warnings))
        self.chromatic_dy_and_coupling_correction.last_twiss = self.line.twiss()
        self._accept_ip_checkpoint(target, {}, self.chromatic_dy_and_coupling_correction)

    def build_optics(current, clean, feedback, settings, ip_settings, **kw):
        calls.append('normal')
        assert kw['response'] == 'response' and kw['waist'] is waist
        assert kw['initial_off'][.003] is current
        first = current is machine
        def correct(*, report):
            if first:
                trims.update(orbit=3., tune=4., normal=5.)
                if case == 'normal_failed':
                    raise RuntimeError('Normal trial failed')
            elif case == 'recovery_failed':
                raise RuntimeError('Invalid trial')
            correction.last_twiss = current.twiss()
            return dict(objective=.5, accepted_steps=int(case != 'retained'))
        correction = SimpleNamespace(line=current, correct=correct, trim_report=lambda: {},
                               measured=SimpleNamespace(off_momentum={}),
                               ip_issues=lambda actual: warnings if retry and (first or case=='rejected') else [],
                               initial=object(), retain=lambda reading: None, restore=lambda: None,
                               validate_input=lambda report: report.update(before={}),
                               validate_checkpoint=lambda path: dict(
                                   validation=[], ip_targets_met={}, metrics={}, objective=.5, failures=[]))
        return correction

    cls = workflow.CommissioningWorkflow
    monkeypatch.setattr(workflow, 'load_correction_line', load_retry)
    monkeypatch.setattr(cls, '_fit_chromatic_dy_and_coupling', fit_retry)
    monkeypatch.setattr(cls, 'prepare_ip', prepare_ip)
    monkeypatch.setattr(cls, 'correct_waist', correct_waist)
    monkeypatch.setattr(cls, 'correct_chromatic_dy_and_coupling', correct_chromatic_dy_and_coupling)
    monkeypatch.setattr(workflow, 'IPOrbitTuneFeedback', lambda *a, **kw: None)
    monkeypatch.setattr(workflow, 'build_chromatic_optics_correction', build_optics)
    entry = Path(runner.__file__).with_name('101_correct.py')
    script = tmp_path/entry.name
    script.write_text(entry.read_text())
    if case == 'wrong_origin':
        clean.twiss = SimpleNamespace(name=np.array(['other']))
        monkeypatch.setattr(runner, 'prepare_machine', lambda *a, **kw: pytest.fail('Seed started'))
        with pytest.raises(ValueError, match='Global and IP references have different element orders'):
            runpy.run_path(str(script))
        return
    if case == 'skew_failed':
        with pytest.raises(ValueError, match='Skew validation failed'):
            runpy.run_path(str(script))
        directory = tmp_path/'experiments/commissioning_132504'
        assert (directory/'global_machine.json.gz').read_bytes() == b'global'
        assert json.loads((directory/'ip_correction/progress.json').read_text())['status'] == 'failed'
        assert not (directory/'final_machine.json.gz').exists()
        assert calls == ['ip', 'waist', 'skew']
        return
    if case == 'normal_failed':
        with pytest.raises(RuntimeError, match='Normal trial failed'):
            runpy.run_path(str(script))
        assert trims == dict(orbit=1., tune=2., normal=0.)
        assert not (tmp_path/'experiments/commissioning_132504/final_machine.json.gz').exists()
        return
    ns = runpy.run_path(str(script))
    final = ns['OUTPUT_DIR']/'final_machine.json.gz'
    timed = ['thread_trajectory', 'close_trajectory', 'initial_correction', 'squeeze', 'polish',
             'save_global_checkpoint']
    if case != 'polish_failed':
        timed.extend(['prepare_ip', 'correct_waist', 'correct_chromatic_dy_and_coupling'])
    timed.append('correct_chromatic_optics')
    if retry:
        timed.append('recover_coupling')
    timed.append('export_machine')
    assert list(ns['workflow'].stage_seconds) == timed
    if case in ('incomplete', 'polish_failed'):
        assert calls == ([] if case == 'polish_failed' else ['ip', 'waist', 'skew'])
        assert not final.exists() and not ns['quality']['tracking_ready']
        assert ns['output'].name == ('partial_machine.json.gz' if case == 'polish_failed' else 'global_machine.json.gz')
        assert ns['output'].read_bytes() == b'global' and ns['twiss'] is ns['global_twiss']
        assert [r.progress['status'] for r in caplog.records
                if getattr(r, 'event', None) == 'chromatic_optics_finished'] == ['not_run']
        return
    stages = ['waist', 'skew', 'normal']
    expected = ['ip', *stages]
    if retry:
        expected.append('retry')
        saved = json.loads((ns['OUTPUT_DIR']/'recovery/initial_skew/progress.json').read_text())
        assert saved['iterations'] == [dict(iteration=0, accepted=True, objective=.2)]
        if case == 'retry_bad_orbit':
            assert 'failed orbit or tune validation' in ns['workflow'].recovery.error
        else:
            expected.extend(['refit', *stages])
    assert calls == expected
    assert ns['chromatic_optics_correction'].line is ns['line']
    assert ns['output']==final
    assert ns['quality']['tracking_ready']
    recovery = ns['workflow'].recovery
    if retry:
        assert recovery.before == warnings and recovery.accepted == (case == 'recovered')
        assert ns['quality']['final_warnings'] == ([] if recovery.accepted else warnings)
        if case == 'recovered':
            assert ns['line'] is not machine and ns['twiss'] == dict(orbit=6.)
            assert ns['waist_correction'] == 'recovered'
            assert ns['chromatic_dy_and_coupling_correction'].source == 'recovered'
            assert ns['chromatic_optics_report'] is ns['workflow'].chromatic_optics_report
            assert final.read_bytes() == b'recovered'
            return
        assert ns['chromatic_optics_correction'].line is machine
    else:
        assert recovery is None
    assert ns['line'] is machine and ns['twiss'] == trims
    assert trims == (dict(orbit=1., tune=2., normal=0.) if case=='retained'
                     else dict(orbit=3., tune=4., normal=5.))
    assert ns['quality']['targets_met'] == (case!='warning')
    assert final.read_bytes()==(b'skew' if case=='retained' else b'normal')


@pytest.mark.parametrize('case', ['pass', 'grid', 'no_step', 'guard', 'objective', 'exception', 'invalid_input', 'interrupt'])
def test_joint_normal_only_exports_verified_improvement(tmp_path, monkeypatch, case, caplog):
    caplog.set_level('INFO', logger=normal.__name__)
    ip = commissioning_ip_settings()
    fit = commissioning_skew_settings(make_commissioning_settings())
    source=tmp_path/'input.json.gz'
    source.write_bytes(b'accepted skew')
    out=tmp_path/'normal_optics'
    metrics=dict(max_ip_alpha=.01, max_ip_beta_relative_error=.001, max_ip_dy_m=1e-7,
                 c_minus=.0004, max_ip_f1001=.0001, max_ip_f1010=.0001)
    line = SimpleNamespace(to_json=lambda p: p.write_bytes(b'trial'), get=lambda knobs: [.125])
    reference = SimpleNamespace(reference_dir=tmp_path, twiss=SimpleNamespace(name=['septum.p']))
    line.twiss = lambda: pytest.fail('Unexpected live Twiss')
    retained = []
    line.set = lambda *args: None

    class Fit(normal.ChromaticOpticsCorrection):
        def __init__(self, **fields):
            self.__dict__.update(fields)

        def validation_grid(self, measured):
            row = dict(error='mode') if next(validations) else dict(qx=170.13)
            return {'+0.0090': row}

        def retain(self, reading):
            assert self is ev
            retained.append(reading)

    ev = Fit(line=line, reference=reference, ip_settings=ip,
        restore=lambda: retained.append('restored'), knobs=['q'],scales=np.ones(1),
        momentum_offsets=(), metrics=lambda reading=None: metrics,
        initial=SimpleNamespace(value=1.), measured=SimpleNamespace(twiss=object(), value=.1, off_momentum={}),
        objective=lambda reading: reading.value**2,
        measurement=object.__new__(normal.MultiMomentumMeasurement))
    ev.measurement.reference = reference
    ev.measurement.scan = lambda tw, *, ideal, line: (tw, ideal, line)
    ev.measurement.read = lambda acquisition: SimpleNamespace(
        value=2. if case=='objective' else .1, acquisition=acquisition)
    checks=iter([[], [dict(observable='c_minus', delta=0.)] if case=='guard' else []])
    ev.check_goals=lambda measured=None:next(checks)
    ev.incoming_ip_issues=[]
    ev.ip_issues=lambda actual:[]
    run = ip_workflow(line, tmp_path, ip, fit)
    run.ip_orbit_data = {}
    run.accepted_twiss = incoming = object()
    run.accepted_off = incoming_off = {.003: object()}
    run.output, run.ready = source, True
    run.accepted_knob_values = [0.]
    run.ip_report = dict(history=[dict(before={})])
    run.chromatic_optics_prepared = (reference, {}, {}, 'cache')
    def build(current, reference, feedback, *args, **kwargs):
        assert feedback is incoming
        assert kwargs['initial_off'] is incoming_off
        return ev
    monkeypatch.setattr(workflow, 'IPOrbitTuneFeedback', lambda line, reference, baseline, *a, **kw: baseline)
    monkeypatch.setattr(workflow, 'build_chromatic_optics_correction', build)
    def reload_candidate(path, directory, *, start):
        assert directory == tmp_path and start == 'septum.p'
        assert path.read_bytes() == b'trial'
        return line
    monkeypatch.setattr('machine_preparation.load_correction_line', reload_candidate)
    monkeypatch.setattr('measurement.ip_twiss', lambda line, ref: 'reloaded')
    def optimize(*, report):
        report(dict(iteration=0, accepted=case!='no_step', objective=.5,
                    trials=[dict(gain=1., predicted=np.array([.5, np.nan]))]))
        saved = json.loads((out/'progress.json').read_text())
        assert saved['iterations'][0]['trials'][0]['predicted'] == [.5, None]
        if case=='exception':raise RuntimeError('unstable')
        if case=='interrupt':raise KeyboardInterrupt
        ev.result = dict(initial_objective=1., objective=.5, accepted_steps=int(case!='no_step'),
                         stop_reason='test')
        return ev.result
    ev.correct = optimize
    ev.trim_report = lambda: dict(q=dict(before=0., after=.125))
    validations=iter([case=='invalid_input',case=='grid'])
    if case in ('exception','invalid_input','interrupt'):
        error = KeyboardInterrupt if case == 'interrupt' else (RuntimeError, ValueError)
        with pytest.raises(error, match=None if case == 'interrupt' else 'unstable|Invalid input optics'):
            run.correct_chromatic_optics()
        assert list(run.stage_seconds) == ['correct_chromatic_optics']
        assert retained == [ev.initial, 'restored']
        status = 'interrupted' if case == 'interrupt' else 'failed'
        assert json.loads((out/'progress.json').read_text())['status'] == status
        assert not (out/'corrected_machine.json.gz').exists()
        return
    run.correct_chromatic_optics()
    result, report = run.output, run.chromatic_optics_report
    updates = [r.progress for r in caplog.records if getattr(r, 'event', None) == 'chromatic_optics_progress']
    assert [update['iteration'] for update in updates if 'iteration' in update] == [0]
    assert all('iterations' not in update for update in updates)
    assert len(report['iterations']) == 1
    assert retained == ([] if case == 'pass' else [ev.initial, 'restored'])
    assert source.read_bytes()==b'accepted skew'
    assert report['retained_input']==(case!='pass')
    assert report['status']==('completed' if case=='pass' else 'retained')
    assert (out/'corrected_machine.json.gz').exists()==(case=='pass')
    assert run.accepted_twiss is (ev.last_twiss if case == 'pass' else incoming)
    assert run.accepted_off == (ev.measured.off_momentum if case == 'pass' else incoming_off)
    assert result.read_bytes()==(b'trial' if case=='pass' else b'accepted skew')
    if case != 'no_step':
        assert json.loads((out/'normal_trims.json').read_text()) == {'q': dict(before=0., after=.125)}
    if case in ('grid','guard','objective'):
        assert report['stop_reason']=='validation_failed'


@pytest.mark.parametrize('offsets, reason', [
    ((), 'nonzero offsets'),
    ((-.009, .009), 'BPM RDT limits'),
    ((-.003, .003), 'matching momentum offsets'),
])
def test_incompatible_joint_settings_fail_before_global_work(tmp_path, offsets, reason):
    config = runner.CommissioningRunConfig(123, tmp_path, tmp_path/'out')
    ip = replace(commissioning_ip_settings(), momentum_offsets=offsets)
    with pytest.raises(ValueError, match=reason):
        runner.run_commissioning(config, ip_settings=ip)
    assert not config.output_dir.exists()


def test_waist_checkpoint_failure_preserves_fit_and_progress(tmp_path, monkeypatch):
    ip = commissioning_ip_settings()
    fit = commissioning_skew_settings(make_commissioning_settings())
    def fail_save(path):
        raise OSError('Cannot write checkpoint')

    line = SimpleNamespace(to_json=fail_save)
    run = ip_workflow(line, tmp_path, ip, fit)
    monkeypatch.setattr(workflow, 'ip_twiss', lambda *a: None)
    monkeypatch.setattr(workflow, 'ip_metrics', lambda *a: {})
    run.ip_prepared = (None, {'waist': {}}, {'waist': {}})
    run.ip_orbit_data = {}
    monkeypatch.setattr(workflow, 'IPOrbitTuneFeedback', lambda *a, **kw: None)

    def correct(*, report):
        report(dict(iteration=0, accepted=True, objective=.25))
        saved = json.loads((run.ip_dir/'progress.json').read_text())
        assert saved['history'][0]['iterations'][0]['objective'] == .25
        return dict(objective=.25, target_met=True, stop_reason='targets_met')

    monkeypatch.setattr(workflow, 'build_waist_correction', lambda *a, **kw: SimpleNamespace(correct=correct))
    with pytest.raises(OSError, match='Cannot write checkpoint'):
        with workflow.ip_progress(tmp_path/'global', run.ip_dir, ip, fit) as run.ip_report:
            run.correct_waist()
    saved = json.loads((run.ip_dir/'progress.json').read_text())
    assert saved['status'] == 'failed'
    assert saved['history'][0]['stop_reason'] == 'targets_met'
    assert saved['history'][0]['objective'] == .25


@pytest.mark.parametrize('custom_feedback', [False, True])
def test_joint_stage_incomplete_waist_continues_with_warning(tmp_path, monkeypatch, custom_feedback):
    ip = commissioning_ip_settings()
    if custom_feedback:
        ip = replace(ip, waist_feedback=replace(ip.waist_feedback, max_tune_steps=3))
    fit = commissioning_skew_settings(make_commissioning_settings())
    metrics = dict(qx=170.12, qy=138.24, qs=.03, max_ip_alpha=.1, max_ip_beta_relative_error=.01)
    line = SimpleNamespace(to_json=lambda p: p.write_bytes(b'waist' if 'waist' in p.name else b'skew'),
                           get=lambda names: [0.])
    initial = object()
    reference = SimpleNamespace(twiss=SimpleNamespace(qx=170.12))
    calls = iter([initial])
    monkeypatch.setattr(workflow, 'ip_twiss', lambda *a: next(calls))
    monkeypatch.setattr(workflow, 'ip_metrics', lambda *a: metrics)
    waist = SimpleNamespace(last_twiss=object(),
        correct=lambda *, report: dict(target_met=False, metrics=metrics, objective=1., stop_reason='stalled'),
        trim_report=lambda: {})
    monkeypatch.setattr(workflow, 'build_waist_correction', lambda *a, **kw: waist)
    monkeypatch.setattr(workflow, 'orbit_response_data', lambda *a: {})
    feedback_settings = []
    def feedback(line, reference, baseline, data, *, settings):
        feedback_settings.append((baseline, settings))
    monkeypatch.setattr(workflow, 'IPOrbitTuneFeedback', feedback)
    run = ip_workflow(line, tmp_path, ip, fit)
    stages = {'waist': {}, 'chromatic_dy_and_coupling': {}}
    run.ip_prepared = (reference, stages, stages)
    def skew(*, report):
        assert (run.ip_dir/'after_waist.json.gz').read_bytes() == b'waist'
        report(dict(iteration=0, accepted=True, accepted_steps=1, trials=[dict(cost=np.inf)]))
        stage = json.loads((run.ip_dir/'progress.json').read_text())['history'][1]
        assert stage['accepted_steps'] == 1
        assert stage['iterations'][0]['trials'] == [dict(cost=None)]
        return dict(objective=.5, accepted_steps=1)
    correction = SimpleNamespace(correct=skew, last_twiss=object(),
                                 measured=SimpleNamespace(off_momentum={.003: object()}),
                                 metrics=lambda: joint_metrics(ip), trim_report=lambda: {})
    monkeypatch.setattr(workflow, 'build_chromatic_dy_and_coupling_correction', lambda *a, **kw: correction)
    correction.validate_checkpoint = lambda path: dict(
        metrics=joint_metrics(ip), reload_checked=True, reloaded_orbit_rms_m={'x':0.,'y':0.},
        reloaded_tune_errors=[0.,0.], acceptance_failures=[], target_met=True)
    with workflow.ip_progress(tmp_path/'global', run.ip_dir, ip, fit) as run.ip_report:
        run.prepare_ip()
        assert run.line is line
        run.correct_waist()
        run.correct_chromatic_dy_and_coupling()
    assert list(run.stage_seconds) == ['prepare_ip', 'correct_waist', 'correct_chromatic_dy_and_coupling']
    candidate, report = run.output, run.ip_report
    assert feedback_settings == [(initial, ip.waist_feedback), (waist.last_twiss, fit.feedback)]
    assert run.accepted_twiss is correction.last_twiss and run.accepted_off is correction.measured.off_momentum
    assert run.chromatic_dy_and_coupling_correction is correction
    assert report['history'][1]['iterations'][0]['accepted']
    assert [row['stage'] for row in report['history']] == ['waist', 'chromatic_dy_and_coupling']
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
    fit=commissioning_skew_settings(make_commissioning_settings())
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
    fit = commissioning_skew_settings(make_commissioning_settings())
    original, refit = joint_metrics(ip), joint_metrics(ip)
    refit['off_momentum']['+0.0030']['c_minus'] = .002
    skew = dict(metrics=refit, before=refit, target_met=True, reload_checked=True,
                reloaded_orbit_rms_m={'x': 0., 'y': 0.}, reloaded_tune_errors=[0., 0.])
    progress = dict(waist_reference=original, history=[dict(metrics=refit, target_met=True), skew])
    record_joint_quality(progress, ip, fit)
    assert [(w['observable'], w['delta']) for w in skew['warnings']] == [('c_minus', .003)]


def test_polishing_miss_requires_valid_nominal_optics():
    report=dict(status='polishing_incomplete',nominal_reached=True,polishing=dict(status='stalled'))
    assert workflow.global_ready(report)
    assert not workflow.global_ready(dict(report,nominal_reached=False))
    assert not workflow.global_ready(dict(report,polishing=dict(status='failed')))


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
    fit=commissioning_skew_settings(make_commissioning_settings())
    metrics=joint_metrics(ip)
    metrics.update(max_ip_alpha=.045,tune_change=0.)
    ev=object.__new__(normal.ChromaticOpticsCorrection)
    ev.ip_settings,ev.skew_settings,ev.waist=ip,fit,joint_metrics(ip)
    ev.metrics=lambda measured:metrics
    ev.momentum_offsets,ev.measured=(),{0.:None}
    ev.orbit_tune_feedback=SimpleNamespace(settings=SimpleNamespace(tune_tolerance=1e-6,orbit_tolerance_m=1e-9),
                                errors=lambda tw:dict(x=0.,y=0.))
    ev.incoming_ip_issues=ev.ip_issues(metrics)
    extra=[]
    monkeypatch.setattr(normal.ChromaticOpticsCorrection,'preservation_issues',
                        lambda self, metrics:list(extra))
    assert ev.check_goals()==[]
    metrics['max_ip_alpha']=.04
    assert ev.check_goals()==[]
    extra.append(dict(observable='dx_change_rms_m', delta=0.))
    assert ev.check_goals()==extra
    metrics['max_ip_alpha']=.05
    assert [(i['observable'], i['delta']) for i in ev.check_goals()] == [
        ('dx_change_rms_m', 0.), ('max_ip_alpha', 0.)]


def test_unverified_skew_cannot_be_downgraded_to_warning():
    with pytest.raises(ValueError,match='not verified'):
        record_joint_quality(dict(history=[{},dict(reload_checked=False)]),None,None)


@pytest.mark.parametrize('alpha,beta,expected', [
    (.02, .003, (.031, .0051)), (.035, .00574, (.036, .00584))])
def test_skew_preservation_is_independent_of_absolute_quality(alpha, beta, expected):
    ip = commissioning_ip_settings()
    incoming = dict(max_ip_alpha=alpha, max_ip_beta_relative_error=beta)
    guard = skew_preservation_settings(ip, incoming)
    assert (guard.waist_alpha_tolerance, guard.waist_beta_relative_tolerance) == pytest.approx(expected)
    assert (ip.waist_alpha_tolerance, ip.waist_beta_relative_tolerance) == (.03, .005)
    trial = dict(joint_metrics(ip), max_ip_alpha=expected[0], max_ip_beta_relative_error=expected[1])
    from correction_quality import target_issues
    fit = commissioning_skew_settings(make_commissioning_settings())
    def missed(settings):
        return {i['observable'] for i in target_issues('chromatic_dy_and_coupling', trial, settings, fit, trial)}
    assert not missed(guard)
    assert missed(ip) == {'max_ip_alpha', 'max_ip_beta_relative_error'}
    trial['max_ip_alpha'] += .0001
    trial['max_ip_beta_relative_error'] += .00001
    assert missed(guard) == {'max_ip_alpha', 'max_ip_beta_relative_error'}
    with pytest.raises(ValueError, match='incoming waist'):
        skew_preservation_settings(ip, dict(incoming, max_ip_alpha=np.nan))


def test_rounded_limits_and_separate_warning_thresholds(tmp_path):
    from correction_quality import target_issues, warning_issues
    ip = commissioning_ip_settings()
    fit = commissioning_skew_settings(make_commissioning_settings())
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
def test_skew_proposal_uses_the_same_waist_limits_as_twiss(incoming_beta):
    import xtrack as xt
    from corr_chromatic_dy_and_coupling import (ChromaticDyAndCouplingCorrection,
        MultiMomentumMeasurement, ChromaticDyAndCouplingSettings,
        build_chromatic_dy_and_coupling_constraints)
    ev = object.__new__(ChromaticDyAndCouplingCorrection)
    ev.preservation_limits = skew_preservation_settings(commissioning_ip_settings(),
        dict(max_ip_beta_relative_error=incoming_beta, max_ip_alpha=.038))
    ev.line = None
    ev.momentum_offsets = ()
    twiss = xt.Table(dict(name=np.array(['ip']), betx=np.array([.4]), bety=np.array([.0008])))
    ev.reference = SimpleNamespace(ip_indices=np.array([0]), bpm_indices=[0], twiss=twiss, bpm_norm=1.)
    keys = ['ip_alfx', 'ip_alfy', 'ip_log_betx', 'ip_log_bety', 'ip_dy',
            'ip_f1001_real', 'ip_f1001_imag', 'ip_f1010_real', 'ip_f1010_imag', 'global_cminus']
    ev.settings = ChromaticDyAndCouplingSettings(bpm_rdt_limits=((0., .003, .003),))
    ev.initial = {0.: SimpleNamespace(qx=170.13, qy=138.2)}
    keys.extend(['bpm_dy', 'bpm_f1001_real', 'bpm_f1001_imag', 'bpm_f1010_real', 'bpm_f1010_imag'])
    with np.errstate(all='raise'):
        measurement = object.__new__(MultiMomentumMeasurement)
        measurement.reference, measurement.initial, measurement.groups = ev.reference, ev.initial, {}
        for key in keys:
            measurement.targets(key, lambda t: 0., scale=.005)
        limits = {c.tag: c for c in build_chromatic_dy_and_coupling_constraints(measurement, ev.settings, ev.preservation_limits)}
    for name in ('ip_alfx', 'ip_alfy'):
        assert limits[name].limit[0] == pytest.approx(.039)
    for key in ('betx', 'bety'):
        bound = limits['ip_log_'+key]
        delta = bound.center[0] - np.log(ev.reference.twiss[key][0])
        tol = max(.005, incoming_beta) + .0001
        assert np.expm1(delta + bound.limit[0]) == pytest.approx(tol)
        assert np.expm1(delta - bound.limit[0]) == pytest.approx(-min(tol, 1.))
