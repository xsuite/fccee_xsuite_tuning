"""Progress publication and live-feed state, including retries and file restarts."""
import json
import logging
import os
from pathlib import Path
import sys
import threading
from contextlib import closing
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import urlencode

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from progress_log import ProgressLog, start_progress_log
from progress_viewer import RunFeed


def test_browser_folder_selection(tmp_path, monkeypatch, settings):
    import progress_viewer

    monkeypatch.setattr(progress_viewer, 'ROOT', tmp_path)
    monkeypatch.setenv('HOME', str(tmp_path))
    first = tmp_path / 'seed one + two'
    second = tmp_path / 'seed_three'
    first.mkdir()
    with closing(ProgressLog(first/'progress.jsonl', workflow='squeeze', settings=settings,
                             input_file='first.json')) as log:
        emit(log, 'workflow_started', dict(value=5.))

    server = ThreadingHTTPServer(('127.0.0.1', 0), progress_viewer.make_handler(
        {'existing': RunFeed(first/'progress.jsonl')}))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = HTTPConnection(*server.server_address)

    def get(**query):
        connection.request('GET', '/api/progress?' + urlencode(query))
        response = connection.getresponse()
        return response.status, json.loads(response.read())

    try:
        for folder in (str(first), first.name, '~/' + first.name):
            status, data = get(folder=folder)
            assert status == 200 and data['initial'] == 5.
            assert data['path'] == str(first/'progress.jsonl')
        assert get(run='existing')[1]['run_id'] == data['run_id']

        # A selected folder can start publishing later, without restarting the server.
        assert get(folder=str(second))[1]['available'] is False
        second.mkdir()
        with closing(ProgressLog(second/'progress.jsonl', workflow='error_ramp', settings=settings,
                                 input_file='second.json')) as log:
            emit(log, 'workflow_started', dict(value=0.))
        status, data = get(folder=str(second))
        assert status == 200 and data['metadata']['workflow'] == 'error_ramp'
        assert get(folder=str(first))[1]['initial'] == 5.

        # A file pasted instead of a folder gives a readable error, not a dropped request.
        status, data = get(folder=str(first/'progress.jsonl'))
        assert status == 400 and data['error']
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join()


def test_named_runs(monkeypatch, tmp_path):
    import progress_viewer
    captured = {}

    class Server:
        server_port = 8765

        def __init__(self, address, handler):
            captured['feeds'] = handler

        def serve_forever(self):
            pass

        def server_close(self):
            pass

    first, second = tmp_path/'first.jsonl', tmp_path/'second.jsonl'
    monkeypatch.setattr(sys, 'argv', ['progress_viewer.py', '--run', f'seed_1={first}',
                                    '--run', f'seed_2={second}'])
    monkeypatch.setattr(progress_viewer, 'ThreadingHTTPServer', Server)
    monkeypatch.setattr(progress_viewer, 'make_handler', lambda feeds: feeds)
    progress_viewer.main()
    assert captured['feeds']['seed_1'].path == first
    assert captured['feeds']['seed_2'].path == second


@pytest.fixture
def settings():
    return SimpleNamespace(coupling=SimpleNamespace(c_minus_tol=.003, dispersion_rms_tol=.003, rdt_noise_std=0.),
        orbit=SimpleNamespace(noise_std=0., target_bpm_rms=50e-6), optics=SimpleNamespace(phase_rms_tol=3e-4,
            horizontal_dispersion_rms_tol=.001, phase_noise_std=0.),
        tunes=SimpleNamespace(tune_tol=1e-5), polishing=SimpleNamespace(c_minus_tol=3e-4),
        chromaticity=SimpleNamespace(chromaticity_tol=.1))


def emit(handler, event, data=None, **extra):
    record=logging.LogRecord('diagnostic', logging.INFO, __file__, 1, 'Update %s', (event,), None)
    record.event=event
    record.progress=data or {}
    for key,value in extra.items(): setattr(record,key,value)
    handler.handle(record)


def test_ip_plan_survives_progress_serialization(tmp_path, settings):
    path = tmp_path / 'progress.jsonl'
    with closing(ProgressLog(path, workflow='squeeze', settings=settings,
                             input_file='input.json')) as log:
        emit(log, 'ip_planned', dict(stage_names=['waist', 'coupling_dispersion']))
        snapshot = RunFeed(path).snapshot()
        assert snapshot['ip_status'] == 'planned'
        assert snapshot['ip_stages'] == {
            'waist': {'status': 'pending'},
            'coupling_dispersion': {'status': 'pending'},
        }


def test_resume_keeps_global_history_and_updates_pid(tmp_path, settings, monkeypatch):
    path = tmp_path / 'progress.jsonl'
    with closing(ProgressLog(path, workflow='squeeze', settings=settings,
                             input_file='input.json')) as log:
        original_run_id = log.run_id
        emit(log, 'run_finished', dict(status='completed', metrics={}, beta_factor=1.))
    original = path.read_bytes()
    monkeypatch.setattr(os, 'getpid', lambda: 123456789)
    with closing(ProgressLog(path, workflow='squeeze', settings=settings,
                             input_file='input.json', resume=True)) as log:
        emit(log, 'ip_planned', dict(stage_names=['waist']))
        state = RunFeed(path).snapshot()
        assert state['run_id'] == original_run_id
        assert state['correction_status'] == 'completed'
        assert state['status'] == 'in_progress'
        assert state['metadata']['pid'] == 123456789
        assert state['ip_status'] == 'planned'
    assert path.read_bytes().startswith(original)
    before = path.read_bytes()
    with pytest.raises(ValueError, match='Cannot resume'):
        ProgressLog(path, workflow='squeeze', settings=settings,
                    input_file='other.json', resume=True)
    assert path.read_bytes() == before


def test_ip_plot_history_keeps_trial_decisions_and_restarts_cleanly(tmp_path, settings):
    path = tmp_path / 'progress.jsonl'
    with closing(ProgressLog(path, workflow='squeeze', settings=settings,
                             input_file='input.json')) as log:
        emit(log, 'ip_planned', dict(stage_names=['waist', 'coupling_dispersion']))
        for index, accepted in enumerate([True, False]):
            emit(log, 'ip_progress', dict(stage='waist', status='correcting',
                message='Trial evaluated', iteration=index, objective=3.,
                accepted=accepted, metrics={'max_ip_alpha': .01},
                response_source='nominal cache',
                fit_method='standard' if index==0 else 'cached_restart'))
        emit(log, 'ip_finished', dict(status='completed', before={'max_ip_alpha': .2},
                                      after={'max_ip_alpha': .01}))
        feed = RunFeed(path)
        state = feed.snapshot()
        history = state['ip_stages']['waist']['history']
        assert [item['accepted'] for item in history] == [True, False]
        assert [item['fit_method'] for item in history] == ['standard', 'cached_restart']
        assert history[1]['metrics'] == {'max_ip_alpha': .01}
        assert state['ip_result']['before'] == {'max_ip_alpha': .2}
        emit(log, 'ip_planned', dict(stage_names=['waist', 'coupling_dispersion']))
        state = feed.snapshot()
        assert state['ip_result'] is None
        assert state['ip_stages']['waist'] == {'status': 'pending'}


def test_flush_compact_trials_and_nonfinite_readouts(tmp_path, settings):
    path=tmp_path/'progress.jsonl'
    with_handler=ProgressLog(path, workflow='error_ramp', settings=settings, input_file='input.json')
    emit(with_handler,'iteration',dict(iteration=1,coupling=dict(c_minus=np.float64(.002)),
        phase_optics=dict(phase_rms=np.array([np.nan, .0002])),stages={'large':'not exported'}))
    emit(with_handler,'stage_finished',dict(status='stalled', trials=[dict(gain=.5, accepted=False,
        objective_before=3., after=dict(objective=2.), noise_margin=1.2, orbit={'huge':'history'})]),stage_name='optics')
    # The file must be usable before closing the publisher.
    records=[json.loads(line) for line in path.read_text().splitlines()]
    assert records[1]['data']['phase_optics']['phase_rms']==[None,.0002]
    assert 'stages' not in records[1]['data']
    trial=records[2]['data']['gain_trials'][0]
    assert trial['after']['objective']==2. and 'orbit' not in trial
    assert records[0]['data']['targets']['c_minus_polishing']==3e-4
    with_handler.close()


def test_accepted_progress_is_separate_from_rejected_trial_metrics(tmp_path,settings):
    path=tmp_path/'progress.jsonl'
    handler=ProgressLog(path,workflow='error_ramp',settings=settings,input_file='input.json')
    feed=RunFeed(path)
    emit(handler,'workflow_started',dict(value=0.))
    emit(handler,'trial_started',dict(index=1,from_fraction=0.,to_fraction=.1,accepted=False))
    emit(handler,'iteration',dict(iteration=1,coupling=dict(c_minus=.001)))
    emit(handler,'trial_finished',dict(index=1,from_fraction=0.,to_fraction=.1,accepted=True,seconds=3.))
    emit(handler,'trial_started',dict(index=2,from_fraction=.1,to_fraction=.2,accepted=False))
    emit(handler,'iteration',dict(iteration=1,coupling=dict(c_minus=.02)))
    emit(handler,'trial_finished',dict(index=2,from_fraction=.1,to_fraction=.2,accepted=False,seconds=4.))
    state=feed.snapshot()
    assert state['accepted']==.1 and state['trial'] is None
    assert state['accepted_metrics']['coupling']['c_minus']==.001
    assert state['metrics']['coupling']['c_minus']==.02 and state['metrics_attempt']==2
    assert state['accepted_count']==state['rejected_count']==1
    assert state['iteration_count']==2
    assert feed.snapshot()['iteration_count']==2  # No duplicate ingestion on polling.
    handler.close()


def test_full_squeeze_is_not_completion_before_polishing(tmp_path,settings):
    path=tmp_path/'progress.jsonl'
    handler=ProgressLog(path,workflow='squeeze',settings=settings,input_file='input.json')
    feed=RunFeed(path)
    emit(handler,'workflow_started',dict(value=5.))
    emit(handler,'trial_started',dict(index=1,from_factor=5.,to_factor=1.))
    emit(handler,'trial_finished',dict(index=1,from_factor=5.,to_factor=1.,accepted=True))
    state=feed.snapshot()
    assert state['accepted']==1. and state['status']=='in_progress'
    emit(handler,'polishing_started')
    assert feed.snapshot()['c_minus_tol']==3e-4
    emit(handler,'run_finished',dict(status='polishing_incomplete',beta_factor=1.,metrics={}))
    assert feed.snapshot()['status']=='polishing_incomplete'
    handler.close()


def test_partial_lines_and_restart_with_same_inode(tmp_path,settings):
    path=tmp_path/'progress.jsonl';feed=RunFeed(path)
    assert not feed.snapshot()['available']
    handler=ProgressLog(path,workflow='squeeze',settings=settings,input_file='input.json')
    old=feed.snapshot()['run_id'];handler.close()
    record=dict(version=1,run_id=old,event='workflow_started',time=100.,data=dict(value=5.))
    payload=json.dumps(record).encode()
    with path.open('ab') as stream: stream.write(payload[:25])
    assert feed.snapshot()['initial'] is None
    with path.open('ab') as stream: stream.write(payload[25:]+b'\n')
    assert feed.snapshot()['initial']==5.
    # Truncate/refill in place, larger than the old feed: size/inode alone cannot detect it.
    handler=ProgressLog(path,workflow='error_ramp',settings=settings,input_file='new.json')
    for _ in range(10): emit(handler,'log',dict(note='new'))
    state=feed.snapshot()
    assert state['run_id']!=old and state['initial'] is None
    assert state['metadata']['workflow']=='error_ramp'
    handler.close()


def test_deleted_or_corrupt_file_and_bounded_history(tmp_path,settings):
    path=tmp_path/'progress.jsonl';feed=RunFeed(path)
    handler=ProgressLog(path,workflow='error_ramp',settings=settings,input_file='input.json')
    for i in range(2010): emit(handler,'iteration',dict(iteration=i))
    handler.close()
    with path.open('a') as stream: stream.write('not json\n')
    state=feed.snapshot()
    assert len(state['iterations'])==2000 and state['iteration_count']==2010
    assert len(state['logs'])==300 and state['invalid_lines']==1
    path.unlink()
    assert not feed.snapshot()['available'] and feed.run_id is None


def test_ipython_rerun_replaces_previous_handler(tmp_path,settings):
    root=logging.getLogger();old_level=root.level
    first=start_progress_log(tmp_path/'first.jsonl',workflow='error_ramp',settings=settings,input_file='a')
    second=start_progress_log(tmp_path/'second.jsonl',workflow='squeeze',settings=settings,input_file='b')
    try:
        assert first.stream.closed and first not in root.handlers
        assert sum(isinstance(h,ProgressLog) for h in root.handlers)==1
        logging.getLogger('diagnostic').info('new run')
        assert 'new run' not in (tmp_path/'first.jsonl').read_text()
        assert 'new run' in (tmp_path/'second.jsonl').read_text()
    finally:
        root.removeHandler(second);second.close();root.setLevel(old_level)


def test_initial_setting_is_not_accepted_before_correction(tmp_path,settings):
    path=tmp_path/'progress.jsonl'
    handler=ProgressLog(path,workflow='squeeze',settings=settings,input_file='input.json')
    feed=RunFeed(path)
    emit(handler,'workflow_started',dict(value=5.))
    assert feed.snapshot()['accepted'] is None
    # Orbit cleanup publishes retained readings without counting outer iterations.
    for rms in (2e-4, 4e-5, 3e-5):
        emit(handler, 'orbit_progress', dict(orbit=dict(x=dict(bpm_rms=rms), y=dict(bpm_rms=rms/2))))
    state = feed.snapshot()
    assert state['initial'] == 5. and state['trial'] is None
    assert state['iteration_count'] == 0 and len(state['orbit_history']) == 3
    assert state['metadata']['targets']['orbit_rms'] == 50e-6
    # Initial coupling/optics samples appear before any squeeze attempt exists.
    emit(handler, 'iteration', dict(iteration=1, coupling=dict(c_minus=.002)))
    state = feed.snapshot()
    assert state['iterations'][0]['phase'] == 'Initial correction'
    assert state['iterations'][0]['metrics']['coupling']['c_minus'] == .002
    emit(handler,'correction_finished',dict(status='converged',all_targets_met=True))
    assert feed.snapshot()['accepted']==5.
    emit(handler, 'trial_started', dict(index=1, from_factor=5., to_factor=3.5))
    state = feed.snapshot()
    assert state['phase'] == 'Beta squeeze' and state['trial']['to_factor'] == 3.5
    assert len(state['orbit_history']) == 3 and len(state['iterations']) == 1
    squeeze_orbit = dict(x=dict(bpm_rms=4e-5, kick_rms=2e-6), y=dict(bpm_rms=2e-5, kick_rms=1e-6))
    emit(handler, 'iteration', dict(iteration=1, orbit=squeeze_orbit))
    assert feed.snapshot()['orbit_history'][-1]['metrics']['orbit'] == squeeze_orbit
    emit(handler, 'polishing_started')
    emit(handler, 'iteration', dict(iteration=1, orbit=squeeze_orbit))
    emit(handler, 'run_finished', dict(status='completed', beta_factor=1., metrics=dict(orbit=squeeze_orbit)))
    state = feed.snapshot()
    assert len(state['orbit_history']) == 6 and state['iteration_count'] == 3
    assert state['orbit_history'][-1]['metrics']['orbit'] == state['metrics']['orbit']
    handler.close()


def test_preparation_activity_advances_after_svds(tmp_path,settings):
    path=tmp_path/'progress.jsonl'
    handler=ProgressLog(path,workflow='squeeze',settings=settings,input_file='input.json')
    feed=RunFeed(path)
    for message,expected in [('Preparing correction responses and SVDs.','Preparing responses / SVDs'),
        ('Correction responses and SVDs prepared in 30.0 s.','Preparing orbit for correction')]:
        record=logging.LogRecord('commissioning_correction',logging.INFO,__file__,1,message,(),None)
        handler.handle(record)
        assert feed.snapshot()['stage']==expected
    handler.close()


def test_checks_keep_run_active_and_preserve_correction_result(tmp_path, settings):
    path = tmp_path/'progress.jsonl'
    with closing(ProgressLog(path, workflow='squeeze', settings=settings, input_file='input')) as log:
        feed = RunFeed(path)
        emit(log, 'checks_planned', dict(checks=[dict(check='emittance_damping', title='Cooling'),
                                               dict(check='injection_efficiency', title='Injection')]))
        emit(log, 'run_finished', dict(status='completed', beta_factor=1., metrics=dict(orbit={})))
        state = feed.snapshot()
        assert state['status'] == 'in_progress'
        assert state['correction_status'] == 'completed'
        assert state['checks']['emittance_damping']['status'] == 'pending'
        emit(log, 'checks_started', dict(output_dir='/saved/checks', correction_status='completed'))
        emit(log, 'check_started', dict(check='emittance_damping', title='Cooling', total=500, unit='turns'))
        emit(log, 'check_progress', dict(check='emittance_damping', completed=25,
                                       sample=dict(turn=24, emittance_pm=.48), message='Tracking'))
        state = feed.snapshot()
        assert state['phase'] == 'Post-correction checks'
        assert state['checks']['emittance_damping']['completed'] == 25
        assert state['checks']['emittance_damping']['samples'][0]['emittance_pm'] == .48
        emit(log, 'check_finished', dict(check='emittance_damping', result=dict(status='not_met', shrinkage=.1)))
        emit(log, 'check_started', dict(check='injection_efficiency', title='Injection', total=500, unit='turns'))
        emit(log, 'check_finished', dict(check='injection_efficiency', result=dict(status='completed', efficiency=.84)))
        emit(log, 'checks_finished', dict(status='needs_attention'))
        state = feed.snapshot()
        assert state['status'] == 'checks_need_attention'
        assert state['correction_status'] == 'completed' and state['accepted'] == 1.
        assert state['metrics'] == dict(orbit={})
        assert state['checks']['injection_efficiency']['result']['efficiency'] == .84
        assert state['checks_output'] == '/saved/checks'
        assert state['invalid_lines'] == 0


@pytest.mark.parametrize('correction_status', ['completed', 'polishing_incomplete'])
def test_completed_checks_do_not_hide_incomplete_correction(tmp_path, settings, correction_status):
    path = tmp_path/'progress.jsonl'
    with closing(ProgressLog(path, workflow='squeeze', settings=settings, input_file='input')) as log:
        feed = RunFeed(path)
        emit(log, 'checks_planned', dict(checks=[]))
        emit(log, 'run_finished', dict(status=correction_status, beta_factor=1., metrics={}))
        emit(log, 'checks_started', dict(correction_status=correction_status))
        emit(log, 'checks_finished', dict(status='completed'))
        assert feed.snapshot()['status'] == correction_status


def test_check_scan_gaps_bounded_history_and_restart(tmp_path, settings):
    path = tmp_path/'progress.jsonl'
    with closing(ProgressLog(path, workflow='squeeze', settings=settings, input_file='input')) as log:
        feed = RunFeed(path)
        emit(log, 'checks_planned', dict(checks=[dict(check='momentum_scan', title='Scan')]))
        emit(log, 'check_started', dict(check='momentum_scan', title='Scan', total=31))
        emit(log, 'check_progress', dict(check='momentum_scan', point=dict(delta=.01, qx=np.nan, error='Failed')))
        point = feed.snapshot()['checks']['momentum_scan']['points'][0]
        assert point['qx'] is None and point['error'] == 'Failed'
        for i in range(2005):
            emit(log, 'check_progress', dict(check='momentum_scan', sample=dict(turn=i)))
        assert len(feed.snapshot()['checks']['momentum_scan']['samples']) == 2000
    with closing(ProgressLog(path, workflow='squeeze', settings=settings, input_file='new')):
        state = feed.snapshot()
        assert state['checks'] == {} and state['checks_status'] is None
        assert state['correction_status'] is None


def test_interrupted_checks_mark_pending_checks_not_run(tmp_path, settings):
    path = tmp_path/'progress.jsonl'
    with closing(ProgressLog(path, workflow='squeeze', settings=settings, input_file='input')) as log:
        feed = RunFeed(path)
        emit(log, 'checks_planned', dict(checks=[dict(check='momentum_scan', title='Scan'),
                                               dict(check='injection_efficiency', title='Injection')]))
        emit(log, 'check_started', dict(check='momentum_scan', title='Scan'))
        emit(log, 'check_finished', dict(check='momentum_scan', result=dict(status='interrupted')))
        emit(log, 'checks_finished', dict(status='interrupted'))
        state = feed.snapshot()
        assert state['status'] == 'interrupted'
        assert state['checks']['injection_efficiency']['status'] == 'not_run'


def test_live_ip_report_supplies_targets_and_true_stage_baselines(tmp_path,settings):
    path=tmp_path/'progress.jsonl'
    with closing(ProgressLog(path,workflow='Cached IP cohort',settings=settings,input_file='global.json')) as log:
        emit(log,'ip_planned',dict(stage_names=['waist','coupling_dispersion']))
        directory=tmp_path/'correction';directory.mkdir()
        report=directory/'progress.json'
        report.write_text(json.dumps(dict(input='global.json',settings={'c_minus_tolerance':5e-4},
            before={'max_ip_alpha':.16},history=[
                dict(stage='waist',metrics={'max_ip_alpha':.006}),
                dict(stage='coupling_dispersion',iterations=[{'metrics':{'c_minus':.000327}}])])) )
        feed=RunFeed(path)
        context=feed.snapshot()['ip_context']
        assert context['settings']['c_minus_tolerance']==5e-4
        assert context['stage_before']['waist']=={'max_ip_alpha':.16}
        assert context['stage_before']['coupling_dispersion']=={'max_ip_alpha':.006}
        # Never relabel the first accepted trial as the starting machine.
        assert context['stage_before']['waist']!={'max_ip_alpha':.006}
        started=feed.started
        os.utime(report,(started-10,started-10))
        assert feed.snapshot()['ip_context']=={}
        report.write_text(json.dumps(dict(input='other_machine.json',settings={'c_minus_tolerance':.1})))
        assert feed.snapshot()['ip_context']=={}


def test_ip_report_accepts_new_global_snapshot_in_same_run(tmp_path,settings):
    path=tmp_path/'progress.jsonl'
    with closing(ProgressLog(path,workflow='squeeze',settings=settings,input_file='reference.json')) as log:
        emit(log,'ip_planned',dict(stage_names=['waist']))
        global_input=tmp_path/'global_machine.json.gz';global_input.write_text('test fixture')
        directory=tmp_path/'ip_correction';directory.mkdir()
        (directory/'progress.json').write_text(json.dumps(dict(input=str(global_input),before={'max_ip_alpha':.2})))
        assert RunFeed(path).snapshot()['ip_context']['before']=={'max_ip_alpha':.2}


@pytest.mark.parametrize('target_met,stage_status,expected',[
    (True,'completed','Accepted — no further improvement'),
    (False,'incomplete','IP stage finished: stalled'),
    (True,'failed','IP stage finished: stalled'),
])
def test_accepted_optional_stage_keeps_solver_reason_in_diagnostics(tmp_path,settings,target_met,stage_status,expected):
    path=tmp_path/'progress.jsonl'
    with closing(ProgressLog(path,workflow='Cached IP cohort',settings=settings,input_file='global.json')) as log:
        emit(log,'ip_planned',dict(stage_names=['chromatic_coupling_dispersion']))
        record=logging.LogRecord('corr_ip',logging.INFO,'',0,'IP stage finished: stalled',(),None)
        record.event='ip_progress'
        record.progress=dict(stage='chromatic_coupling_dispersion',status=stage_status,
            message='IP stage finished: stalled',stop_reason='stalled',target_met=target_met,
            accepted_steps=0,acceptance_failures=[] if target_met else ['C− above limit'])
        log.emit(record)
        snapshot=RunFeed(path).snapshot()
        assert snapshot['logs'][-1]['message']==expected
        assert snapshot['logs'][-1]['raw_message']=='IP stage finished: stalled'
        stage=snapshot['ip_stages']['chromatic_coupling_dispersion']
        assert stage['stop_reason']=='stalled'
        assert stage['status']==stage_status
        assert stage['message']==expected


def test_chromatic_optics_does_not_overwrite_ip_and_retention_is_accepted(tmp_path,settings):
    path=tmp_path/'progress.jsonl'
    with closing(ProgressLog(path,workflow='squeeze',settings=settings,input_file='ref')) as log:
        feed=RunFeed(path)
        emit(log,'ip_planned',dict(stage_names=['waist']))
        emit(log,'chromatic_optics_planned',{})
        emit(log,'chromatic_optics_progress',dict(status='cached',message='Loaded cache'))
        emit(log,'ip_finished',dict(status='completed',after={'c_minus':.0002}))
        state=feed.snapshot()
        assert state['status']=='in_progress'
        emit(log,'chromatic_optics_progress',dict(status='correcting',iteration=0,objective=1.,accepted=True))
        emit(log,'chromatic_optics_progress',dict(status='restoring',message='Restore waist'))
        state=feed.snapshot()
        assert state['ip_result']['after']=={'c_minus':.0002}
        assert len(state['chromatic_optics']['history'])==1
        emit(log,'chromatic_optics_finished',dict(status='retained',retained_input=True))
        state=feed.snapshot()
        assert state['status']=='completed'
        assert state['chromatic_optics']['retained_input']


@pytest.mark.parametrize('stage', ['joint_skew', 'chromatic_dy_and_coupling'])
def test_joint_fit_context_and_waist_baseline(tmp_path,settings,stage):
    folder=tmp_path/'ip_correction'
    folder.mkdir()
    path=tmp_path/'progress.jsonl'
    with closing(ProgressLog(path,workflow='squeeze',settings=settings,input_file='global')) as log:
        emit(log,'ip_planned',dict(stage_names=['waist',stage]))
        emit(log,'ip_progress',dict(stage=stage,message='Chromatic Dy and coupling trial',status='correcting',
                                    iteration=0,objective=1.,accepted=True,metrics={'dy_rms_m':.002}))
        waist=dict(off_momentum={'-0.0060':dict(beta_error_rms={'bety':.02})})
        limits=dict(bpm_rdt_limits=[[0,.0028,.0028]])
        (folder/'progress.json').write_text(json.dumps(dict(input='global',joint_fit=limits,
            history=[dict(stage='waist'),dict(stage=stage,before=waist)])))
        if stage == 'joint_skew':
            emit(log, 'normal_optics_finished', dict(status='retained'))
        snap=RunFeed(path).snapshot()
        assert list(snap['ip_stages'])==['waist','chromatic_dy_and_coupling']
        assert snap['ip_stages']['chromatic_dy_and_coupling']['history'][0]['accepted']
        assert snap['ip_context']['stage_before']['chromatic_dy_and_coupling']==waist
        assert snap['ip_context']['joint_fit']==limits
        if stage == 'joint_skew':
            assert snap['chromatic_optics']['status'] == 'retained'


def test_quality_survives_optional_checks_and_distinguishes_failure(tmp_path, settings):
    path = tmp_path/'progress.jsonl'
    feed = RunFeed(path)
    with closing(ProgressLog(path, workflow='squeeze', settings=settings, input_file='input.json')) as log:
        emit(log, 'checks_planned', dict(checks=[]))
        emit(log, 'correction_quality', dict(status='completed', targets_met=False, tracking_ready=True,
            issues=[dict(stage='chromatic_dy_and_coupling', observable='bpm_f1001_rms', delta=.003, value=.00421, limit=.0042)]))
        assert feed.snapshot()['status']=='in_progress'
        emit(log, 'checks_started', dict(correction_status='completed'))
        emit(log, 'checks_finished', dict(status='completed'))
        state = feed.snapshot()
        assert state['status']=='completed_with_warnings'
        assert state['quality']['issues'][0]['value']==.00421
        emit(log, 'correction_quality', dict(status='failed', targets_met=False, tracking_ready=False))
        assert feed.snapshot()['status']=='failed'


@pytest.mark.parametrize('accept', [True, False])
def test_recovery_displays_the_retained_machine(tmp_path, settings, accept):
    path = tmp_path/'progress.jsonl'
    feed = RunFeed(path)
    with closing(ProgressLog(path, workflow='squeeze', settings=settings, input_file='input.json')) as log:
        emit(log, 'ip_finished', dict(status='completed', after={'c_minus': .002}))
        emit(log, 'chromatic_optics_finished', dict(status='retained'))
        emit(log, 'recovery_started')
        assert feed.snapshot()['phase'] == 'Coupling recovery'
        emit(log, 'ip_finished', dict(status='completed', after={'c_minus': .0002}))
        emit(log, 'chromatic_optics_finished', dict(status='completed'))
        emit(log, 'recovery_finished', dict(accepted=accept))
        warnings = [dict(observable='c_minus', value=.002)]
        emit(log, 'correction_quality', dict(status='completed', targets_met=False, tracking_ready=True,
            warnings=warnings, final_warnings=[] if accept else warnings))
        state = feed.snapshot()
        assert state['ip_result']['after']['c_minus'] == (.0002 if accept else .002)
        assert state['chromatic_optics']['status'] == ('completed' if accept else 'retained')
        assert state['status'] == ('completed' if accept else 'completed_with_warnings')


def test_small_misses_are_visible_without_warning_status(tmp_path, settings):
    path = tmp_path/'progress.jsonl'
    feed = RunFeed(path)
    with closing(ProgressLog(path, workflow='squeeze', settings=settings, input_file='input.json')) as log:
        issue = dict(stage='chromatic_dy_and_coupling', observable='max_ip_beta_relative_error',
                     delta=0., value=.0056, limit=.005, warning_limit=.01)
        result = dict(status='completed', targets_met=False, tracking_ready=True, issues=[issue], warnings=[])
        emit(log, 'correction_quality', result)
        state = feed.snapshot()
        assert state['status'] == 'completed'
        assert state['quality']['issues'] == [issue]
        issue['value'] = .011
        emit(log, 'correction_quality', dict(result, warnings=[issue]))
        assert feed.snapshot()['status'] == 'completed_with_warnings'
