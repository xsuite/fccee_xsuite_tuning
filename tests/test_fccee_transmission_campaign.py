"""Campaign admission limits and fixed physics between seeds/schemes."""
import json
from pathlib import Path

from campaign_worker import write_json
from transmission_campaign import Campaign, launch_capacity


def campaign(tmp_path):
    baseline=tmp_path/'baseline.json'
    settings=dict(start='septum.p',threads=4,num_particles=50,turns=6000,
                  clearance=[4.,2.5,.0028],strong={'population':1.069006e11},
                  bunch={'bunch_seed':1131977})
    write_json(baseline,dict(settings=settings))
    return Campaign(tmp_path,tmp_path/'campaign',baseline,132602),settings


def test_capacity_counts_adopted_jobs_and_never_exceeds_limits():
    jobs=[dict(kind='correction',status='running'),
          dict(kind='tracking',status='running',external=True),
          dict(kind='tracking',status='starting'),
          dict(kind='tracking',status='queued'),
          dict(kind='tracking',status='completed')]
    assert launch_capacity(jobs)==dict(correction=0,tracking=1)
    jobs.append(dict(kind='tracking',status='running'))
    assert launch_capacity(jobs)==dict(correction=0,tracking=0)


def test_three_schemes_keep_physics_and_use_service_straight_for_betatron(tmp_path):
    c,settings=campaign(tmp_path)
    correction=dict(kind='correction',seed=132601,status='completed',
                    output_dir=str(tmp_path/'experiments/commissioning_132601'))
    c.queue_tracking([correction])
    jobs=c.jobs()
    assert len(jobs)==3
    for job in jobs:
        s=job['settings']
        for key in ['strong','bunch','clearance','turns','num_particles']:
            assert s[key]==settings[key]
        assert s['start']==('inj_kick1.1.p' if job['scheme']=='betatron' else 'septum.p')
        assert s['machine']==str(Path(correction['output_dir'])/'final_machine.json.gz')
    c.queue_tracking([correction]+jobs)
    assert len(c.jobs())==3


def test_prepare_ahead_is_bounded_and_does_not_overwrite_seed(tmp_path):
    c,_=campaign(tmp_path)
    rows=[dict(kind='tracking',seed=132601,status='running'),
          dict(kind='tracking',seed=132602,status='queued')]
    c.queue_correction(rows)
    assert not c.jobs()
    (tmp_path/'experiments/commissioning_132602').mkdir(parents=True)
    c.queue_correction(rows[:1])
    jobs=c.jobs()
    assert len(jobs)==1 and jobs[0]['seed']==132603
    c.queue_correction(rows+jobs)
    assert len(c.jobs())==1


def test_admission_uses_tracking_readiness_independently_of_targets(tmp_path):
    c,_=campaign(tmp_path)
    row=dict(kind='correction',status='completed',output_dir=str(tmp_path),targets_met=False)
    c.queue_tracking([dict(row,seed=1,tracking_ready=True),dict(row,seed=2,tracking_ready=False)])
    assert [job['seed'] for job in c.jobs()]==[1,1,1]


def test_campaign_labels_only_warning_level_misses(tmp_path):
    c,_=campaign(tmp_path)
    row=dict(kind='correction',status='completed',output_dir=str(tmp_path),targets_met=False,
             tracking_ready=True, issues=[dict(stage='chromatic_dy_and_coupling')])
    c.snapshot([dict(row,seed=1,warnings=[]),dict(row,seed=2,warnings=row['issues'])], 'running')
    summary=(c.directory/'status.md').read_text()
    assert 'Seed 1: **completed**' in summary
    assert 'Seed 2: **completed with warnings**' in summary


def test_worker_exports_warning_and_requests_joint_101(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from campaign_worker import run_job
    import commissioning_run
    def run(config):
        assert config.run_ip_correction and config.run_chromatic_optics and not config.run_checks
        config.output_dir.mkdir()
        (config.output_dir/'final_machine.json.gz').write_bytes(b'joint')
        return SimpleNamespace(report=dict(status='polishing_incomplete'),
            ip_report=dict(status='completed',after={}), chromatic_optics_report=dict(status='retained'),
            quality=dict(tracking_ready=True,targets_met=False,issues=[dict(stage='chromatic_dy_and_coupling')]))
    monkeypatch.setattr(commissioning_run,'run_commissioning',run)
    path=tmp_path/'config.json'
    write_json(path,dict(kind='correction',seed=1,reference_dir=str(tmp_path),
                         output_dir=str(tmp_path/'out')))
    run_job(path)
    state=json.loads((tmp_path/'state.json').read_text())
    assert state['status']=='completed' and state['tracking_ready']
    assert not state['targets_met'] and state['issues']==[dict(stage='chromatic_dy_and_coupling')]
