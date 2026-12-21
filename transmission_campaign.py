"""Bounded local campaign: one correction and up to three transmission jobs."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time
from urllib.parse import quote

from campaign_worker import write_json

TERMINAL = {'completed', 'failed', 'interrupted'}
SCHEMES = ('hybrid', 'off_momentum', 'betatron')


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def launch_capacity(jobs, limit=3):
    active = [job for job in jobs if job['status'] in ('starting', 'running')]
    return dict(correction=max(0, 1-sum(job['kind']=='correction' for job in active)),
                tracking=max(0, limit-sum(job['kind']=='tracking' for job in active)))


class Campaign:
    def __init__(self, root, directory, base_configuration, first_seed, *,
                 tracking_slots=3, prepare_ahead=1):
        self.root, self.directory = Path(root).resolve(), Path(directory).resolve()
        self.base_configuration = Path(base_configuration).resolve()
        self.base = read_json(self.base_configuration)['settings']
        self.first_seed = first_seed
        self.tracking_slots, self.prepare_ahead = tracking_slots, prepare_ahead
        self.directory.mkdir(parents=True, exist_ok=True)
        self.children = {}

    def jobs(self):
        rows = []
        for config_path in sorted((self.directory/'jobs').glob('*/config.json')):
            config = read_json(config_path)
            state_path = config_path.with_name('state.json')
            state = read_json(state_path, dict(status='queued'))
            child = self.children.get(str(config_path))
            exit_code = child.poll() if child is not None else None
            if state['status'] in ('starting','running') and (
                    exit_code is not None or not alive(state.get('pid'))):
                state.update(status='failed', error=f'Worker exited without a result (code {exit_code})',
                             updated=time.time())
                write_json(state_path, state)
            rows.append(dict(config, **{k:v for k,v in state.items() if k not in config},
                             config_path=str(config_path)))
        # Already-running or completed jobs launched before the scheduler.
        for external in read_json(self.directory/'external_jobs.json', []):
            output = Path(external['output_dir'])
            summary = read_json(output/'bb_on/summary.json', {})
            outer = read_json(output/'summary.json', {})
            status = outer.get('status')
            if status == 'complete': status = 'completed'
            elif status not in ('failed','interrupted'): status = 'running' if alive(external.get('pid')) else 'failed'
            rows.append(dict(external, status=status, external=True,
                             tracked_turns=summary.get('tracked_turns', 0),
                             surviving_particles=summary.get('surviving_particles')))
        return rows

    def register(self, job):
        suffix = job.get('scheme', 'correction')
        folder = self.directory/'jobs'/f"seed_{job['seed']}_{suffix}"
        if folder.exists():
            return
        folder.mkdir(parents=True)
        write_json(folder/'state.json', dict(status='queued', created=time.time()))
        write_json(folder/'config.json', job)

    def launch(self, job):
        config_path = Path(job['config_path'])
        env = dict(os.environ, MPLCONFIGDIR='/tmp/fccee-matplotlib',
                   OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                   OMP_NUM_THREADS=str(self.base['threads'] if job['kind']=='tracking' else 1))
        env.setdefault('CC', str(Path(sys.executable).parent/'clang'))
        command = [sys.executable, '-u', '-c',
                   'import sys; from campaign_worker import run_job; run_job(sys.argv[1])', str(config_path)]
        with (config_path.parent/'run.log').open('ab') as log:
            child = subprocess.Popen(command, cwd=self.root, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        self.children[str(config_path)] = child
        # The child publishes its own running/final record. Do not overwrite it.
        state_path = config_path.with_name('state.json')
        if read_json(state_path, {}).get('status') == 'queued':
            write_json(state_path, dict(status='starting',pid=child.pid,started=time.time()))
        print(f"Started {job['kind']} seed {job['seed']} {job.get('scheme','')} PID {child.pid}", flush=True)

    def queue_tracking(self, rows):
        for correction in rows:
            if correction['kind']!='correction' or correction['status']!='completed':
                continue
            # Historical jobs predate the explicit tracking readiness flag.
            if not correction.get('tracking_ready', True):
                continue
            seed = correction['seed']
            for scheme in SCHEMES:
                if any(row['kind']=='tracking' and row['seed']==seed and row.get('scheme')==scheme for row in rows):
                    continue
                settings = dict(self.base)
                settings.update(machine=str(Path(correction['output_dir'])/'final_machine.json.gz'),
                    output_dir=str(self.root/'experiments'/f'transmission_{seed}_{scheme}_n050'),
                    scheme=scheme, start='inj_kick1.1.p' if scheme=='betatron' else self.base['start'],
                    resume=False, label=f'Seed {seed}, minimal correction, 50% intensity, {scheme}')
                self.register(dict(kind='tracking', seed=seed, scheme=scheme,
                                   output_dir=settings['output_dir'], settings=settings))

    def queue_correction(self, rows):
        corrections = [row for row in rows if row['kind']=='correction']
        if any(row['status'] not in TERMINAL for row in corrections):
            return
        tracking = [row for row in rows if row['kind']=='tracking' and row['status'] not in TERMINAL]
        active_seeds = {row['seed'] for row in tracking if row['status'] in ('starting','running')}
        waiting_seeds = {row['seed'] for row in tracking} - active_seeds
        if len(waiting_seeds) >= max(1,self.prepare_ahead):
            return
        seed = max([self.first_seed-1]+[row['seed'] for row in corrections])+1
        while (self.root/'experiments'/f'commissioning_{seed}').exists():
            seed += 1
        self.register(dict(kind='correction', seed=seed,
            reference_dir=str(self.root/'experiments/minimal_reference'),
            output_dir=str(self.root/'experiments'/f'commissioning_{seed}')))

    def snapshot(self, rows, status):
        records = []
        lines = ['# Transmission campaign', '',
            '50% intensity · 50 particles · 6000 turns · quantum SR + beamstrahlung · BB at four IPs.',
            'Clearance: 4σ circulating + 2.5σ injected + 2.8 mm; zero injected D/D′.', '',
            f'Scheduler: **{status}**. Maximum one correction + {self.tracking_slots} tracking jobs.', '',
            '| Seed | Scheme | Δδ [%] | Betatron σ | Turns | Survival / live plot | Status |',
            '| --- | --- | ---: | ---: | ---: | --- | --- |']
        for row in sorted(rows,key=lambda r:(r['seed'],SCHEMES.index(r['scheme']) if r.get('scheme') in SCHEMES else -1)):
            if row['kind']=='correction':
                continue
            output=Path(row['output_dir'])
            summary=read_json(output/'bb_on/summary.json', {})
            geometry=read_json(output/'launch_geometry.json', {})
            count=summary.get('surviving_particles')
            total=summary.get('num_particles',self.base['num_particles'])
            turns=summary.get('tracked_turns',0)
            plot=output/'bb_on/ip_centroids_and_sizes_sigmas.png'
            text=f'{count}/{total} ({100*count/total:.0f}%)' if count is not None else 'Preparing'
            if plot.exists():text=f'[{text}]({plot})'
            delta=geometry.get('energy_offset');amplitude=geometry.get('betatron_sigmas')
            ds=f'{100*delta:+.5f}' if delta is not None else '—'
            bs=f'{amplitude:.3f}' if amplitude is not None else '—'
            lines.append(f"| {row['seed']} | {row['scheme']} | {ds} | {bs} | {turns} | {text} | {row['status']} |")
            records.append(dict(row,tracked_turns=turns,surviving_particles=count,
                                num_particles=total,geometry=geometry,plot=str(plot) if plot.exists() else None))
        lines.extend(['','## Corrections',''])
        for row in sorted((r for r in rows if r['kind']=='correction'),key=lambda r:r['seed']):
            link='http://localhost:8767/?folder='+quote(row['output_dir'],safe='')
            label = row.get('correction_status', row['status'])
            if row.get('tracking_ready') and row.get('warnings', row.get('targets_met') is False):
                label = 'completed with warnings'
            lines.append(f"- Seed {row['seed']}: **{label}** — [correction viewer]({link})")
        lines.extend(['','Create `STOP` in this campaign folder to stop launching jobs; active jobs finish.',''])
        path=self.directory/'status.md';temporary=path.with_suffix('.tmp')
        temporary.write_text('\n'.join(lines));temporary.replace(path)
        write_json(self.directory/'status.json',dict(status=status,updated=time.time(),pid=os.getpid(),
            source_configuration=str(self.base_configuration),corrections=[r for r in rows if r['kind']=='correction'],tracking=records))

    def run(self, poll_seconds=15):
        with (self.directory/'scheduler.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            print('Campaign started; STOP file drains active jobs.',flush=True)
            while True:
                rows=self.jobs()
                failed=[row for row in rows if row['status'] in ('failed','interrupted')]
                # A failed job deserves inspection, not an endless stream of new seeds.
                stop=(self.directory/'STOP').exists()
                status='draining' if stop else 'needs_attention' if failed else 'running'
                if not stop and not failed:
                    self.queue_tracking(rows)
                    rows=self.jobs()
                    self.queue_correction(rows)
                    rows=self.jobs()
                    capacity=launch_capacity(rows,self.tracking_slots)
                    for job in sorted(rows,key=lambda r:(r['seed'],SCHEMES.index(r['scheme']) if r.get('scheme') in SCHEMES else -1)):
                        if job['status']=='queued' and capacity[job['kind']]>0:
                            self.launch(job);capacity[job['kind']]-=1
                rows=self.jobs()
                self.snapshot(rows,status)
                if stop and not any(row['status'] in ('starting','running') for row in rows):
                    self.snapshot(rows,'stopped');return
                time.sleep(poll_seconds)
