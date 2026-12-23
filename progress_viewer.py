"""Serve the local, read-only commissioning viewer using only the standard library."""

import argparse
from collections import deque
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent


def stage_name(name):
    """Read historical progress records using the current stage names."""
    return {'joint_skew': 'chromatic_dy_and_coupling', 'normal_optics': 'chromatic_optics'}.get(name, name)


class RunFeed:
    """Follow complete JSONL records; retain bounded chart and log histories."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.identity = None
        self.position = 0
        self.reset()

    def reset(self):
        self.run_id = None
        self.metadata = {}
        self.status = 'waiting'
        self.phase = 'Waiting for simulation'
        self.stage = None
        self.stage_results = {}
        self.started = self.updated = None
        self.accepted = self.initial = None
        self.trial = None
        self.metrics = self.accepted_metrics = None
        self.metrics_attempt = None
        self.c_minus_tol = None
        self.accepted_count = self.rejected_count = self.iteration_count = 0
        self.invalid_lines = 0
        self.attempts = deque(maxlen=500)
        self.iterations = deque(maxlen=2000)
        self.orbit_history = deque(maxlen=2000)
        self.logs = deque(maxlen=300)
        self.correction_status = None
        self.quality = None
        self.checks_status = None
        self.checks_output = None
        self.checks = {}
        self.ip_status = None
        self.ip_stages = {}
        self.ip_result = None
        self.chromatic_optics = None
        self.before_recovery = None
        self.use_recovery = False

    def apply(self, record):
        if record['run_id'] != self.run_id:
            self.reset()
            self.run_id = record['run_id']
        event, data, timestamp = record['event'], record.get('data', {}), record['time']
        if event.startswith('normal_optics_'):
            event = event.replace('normal_optics_', 'chromatic_optics_', 1)
        if 'stage' in data:
            data['stage'] = stage_name(data['stage'])
        for field in ('issues', 'warnings', 'final_issues', 'final_warnings'):
            for issue in data.get(field, ()):
                if 'stage' in issue:
                    issue['stage'] = stage_name(issue['stage'])
        self.updated = timestamp
        display_message = record.get('message')
        if (event == 'ip_progress' and data.get('stage') == 'chromatic_coupling_dispersion'
                and data.get('status') == 'completed' and data.get('target_met') is True
                and not data.get('acceptance_failures')
                and data.get('stop_reason') in ('stalled', 'solver_failed', 'iteration_limit', 'small_improvement')):
            display_message = ('Accepted — no further improvement' if data.get('accepted_steps') == 0
                               else 'Accepted — improvement retained')
            data = dict(data, message=display_message)
        if record.get('message'):
            self.logs.append(dict(time=timestamp, level=record.get('level', 'INFO'),
                                  logger=record.get('logger', ''), message=display_message,
                                  raw_message=record['message']))
        if event == 'run_started':
            self.metadata = data
            self.started = timestamp
            self.status, self.phase = 'in_progress', 'Loading machine'
        elif event == 'workflow_started':
            self.initial = data['value']
            self.phase, self.stage = 'Initial correction', None
        elif event == 'trial_started':
            self.stage_results = {}
            if self.accepted is None:
                self.accepted = data.get('from_fraction', data.get('from_factor'))
            self.trial = dict(data, started=timestamp, status='in_progress')
            self.phase = 'Error ramp' if self.metadata['workflow'] == 'error_ramp' else 'Beta squeeze'
            self.stage = None
        elif event == 'trial_finished':
            trial = dict(self.trial or {}, **data)
            trial['status'] = 'accepted' if data['accepted'] else 'rejected'
            self.attempts.append(trial)
            if data['accepted']:
                self.accepted = data.get('to_fraction', data.get('to_factor'))
                self.accepted_metrics = self.metrics
                self.accepted_count += 1
            else:
                self.rejected_count += 1
            self.trial = None
            self.stage = None
        elif event == 'polishing_started':
            self.stage_results = {}
            self.phase, self.stage = 'Final polishing', None
            self.c_minus_tol = self.metadata['targets']['c_minus_polishing']
        elif event == 'stage_started':
            self.stage = data['stage']
        elif event == 'stage_finished':
            self.stage_results[data['stage']] = data
        elif event == 'orbit_progress':
            self.orbit_history.append(dict(time=timestamp, metrics=data))
        elif event == 'iteration':
            self.metrics = data
            if 'orbit' in data:
                self.orbit_history.append(dict(time=timestamp, metrics=data))
            self.metrics_attempt = self.trial['index'] if self.trial else None
            self.c_minus_tol = data.get('c_minus_tol', self.c_minus_tol)
            self.iteration_count += 1
            self.iterations.append(dict(time=timestamp, sample=self.iteration_count,
                attempt=self.metrics_attempt, phase=self.phase, metrics=data))
        elif event == 'correction_finished':
            if (self.phase == 'Initial correction' and data.get('all_targets_met')
                    and data['status'] not in ('failed', 'not_ready', 'interrupted')):
                self.accepted = self.initial
                self.accepted_metrics = self.metrics
            self.stage = 'Correction: ' + data['status'].replace('_', ' ')
        elif event == 'run_finished':
            self.correction_status = data['status']
            pending_ip = self.ip_status == 'planned' and data['status'] == 'completed'
            self.status = 'in_progress' if pending_ip or self.checks_status == 'planned' else data['status']
            self.phase, self.stage = ('Preparing IP correction' if pending_ip else 'Preparing post-correction checks' if self.checks_status == 'planned'
                                      else 'Finished'), None
            self.metrics = data['metrics']
            if 'orbit' in self.metrics:
                self.orbit_history.append(dict(time=timestamp, metrics=self.metrics))
            self.accepted = data.get('error_fraction', data.get('beta_factor'))
        elif event == 'correction_quality':
            self.quality = data
            status = data['status']
            if status == 'completed' and data.get('final_warnings', data.get('warnings', not data['targets_met'])):
                status = 'completed_with_warnings'
            self.correction_status = status
            checking = data['tracking_ready'] and self.checks_status == 'planned'
            self.status = 'in_progress' if checking else status
            self.phase = 'Preparing post-correction checks' if checking else 'Finished'
            self.stage = None
        elif event == 'run_failed':
            self.status, self.stage = 'failed', None
            for check in self.checks.values():
                if check['status'] == 'pending':
                    check['status'] = 'not_run'
        elif event == 'run_resumed':
            self.quality = None
            self.metadata['pid'] = data['pid']
            self.status, self.phase, self.stage = 'in_progress', 'Resuming correction', None
        elif event == 'recovery_started':
            self.before_recovery = (self.ip_status, self.ip_stages, self.ip_result, self.chromatic_optics)
            self.use_recovery = True
            self.status, self.phase, self.stage = 'in_progress', 'Coupling recovery', None
            self.ip_status, self.ip_stages, self.ip_result = 'in_progress', {}, None
            if self.chromatic_optics:
                self.chromatic_optics = dict(status='planned', history=[])
        elif event == 'recovery_finished':
            self.use_recovery = data['accepted']
            if not self.use_recovery and self.before_recovery:
                self.ip_status, self.ip_stages, self.ip_result, self.chromatic_optics = self.before_recovery
            self.before_recovery = None
            self.status, self.phase, self.stage = 'in_progress', 'Exporting machine', None
        elif event == 'ip_planned':
            self.ip_status = 'planned'
            self.ip_result = None
            names = data.get('stage_names', data.get('stages', []))
            self.ip_stages = {stage_name(name): dict(status='pending') for name in names}
        elif event == 'ip_progress':
            self.ip_status = 'in_progress'
            self.status, self.phase = 'in_progress', 'IP correction'
            name = data['stage']
            stage = self.ip_stages.setdefault(name, {})
            stage.update(data)
            if 'iteration' in data:
                stage.setdefault('history', []).append(dict(iteration=data['iteration'],
                    objective=data['objective'], accepted=data.get('accepted'),
                    metrics=data.get('metrics'), response_source=data.get('response_source'),
                    fit_method=data.get('fit_method', 'standard')))
                stage['history'] = stage['history'][-200:]
            self.stage = name.replace('_', ' ') + ': ' + data['message']
        elif event == 'ip_finished':
            self.ip_status = data['status']
            self.ip_result = data
            pending_normal = self.chromatic_optics and self.chromatic_optics.get('status') in ('planned','cached')
            self.status = ('in_progress' if self.checks_status == 'planned' or pending_normal else 'completed') if data['status'] == 'completed' else data['status'] if data['status'] == 'incomplete' else 'failed'
            self.phase = 'Preparing chromatic optics' if pending_normal and self.status == 'in_progress' else 'Preparing post-correction checks' if self.status == 'in_progress' else 'Finished'
            self.stage = None
        elif event == 'chromatic_optics_planned':
            self.chromatic_optics = dict(status='planned',history=[])
        elif event in ('chromatic_optics_progress','chromatic_optics_finished'):
            if self.chromatic_optics is None:self.chromatic_optics = dict(history=[])
            self.chromatic_optics.update(data)
            if event == 'chromatic_optics_progress' and 'iteration' in data:
                self.chromatic_optics['history'].append({k:data.get(k) for k in
                    ('iteration','objective','accepted','metrics','accepted_steps')})
                self.chromatic_optics['history'] = self.chromatic_optics['history'][-200:]
            if event == 'chromatic_optics_progress':
                self.status,self.phase,self.stage = 'in_progress','Chromatic optics',data.get('message')
            else:
                self.stage=None
                accepted=data.get('status') in ('completed','retained')
                if accepted:
                    self.status='in_progress' if self.checks_status=='planned' else 'completed'
                elif data.get('status')!='not_run':self.status='failed'
                self.phase='Preparing post-correction checks' if accepted and self.checks_status=='planned' else 'Finished'
        elif event == 'checks_planned':
            self.checks_status = 'planned'
            self.checks = {item['check']: dict(item, status='pending', completed=0,
                points=[], samples=[]) for item in data['checks']}
        elif event == 'checks_started':
            self.checks_status = 'in_progress'
            self.checks_output = data.get('output_dir')
            if self.quality is None:
                self.correction_status = data.get('correction_status', self.correction_status)
            self.status, self.phase, self.stage = 'in_progress', 'Post-correction checks', 'Preparing analysis'
        elif event == 'check_started':
            key = data['check']
            self.checks[key] = dict(data, status='in_progress', completed=0,
                                    started=timestamp, points=[], samples=[])
            self.stage = data['title']
        elif event == 'check_progress':
            check = self.checks[data['check']]
            check.update({key: value for key, value in data.items() if key not in ('point', 'sample')})
            check['updated'] = timestamp
            for field, collection in [('point', 'points'), ('sample', 'samples')]:
                if field in data:
                    check[collection].append(data[field])
                    check[collection] = check[collection][-2000:]
            self.stage = check.get('title', data['check']) + ': ' + data.get('message', '')
        elif event == 'check_finished':
            check = self.checks[data['check']]
            check.update(status=data['result']['status'], result=data['result'], finished=timestamp)
            check['message'] = data['result'].get('message', '')
        elif event == 'checks_finished':
            self.checks_status = data['status']
            self.phase, self.stage = 'Finished', None
            if data['status'] == 'interrupted':
                self.status = 'interrupted'
                for check in self.checks.values():
                    if check['status'] == 'pending':
                        check['status'] = 'not_run'
            elif data['status'] != 'completed':
                self.status = 'checks_need_attention'
            else:
                self.status = self.correction_status or 'completed'
        elif event == 'log':
            message = record.get('message', '')
            if message.startswith('Preparing machine with error seed'):
                self.phase, self.stage = 'Machine preparation', 'Loading lattice'
            elif message.startswith('Installing errors'):
                self.stage = 'Installing errors'
            elif message.startswith('Installing correction knobs'):
                self.stage = 'Installing correction knobs'
            elif message.startswith('Machine prepared at'):
                self.stage = 'Preparing initial optics'
            elif message.startswith('Preparing correction responses'):
                self.stage = 'Preparing responses / SVDs'
            elif message.startswith('Loading saved correction responses'):
                self.stage = 'Loading responses / SVDs'
            elif message.startswith('Correction responses and SVDs prepared'):
                self.stage = 'Preparing orbit for correction'
            elif message.startswith('Cleaning the initial orbit'):
                self.stage = 'Initial orbit cleanup'
            elif message.startswith('Threading to'):
                self.phase, self.stage = 'Threading', message
            elif message.startswith('Turn boundary:'):
                self.phase, self.stage = 'Turn boundary', None
            elif message.startswith('Finding full optics'):
                self.stage = 'Finding stable optics'

    def ip_context(self):
        """Read published IP targets/baselines, including for already-running jobs.

        No lattice work: this is the small atomic report written by correction.
        Reject reports from a previous run or a different input machine.
        """
        if not self.ip_status or self.started is None:
            return {}
        directories = ('recovery/ip_correction',) if self.use_recovery else ('correction', 'ip_correction')
        for directory in directories:
            path = self.path.parent / directory / 'progress.json'
            try:
                if path.stat().st_mtime < self.started:
                    continue
                report = json.loads(path.read_text())
                same_input = report.get('input') == self.metadata.get('input')
                local_input = self.path.parent / ('recovery/initial_skew/after_joint_skew.json.gz'
                                                   if self.use_recovery else 'global_machine.json.gz')
                if not same_input:
                    same_input = (Path(report.get('input', '')).resolve() == local_input.resolve()
                                  and local_input.stat().st_mtime >= self.started)
                if not same_input:
                    continue
                before = report.get('before')
                previous = before
                baselines = {}
                for row in report.get('history', []):
                    baselines[stage_name(row['stage'])] = row.get('before', previous)
                    iterations = row.get('iterations', [])
                    previous = row.get('metrics') or (iterations[-1].get('metrics') if iterations else None) or previous
                context = dict(before=before, settings=report.get('settings', {}), stage_before=baselines)
                if 'joint_fit' in report:
                    context['joint_fit'] = report['joint_fit']
                return context
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return {}

    def snapshot(self):
        with self.lock:
            try:
                stat = self.path.stat()
            except FileNotFoundError:
                self.reset()
                self.position, self.identity = 0, None
                return dict(available=False, path=str(self.path), status='waiting')
            identity = (stat.st_dev, stat.st_ino)
            # The header identifies a new run even if truncation/refill reused the inode.
            with self.path.open('rb') as stream:
                header = stream.readline()
                identity += (header,)
                if identity != self.identity or stat.st_size < self.position:
                    self.reset()
                    self.position, self.identity = 0, identity
                stream.seek(self.position)
                # Bound each refresh, allowing later polls to catch up on large feeds.
                limit = self.position + 4*1024*1024
                while stream.tell() < limit:
                    before = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith(b'\n'):
                        stream.seek(before)
                        break
                    try:
                        record = json.loads(line)
                        if record.get('version') != 1:
                            raise ValueError('Unsupported progress version')
                        self.apply(record)
                    except (ValueError, KeyError, TypeError):
                        self.invalid_lines += 1
                    self.position = stream.tell()
            pid = self.metadata.get('pid')
            process_present = None
            if pid:
                try:
                    os.kill(pid, 0)
                    process_present = True
                except ProcessLookupError:
                    process_present = False
                except PermissionError:
                    pass
            return dict(available=bool(self.run_id), path=str(self.path), run_id=self.run_id,
                metadata=self.metadata, status=self.status, phase=self.phase, stage=self.stage,
                started=self.started, updated=self.updated, server_time=time.time(),
                process_present=process_present, initial=self.initial, accepted=self.accepted,
                trial=self.trial, metrics=self.metrics, metrics_attempt=self.metrics_attempt,
                accepted_metrics=self.accepted_metrics, stage_results=self.stage_results, c_minus_tol=self.c_minus_tol,
                accepted_count=self.accepted_count, rejected_count=self.rejected_count,
                iteration_count=self.iteration_count, invalid_lines=self.invalid_lines,
                attempts=list(self.attempts), iterations=list(self.iterations),
                orbit_history=list(self.orbit_history), logs=list(self.logs),
                correction_status=self.correction_status, quality=self.quality, checks_status=self.checks_status,
                checks_output=self.checks_output, checks=self.checks,
                ip_status=self.ip_status, ip_stages=self.ip_stages, ip_result=self.ip_result,
                ip_context=self.ip_context(),chromatic_optics=self.chromatic_optics)


def make_handler(feeds):
    @lru_cache(maxsize=16)
    def folder_feed(folder):
        return RunFeed(folder / 'progress.jsonl')

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == '/api/runs':
                return self.send_json([dict(id=key, path=str(feed.path)) for key, feed in feeds.items()])
            if url.path == '/api/progress':
                query = parse_qs(url.query)
                try:
                    if 'folder' in query:
                        folder = Path(query['folder'][0]).expanduser()
                        if not folder.is_absolute():
                            folder = ROOT / folder
                        feed = folder_feed(folder.resolve())
                    else:
                        key = query.get('run', [next(iter(feeds))])[0]
                        if key not in feeds:
                            return self.send_error(404)
                        feed = feeds[key]
                    return self.send_json(feed.snapshot())
                except (OSError, ValueError) as error:
                    return self.send_json(dict(error=str(error)), status=400)
            files = {'/': 'index.html', '/viewer.js': 'viewer.js', '/viewer.css': 'viewer.css'}
            if url.path not in files:
                return self.send_error(404)
            path = ROOT / 'viewer' / files[url.path]
            content_type = {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css'}[path.suffix]
            self.send_data(path.read_bytes(), content_type)

        def send_json(self, data, status=200):
            self.send_data(json.dumps(data, allow_nan=False).encode(), 'application/json', status)

        def send_data(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type + '; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self'; script-src 'self'")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', type=Path, help='Follow a different progress.jsonl file')
    parser.add_argument('--run', action='append', default=[], metavar='NAME=FILE',
                        help='Add a named progress log; repeat for concurrent runs')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    feeds = {
        'error_ramp': RunFeed(ROOT / 'experiments/error_ramp/progress.jsonl'),
        'squeeze': RunFeed(ROOT / 'experiments/commissioning/progress.jsonl')}
    if args.file:
        feeds['custom'] = RunFeed(args.file.resolve())
    for run in args.run:
        name, separator, path = run.partition('=')
        if not separator or not name or not path or name in feeds:
            parser.error('--run requires a unique NAME=FILE')
        feeds[name] = RunFeed(Path(path).resolve())
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(feeds))
    suffix = '/?run=custom' if args.file else '/'
    print(f'Progress viewer: http://127.0.0.1:{server.server_port}{suffix}', flush=True)
    print('Read-only; Ctrl+C stops the viewer, not the simulation.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
