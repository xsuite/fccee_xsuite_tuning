"""Small, append-only progress records for the local viewer; no machine reads."""

import json
import logging
import math
import os
from pathlib import Path
import time
import uuid


# Full correction histories remain on the workflow, not in the live feed.
OMIT = {'history', 'stages', 'settings', 'attempts', 'initial', 'polishing', 'correction', 'trials'}


def json_value(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items() if key not in OMIT}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if hasattr(value, 'tolist'):
        return json_value(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class ProgressLog(logging.Handler):
    """Mirror Python logs and compact progress events to a flushed JSONL file."""

    def __init__(self, path, *, workflow, settings, input_file, resume=False):
        super().__init__(level=logging.INFO)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            with self.path.open('rb') as existing:
                header = json.loads(existing.readline())
                existing.seek(-1, os.SEEK_END)
                complete = existing.read(1) == b'\n'
            if (not complete or header.get('event') != 'run_started'
                    or header.get('version') != 1
                    or header['data']['workflow'] != workflow
                    or header['data']['input'] != str(input_file)):
                raise ValueError('Cannot resume an incompatible or incomplete progress log')
            self.run_id = header['run_id']
            self.stream = self.path.open('a', encoding='utf-8')
            self.write(dict(event='run_resumed', time=time.time(), data=dict(pid=os.getpid())))
            return
        self.stream = self.path.open('w', encoding='utf-8')
        self.run_id = uuid.uuid4().hex
        self.write(dict(event='run_started', time=time.time(), data=dict(
            workflow=workflow, pid=os.getpid(), input=str(input_file),
            targets=dict(c_minus=settings.coupling.c_minus_tol,
                orbit_rms=settings.orbit.target_bpm_rms,
                c_minus_polishing=settings.polishing.c_minus_tol,
                dy_rms=settings.coupling.dispersion_rms_tol,
                phase_rms=settings.optics.phase_rms_tol,
                dx_rms=settings.optics.horizontal_dispersion_rms_tol,
                tune=settings.tunes.tune_tol, chromaticity=settings.chromaticity.chromaticity_tol),
            noise=dict(orbit=settings.orbit.noise_std, coupling=settings.coupling.rdt_noise_std,
                       phase=settings.optics.phase_noise_std))))

    def write(self, event):
        event.update(version=1, run_id=self.run_id)
        self.stream.write(json.dumps(json_value(event), allow_nan=False) + '\n')
        self.stream.flush()

    def emit(self, record):
        data = getattr(record, 'progress', {})
        if getattr(record, 'event', '') == 'stage_finished':
            data = dict(stage=record.stage_name, status=data['status'],
                stop_reason=data.get('stop_reason'), target_met=data.get('target_met'),
                gain_trials=[{key: trial[key] for key in
                    ('gain', 'accepted', 'objective_before', 'after', 'noise_margin', 'error')
                    if key in trial} for trial in data.get('trials', [])])
        self.write(dict(event=getattr(record, 'event', 'log'), time=record.created,
            logger=record.name, level=record.levelname, message=record.getMessage(),
            data=data))

    def close(self):
        self.acquire()
        try:
            if hasattr(self, 'stream') and not self.stream.closed:
                self.stream.close()
            super().close()
        finally:
            self.release()


def start_progress_log(path, *, workflow, settings, input_file, resume=False):
    """Start a fresh feed, replacing the previous handler when rerunning in IPython."""
    root = logging.getLogger()
    for handler in root.handlers[:]:
        if isinstance(handler, ProgressLog):
            root.removeHandler(handler)
            handler.close()
    handler = ProgressLog(path, workflow=workflow, settings=settings, input_file=input_file, resume=resume)
    root.addHandler(handler)
    root.setLevel(min(root.level, logging.INFO))
    return handler
