"""JSON reports and append-only progress records for the local viewer."""

import json
import logging
import math
import os
from pathlib import Path
import time
import uuid


# Full correction histories remain on the workflow, not in the live feed.
OMIT = {'history', 'stages', 'settings', 'attempts', 'initial', 'polishing', 'correction', 'trials'}


def report_json(value, *, compact=False):
    """Keep full diagnostics on disk and omit large histories from the live feed."""
    if isinstance(value, dict):
        if compact:
            return {str(k): report_json(v, compact=True) for k, v in value.items() if k not in OMIT}
        return {k: report_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [report_json(item, compact=compact) for item in value]
    if hasattr(value, 'tolist'):
        return report_json(value.tolist(), compact=compact)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_json(path, value):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class ProgressLog(logging.Handler):
    """Mirror Python logs and compact progress events to a flushed JSONL file."""

    def __init__(self, path, *, workflow, settings, input_file):
        super().__init__(level=logging.INFO)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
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
        self.stream.write(json.dumps(report_json(event, compact=True), allow_nan=False) + '\n')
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


def start_progress_log(path, *, workflow, settings, input_file):
    """Start a fresh feed, replacing the previous handler when rerunning in IPython."""
    root = logging.getLogger()
    for handler in root.handlers[:]:
        if isinstance(handler, ProgressLog):
            root.removeHandler(handler)
            handler.close()
    handler = ProgressLog(path, workflow=workflow, settings=settings, input_file=input_file)
    root.addHandler(handler)
    root.setLevel(min(root.level, logging.INFO))
    return handler
