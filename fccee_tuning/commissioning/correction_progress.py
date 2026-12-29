"""Progress files and viewer events for corrections at the interaction points."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import logging
from time import perf_counter

from fccee_tuning.commissioning.correction_quality import warning_issues
from fccee_tuning.progress_log import report_json, save_json


IP_STAGES = ['waist', 'chromatic_dy_and_coupling']
ip_logger = logging.getLogger('corr_ip')
optics_logger = logging.getLogger('corr_chromatic_optics')


def ip_event(stage, status, message, **data):
    progress = dict(stage=stage, status=status, message=message, **data)
    ip_logger.info(message, extra={'event': 'ip_progress', 'progress': progress})


def plan_ip_correction():
    ip_logger.info('IP correction planned', extra={
        'event': 'ip_planned', 'progress': dict(stage_names=IP_STAGES)})


def optics_event(status, message, **data):
    progress = dict(status=status, message=message, **data)
    optics_logger.info(message, extra={'event': 'chromatic_optics_progress', 'progress': progress})


def plan_chromatic_optics():
    optics_logger.info('Optional chromatic optics planned', extra={
        'event': 'chromatic_optics_planned', 'progress': {}})


def _skew_message(issue):
    name, d = issue['observable'], issue['delta']
    if name == 'orbit_rms_m':
        return f"Reloaded orbit RMS exceeds {issue['limit'] * 1e9:g} nm"
    if name == 'tune_error':
        return f"Reloaded tune error exceeds {issue['limit']:g}"
    if name in ('bpm_f1001_rms', 'bpm_f1010_rms'):
        prefix = f'off_{d:+.4f}_' if d else ''
        return 'BPM RDT=' + prefix + name.removesuffix('_rms')
    if name == 'dy_rms_m':
        return 'On-momentum BPM Dy'
    if d:
        label = 'C-' if name == 'c_minus' else name.removesuffix('_rms').replace('_', ' ')
        return f'Off-momentum {label} {d:+.4f}'
    return f"{name}={issue['value']:.6g} exceeds {issue['limit']:.6g}"


def optics_failure_message(issue):
    """Human-readable diagnostics for a rejected step, input or checkpoint."""
    name, d = issue['observable'], issue['delta']
    labels = {
        'tune_change': 'On-momentum tune change',
        'beta_change_rms': 'On-momentum beta RMS change',
        'dx_change_rms_m': 'On-momentum Dx change',
        'phase_change_rms': 'On-momentum phase change',
        'orbit_change_rms_m': 'On-momentum orbit change',
        'inner_tune_error': 'Inner tune tolerance',
        'inner_orbit_rms_m': 'Inner orbit tolerance',
        'mode_tune_change': f'Inconsistent modes {d:+.4f}',
        'off_c_minus_growth': f'C- {d}',
        'off_dy_growth': f'Dy {d}',
        'off_betx_growth': f'betx {d}',
        'off_bety_growth': f'bety {d}',
        'objective': 'No objective improvement after reload',
        'invalid_optics': f'Invalid optics at {d:+.4f}',
    }
    return labels.get(name, f'{name} {d:+.4f}')


def _report_failures(row, message):
    """Keep structured issues on the correction and the existing labels in progress files."""
    data = row.copy()
    for key in ('failures', 'fit_failures', 'verification_failures', 'acceptance_failures'):
        if key in data:
            data[key] = list(dict.fromkeys(message(issue) for issue in data[key]))
    return data


def _ip_trial(trial):
    """Save per-gain diagnostics without repeating the direction's metrics."""
    return {key: value for key, value in trial.items()
            if key not in ('metrics', 'accepted')
            and not (key in ('objective', 'error') and value is None)}


class CorrectionProgress:
    """Record one correction in the joint IP report or its own progress file."""

    def __init__(self, stage, output, report):
        self.stage = stage
        self.path = output/'progress.json'
        self.report = report
        self.started = perf_counter()
        if stage in IP_STAGES:
            self.row = dict(stage=stage, response_source='nominal cache', iterations=[])
            report['history'].append(self.row)
            message = 'Correcting IP waist' if stage == 'waist' else 'Correcting chromatic Dy and coupling'
            ip_event(stage, 'correcting', message, response_source=self.row['response_source'])
        elif stage in ('retry', 'chromatic_optics'):
            self.row = report
        else:
            raise ValueError(f'Unknown correction stage {stage!r}')

    @classmethod
    def retry(cls, output):
        output.mkdir(parents=True, exist_ok=True)
        return cls('retry', output, dict(status='running', iterations=[]))

    def record_iteration(self, item):
        """Callback for correction.correct. Publish only the new trial to the viewer."""
        if self.stage == 'waist' and 'trials' in item:
            item = item.copy()
            item['trial_errors'] = [_ip_trial(t) for t in item.pop('trials') if t['error'] is not None]
        elif self.stage != 'waist':
            message = optics_failure_message if self.stage == 'chromatic_optics' else _skew_message
            item = _report_failures(item, message)
            if 'trials' in item:
                item['trials'] = [_report_failures(_ip_trial(t), message) for t in item['trials']]
        if self.stage in ('chromatic_dy_and_coupling', 'retry'):
            item = report_json(item)
        self.row['iterations'].append(item)
        if self.stage == 'chromatic_optics':
            self._publish_optics('correcting', 'Chromatic optics trial evaluated', **item)
            return

        if self.stage == 'chromatic_dy_and_coupling':
            self.row['accepted_steps'] = item['accepted_steps']
        save_json(self.path, self.report)
        if self.stage == 'retry':
            ip_event('chromatic_dy_and_coupling', 'correcting',
                     'Recovery chromatic Dy and coupling trial evaluated', **item)
        else:
            message = ('IP correction trial evaluated' if self.stage == 'waist'
                       else 'Chromatic Dy and coupling trial evaluated')
            ip_event(self.stage, 'correcting', message, response_source=self.row['response_source'], **item)

    def record_result(self, result, **fields):
        """Keep the correction result even if writing or checking the checkpoint fails."""
        if self.stage == 'chromatic_dy_and_coupling':
            result = report_json(_report_failures(result, _skew_message))
        self.row.update(result, **fields)
        return self.row

    def finish_ip_stage(self):
        reached = self.row['target_met']
        data = {k: v for k, v in self.row.items() if k not in ('stage', 'iterations')}
        if self.stage == 'waist':
            save_json(self.path, self.report)
            data.pop('elapsed_s')
            message = f"IP stage finished: {self.row['stop_reason']}"
        else:
            message = ('Chromatic Dy and coupling correction accepted' if reached
                       else 'Chromatic Dy and coupling targets unmet')
        ip_event(self.stage, 'completed' if reached else 'incomplete', message, **data)

    def finish_ip(self, result, *, reference_qx):
        """Report absolute limits separately from successful completion of the correction."""
        metrics = self.row['metrics']
        failures = self.row['acceptance_failures']
        accepted = not failures and not self.report['issues'] and all(
            step['target_met'] for step in self.report['history'])
        residual = metrics['qx'] - int(reference_qx) - 2.2*abs(metrics['qs'])
        self.report.update(status='completed', accepted=accepted, targets_met=accepted,
                           after=metrics, output=str(result), acceptance_failures=failures,
                           synchrobetatron_tune_residual=float(residual))

    def finish_retry(self, result, skew_settings, source, checkpoint_path):
        result = _report_failures(result, _skew_message)
        save_json(self.path, report_json(dict(result, iterations=self.row['iterations'],
            joint_fit=asdict(skew_settings), input=str(source), output=str(checkpoint_path))))

    def _publish_optics(self, status, message, **data):
        """Write the full chromatic optics report and emit the current update."""
        self.report.update(status=status, message=message, elapsed_s=perf_counter()-self.started, **data)
        save_json(self.path, report_json(self.report))
        optics_event(status, message, limits=self.report['settings'], **{
            k: v for k, v in self.report.items() if k not in ('status', 'message', 'iterations', 'settings')
            and (k != 'iteration' or 'iteration' in data)})

    def start_optics(self):
        self._publish_optics('correcting', 'Correcting BPM phases, Dx and tunes using the nominal cache',
                     metrics=self.report['before'])

    def validating_optics(self):
        self._publish_optics('validating', 'Reloading the chromatic optics candidate with its saved taper')

    def checked_optics(self, check):
        self._publish_optics('validating', 'Checked joint constraints and validation offsets',
                     validation=check['validation'], ip_targets_met=check['ip_targets_met'])
        self.report['candidate_metrics'] = check['metrics']

    def retain_input(self, checkpoint_path=None, failures=None):
        if checkpoint_path is None:
            self._publish_optics('retained', 'Input retained — no admissible improvement', after=self.report['before'])
        else:
            self._publish_optics('retained', 'Input retained: final validation failed', stop_reason='validation_failed',
                         candidate=str(checkpoint_path),
                         acceptance_failures=[optics_failure_message(i) for i in failures],
                         after=self.report['before'])

    def finish_optics(self, result, check):
        issues = check['ip_issues']
        self._publish_optics('completed', 'Chromatic optics improvement accepted', output=str(result.resolve()),
                     retained_input=False, after=check['metrics'], objective=check['objective'],
                     acceptance_failures=[], issues=issues, warnings=warning_issues(issues), targets_met=not issues)


@contextmanager
def ip_progress(source, output, ip_settings, skew_settings, *, waist_reference=None):
    """Publish one progress file for the waist and chromatic Dy and coupling stages."""
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    progress = dict(status='running', input=str(source), history=[], settings=asdict(ip_settings),
                    scope='Waist and simultaneous on- and off-momentum Dy and coupling correction',
                    joint_fit=asdict(skew_settings))
    if waist_reference is not None:
        progress['waist_reference'] = waist_reference
    save_json(output/'progress.json', progress)
    try:
        yield progress
    except Exception as exc:
        progress.update(status='failed', error=repr(exc), elapsed_s=perf_counter() - started)
        save_json(output/'progress.json', progress)
        ip_logger.exception('IP correction failed, retaining the input checkpoint',
                            extra={'event': 'ip_finished', 'progress': progress})
        raise
    progress['elapsed_s'] = perf_counter() - started
    save_json(output/'progress.json', progress)
    ip_logger.info('IP correction %s', progress['status'], extra={'event': 'ip_finished', 'progress': progress})


@contextmanager
def chromatic_optics_progress(source, output, settings, ip_settings):
    """Keep the progress file and viewer in sync through validation and failure."""
    source = source.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status='preparing', input=str(source), output=str(source))
    progress = CorrectionProgress('chromatic_optics', output, report)
    report.update(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  settings=asdict(settings), ip_limits=asdict(ip_settings), iterations=[],
                  accepted_steps=0, retained_input=True, response_source='nominal cache')
    progress._publish_optics('preparing', 'Preparing chromatic optics')
    try:
        yield progress
    except KeyboardInterrupt:
        progress._publish_optics('interrupted', 'Chromatic optics interrupted')
        raise
    except FileNotFoundError:
        progress._publish_optics('failed', 'Required input or cache missing, run preparation first')
        raise
    except Exception as error:
        progress._publish_optics('failed', 'Chromatic optics evaluation failed', error=repr(error))
        raise
    finally:
        optics_logger.info(report['message'], extra={'event': 'chromatic_optics_finished', 'progress': {
            k: v for k, v in report.items() if k != 'iterations'}})
