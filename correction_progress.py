"""Progress files and viewer events for corrections at the interaction points."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import logging
from time import perf_counter

from correction_quality import warning_issues
from progress_log import report_json, save_json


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
            message = 'Fitting IP waist' if stage == 'waist' else 'Fitting chromatic Dy and coupling'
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
        if 'trials' in item:
            item = item.copy()
            trials = item.pop('trials')
            if self.stage == 'waist':
                item['trial_errors'] = [_ip_trial(t) for t in trials if t['error'] is not None]
            else:
                item['trials'] = [_ip_trial(t) for t in trials]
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
        """Keep the fit result even if writing or checking the checkpoint fails."""
        if self.stage == 'chromatic_dy_and_coupling':
            result = report_json(result)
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
        """Report absolute limits separately from successful completion of the fit."""
        metrics = self.row['metrics']
        failures = self.row['acceptance_failures']
        accepted = not failures and not self.report['issues'] and all(
            step['target_met'] for step in self.report['history'])
        residual = metrics['qx'] - int(reference_qx) - 2.2*abs(metrics['qs'])
        self.report.update(status='completed', accepted=accepted, targets_met=accepted,
                           after=metrics, output=str(result), acceptance_failures=failures,
                           synchrobetatron_tune_residual=float(residual))

    def finish_retry(self, result, joint_fit, source, candidate):
        save_json(self.path, report_json(dict(result, iterations=self.row['iterations'],
            joint_fit=asdict(joint_fit), input=str(source), output=str(candidate))))

    def _publish_optics(self, status, message, **data):
        """Write the full chromatic optics report and emit the current update."""
        self.report.update(status=status, message=message, elapsed_s=perf_counter()-self.started, **data)
        save_json(self.path, report_json(self.report))
        optics_event(status, message, limits=self.report['settings'], **{
            k: v for k, v in self.report.items() if k not in ('status', 'message', 'iterations', 'settings')
            and (k != 'iteration' or 'iteration' in data)})

    def start_optics(self):
        self._publish_optics('correcting', 'Fitting BPM phases, Dx and tunes using the nominal cache',
                     metrics=self.report['before'])

    def validating_optics(self):
        self._publish_optics('validating', 'Reloading the chromatic optics candidate with its saved taper')

    def checked_optics(self, check):
        self._publish_optics('validating', 'Checked joint constraints and validation offsets',
                     validation=check['validation'], ip_targets_met=check['ip_targets_met'])
        self.report['candidate_metrics'] = check['metrics']

    def retain_input(self, candidate=None, failures=None):
        if candidate is None:
            self._publish_optics('retained', 'Input retained — no admissible improvement', after=self.report['before'])
        else:
            self._publish_optics('retained', 'Input retained: final validation failed', stop_reason='validation_failed',
                         candidate=str(candidate), acceptance_failures=failures, after=self.report['before'])

    def finish_optics(self, result, check, issues):
        self._publish_optics('completed', 'Chromatic optics improvement accepted', output=str(result.resolve()),
                     retained_input=False, after=check['metrics'], objective=check['objective'],
                     acceptance_failures=[], issues=issues, warnings=warning_issues(issues), targets_met=not issues)


@contextmanager
def ip_progress(source, output, settings, joint_fit, *, waist_reference=None):
    """Publish one progress file for the waist and chromatic Dy and coupling stages."""
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    progress = dict(status='running', input=str(source), history=[], settings=asdict(settings),
                    scope='Waist and simultaneous on- and off-momentum Dy and coupling correction',
                    joint_fit=asdict(joint_fit))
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
