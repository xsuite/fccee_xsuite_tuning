"""IP waist and joint dispersion/coupling correction with reusable responses."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import inspect
import json
import logging
import shutil
import time

import numpy as np
import xtrack as xt

from orbit_tune_feedback import FeedbackSettings, OrbitTuneFeedback
from corr_orbit import OrbitMeasurement, build_orbit_corr_optimizer
from corr_tune import build_tune_corr_optimizer, build_tune_preservation_targets
from response_cache import CachedResponses
from machine_preparation import prepare_nominal_machine
from radiation_tools import report_json, save_json
from commissioning_radiation import (GLOBAL_RESPONSES, apply_fixed_taper, correction_kwargs,
                                     enable_mean_radiation, reference_twiss, load_correction_line)
from optics_scan import OpticsScan
import ip_response_cache as ip_response
from ip_acquisition import IPCorrectionBase, MultiMomentumCorrection, check_inner_feedback
from ip_correction_steps import fit_waist, trim_report
from corr_waist import build_waist_corr_optimizer, measure_waist_response, waist_targets_met
from correction_quality import require_finite, target_issues, warning_issues

IPS = ['ipa', 'ipd', 'ipg', 'ipj']
IP_STAGES = ['waist', 'chromatic_dy_and_coupling']
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IPFeedbackSettings(FeedbackSettings):
    """Defaults for the waist and all nominal response probes."""

    max_tune_steps: int = 5
    tune_tolerance: float = 2e-9
    max_orbit_steps: int = 10
    orbit_floor_m: float = 2e-11
    orbit_reduction: float = 1e-3
    orbit_rcond: float = 1e-8
    orbit_regularization_weight: float = 0.
    tune_gain: float = 1.

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.max_orbit_steps, int) or self.max_orbit_steps < 1 or self.tune_tolerance is None:
            raise ValueError('IP feedback requires an orbit solve and a tune tolerance')
        if not (0 <= self.orbit_floor_m < np.inf and 0 <= self.orbit_reduction <= 1
                and 0 <= self.orbit_rcond < 1 and 0 <= self.orbit_regularization_weight < np.inf
                and 0 < self.tune_gain < np.inf):
            raise ValueError('Invalid IP feedback settings')


CHROMATIC_FEEDBACK = IPFeedbackSettings(tune_tolerance=1e-6, orbit_tolerance_m=1e-9)


@dataclass(frozen=True)
class IPSettings:
    start: str = 'inj_kick1.1.p'
    max_iterations: int = 12
    check_directions: int = 0  # Optional diagnostic; routine correction makes no probes.
    allow_measured_fallback: bool = False
    response_tolerance: float = .2
    minimum_relative_improvement: float = 1e-4
    # Live feedback only. Nominal calibration uses the fixed IPFeedbackSettings defaults.
    waist_feedback: IPFeedbackSettings = IPFeedbackSettings()
    waist_alpha_tolerance: float = .01
    waist_beta_relative_tolerance: float = .005

    c_minus_tolerance: float = 3e-4
    ip_rdt_tolerance: float = 3e-4
    ip_dy_tolerance: float = 1e-6
    momentum_offsets: tuple = (-.003, .003, -.006, .006)
    vertical_reference_emittance: float = 2.842828e-12
    off_coupling_growth: float = 1.2
    off_beta_rms_tolerance: float = .01
    response_workers: int = 3

    def targets_met(self, stage, metrics):
        if stage == 'waist':
            return waist_targets_met(metrics, self)
        return not self.acceptance_failures(metrics)

    def limits(self):
        return dict(max_ip_alpha=self.waist_alpha_tolerance,
            max_ip_beta_relative_error=self.waist_beta_relative_tolerance,
            c_minus=self.c_minus_tolerance, max_ip_f1001=self.ip_rdt_tolerance,
            max_ip_f1010=self.ip_rdt_tolerance, max_ip_dy_m=self.ip_dy_tolerance)

    def acceptance_failures(self, metrics):
        limits = self.limits()
        return [f'{key}={metrics[key]:.6g} exceeds {limit:.6g}'
                for key,limit in limits.items() if not np.isfinite(metrics[key]) or metrics[key] > limit*(1+1e-7)]


def event(stage, status, message, **data):
    logger.info(message, extra={'event':'ip_progress', 'progress':dict(stage=stage,status=status,message=message,**data)})


def plan_ip_correction():
    logger.info('IP correction planned', extra={'event': 'ip_planned',
                'progress': dict(stage_names=IP_STAGES)})


class Model:
    def __init__(self, line, reference, kw, reference_dir):
        self.reference_dir = Path(reference_dir)
        self.line, self.ref, self.kw = line, reference, kw
        self.names = list(reference.name)
        self.ii = np.array([self.names.index(ip) for ip in IPS])
        self.obs = np.array([i for i,n in enumerate(self.names) if str(n).startswith('bpm')])
        if not len(self.obs):
            raise ValueError('No BPMs found')
        self.norm = np.sqrt(len(self.obs))

    def twiss(self):
        tw = self.line.twiss(**self.kw)
        if not np.array_equal(tw.name, self.ref.name):
            raise ValueError('Observation ordering differs from nominal IP response')
        return tw

    def blocks(self, tw):
        """Seed-independent observables/weights, with logarithmic beta errors."""
        out = [('tunes', np.array([tw.qx, tw.qy]), 1e-4)]
        for k in ['x', 'y']:
            out.append((f'bpm_{k}', tw[k][self.obs], 2e-6*self.norm))
        for k in ['betx', 'bety']:
            out.append((f'bpm_log_{k}', np.log(tw[k][self.obs]), .01*self.norm))
        for k in ['mux', 'muy']:
            out.append((f'bpm_{k}', tw[k][self.obs], 1e-3*self.norm))
        for k in ['alfx', 'alfy']:
            out.append((f'ip_{k}', tw[k][self.ii], .01))
        for k in ['betx', 'bety']:
            out.append((f'ip_log_{k}', np.log(tw[k][self.ii]), .005))
        for k in ['f1001', 'f1010']:
            for part in ['real', 'imag']:
                out.append((f'ip_{k}_{part}', getattr(tw[k][self.ii], part), 3e-4))
                out.append((f'bpm_{k}_{part}', getattr(tw[k][self.obs], part), 2e-3*self.norm))
        out.extend([('ip_dy', tw.dy[self.ii], 1e-6),
                    ('ip_dpy', tw.dpy[self.ii], 1e-4),
                    ('bpm_dy', tw.dy[self.obs], 1e-4*self.norm),
                    ('global_cminus', np.array([tw.c_minus_re_0, tw.c_minus_im_0]), 3e-4)])
        return out

    def vector(self, tw):
        return np.concatenate([np.asarray(values)/scale for _,values,scale in self.blocks(tw)])

    def target(self, initial):
        nominal = {name: values for name,values,_ in self.blocks(self.ref)}
        result = []
        for name, values, scale in self.blocks(initial):
            # Preserve globally corrected orbit/optics, restore nominal IP beta;
            # use zero IP waist/dispersion/coupling and zero global complex RDTs.
            if name.startswith('ip_log_'):
                values = nominal[name]
            elif name.startswith('ip_') or 'f1001' in name or 'f1010' in name or name == 'global_cminus':
                values = np.zeros_like(values)
            result.extend(values/scale)
        return np.asarray(result)

    def definitions(self, stage):
        meta = self.line.metadata['correction_knobs']
        pairs = [(k,g[0]) for k,g in zip(meta['coupling']['knobs'], meta['coupling']['magnet_groups'])
                 if g[0].startswith(('sdy','sdm','sfm','sfx','scrab'))]
        scales = [1e-3/np.sqrt(self.ref['betx',n]*self.ref['bety',n]) for k,n in pairs]
        reference = json.loads((self.reference_dir / 'reference.json').read_text())
        definitions = dict(version=2, inner_feedback='restore baseline BPM orbit and tunes', stage=stage, reference_sha256=reference['reference_sha256'],
            implementation_sha256=ip_response.fingerprint([inspect.getsource(item) for item in
                (Model, *FEEDBACK_SOURCES, Evaluation, nominal_model, ip_response.measure,
                 IPCorrectionBase, MultiMomentumCorrection, check_inner_feedback)]),
            xtrack_version=xt.__version__, radiation='mean', method='5d',
            radiation_method=self.kw['radiation_method'], delta0=self.kw['delta0'],
            taper=self.line.metadata['commissioning']['fixed_taper_sha256'],
            delta='nominal local momentum',
            reference_tunes=[float(self.ref.qx), float(self.ref.qy), float(self.ref.qs)],
            knobs=[k for k,n in pairs], magnets=[n for k,n in pairs], scales=list(map(float,scales)),
            ips=IPS, bpm_names=[self.names[i] for i in self.obs], steps_R_matrix=self.kw['steps_R_matrix'],
            blocks=[dict(name=name, length=len(values), scale=float(scale)) for name,values,scale in self.blocks(self.ref)],
            finite_difference_step=.25, ridge=.03)
        return definitions

    def metrics(self, tw):
        return dict(qx=float(tw.qx), qy=float(tw.qy), qs=float(tw.qs), c_minus=float(tw.c_minus),
                    max_ip_f1001=float(max(abs(tw.f1001[self.ii]))),
                    max_ip_f1010=float(max(abs(tw.f1010[self.ii]))),
                    max_ip_dy_m=float(max(abs(tw.dy[self.ii]))),
                    max_ip_alpha=float(max(max(abs(tw.alfx[self.ii])),max(abs(tw.alfy[self.ii])))),
                    max_ip_beta_relative_error=float(max(max(abs(tw.betx[self.ii]/self.ref.betx[self.ii]-1)),max(abs(tw.bety[self.ii]/self.ref.bety[self.ii]-1)))))


class IPOrbitTuneFeedback(OrbitTuneFeedback):
    """Restore the incoming lattice-frame orbit and tunes using the nominal responses."""

    def __init__(self, model, baseline, responses, *, settings=IPFeedbackSettings()):
        super().__init__(settings)
        self.model, self.line, self.base = model, model.line, baseline
        self.orbit_measurement = OrbitMeasurement(self.line, apply_alignment=False)
        entrance = self.orbit_measurement.from_twiss(baseline, ideal=True)
        self.orbit_optimizers = {}
        self.indices = {}
        for plane in 'xy':
            response = responses['orbit_' + plane]
            layout = response['layout']
            opt = build_orbit_corr_optimizer(
                self.line, baseline, plane=plane, measurement=self.orbit_measurement,
                orbit=entrance, target_orbit=entrance, response=response,
                bpm_weight=layout['target_weights'][0], kick_weight=layout['knob_weights'][0])
            opt.rcond = settings.orbit_rcond
            self.orbit_optimizers[plane] = opt
            self.indices[plane] = baseline.rows.indices[opt.monitor_names]
        self.tune_optimizer = build_tune_corr_optimizer(
            self.line, baseline, response=responses['tunes'], tunes_only=True)
        self.tune_knobs = [v.name for v in self.tune_optimizer.vary]
        self.names = [k for opt in self.orbit_optimizers.values() for k in opt.knob_names] + self.tune_knobs
        self.original = np.array(self.line.get(self.names), float)

    def initial_reading(self, co_guess):
        # clean_orbit starts with an orbit-only Twiss at the current trims.
        return None

    def clean_orbit(self, measured):
        report = self.orbit()
        return self.model.twiss(), report

    def tune_error(self, tw):
        return np.array([tw.qx - self.base.qx, tw.qy - self.base.qy])

    def correct_tunes(self, tw):
        measured = self.tune_optimizer.measurement.from_twiss(tw, ideal=True)
        values = np.asarray(self.line.get(self.tune_knobs))
        dk = self.tune_optimizer.correction_direction(measured, knob_values=values)
        self.line.set(self.tune_knobs, values + self.settings.tune_gain * dk)
        # A strict pass starts with a fresh orbit-only solve instead.
        return (self.model.twiss() if self.settings.joint else None), None

    def reset(self):
        self.line.set(self.names, self.original)

    def errors(self, tw):
        return {p: float(np.sqrt(np.mean((tw[p][idx] - self.base[p][idx])**2)))
                for p, idx in self.indices.items()}

    def orbit(self):
        # Restore the existing BPM orbit, not a new zero-orbit target. BPM
        # offsets cancel. Use the saved nominal response/SVD and actual 5D CO.
        kw = dict(self.model.kw, only_orbit=True)
        kw.pop('coupling_edw_teng')
        tw = self.line.twiss(**kw)
        first = self.errors(tw)
        threshold = {p: max(self.settings.orbit_floor_m, first[p] * self.settings.orbit_reduction)
                     for p in first}
        errors = first
        iteration = 0
        while True:
            if not np.isfinite(list(errors.values())).all():
                raise ValueError('Nonfinite orbit residual')
            if iteration == self.settings.max_orbit_steps or all(errors[p] <= threshold[p] for p in errors):
                break
            iteration += 1
            measured = self.orbit_measurement.from_twiss(tw, ideal=True)
            for opt in self.orbit_optimizers.values():
                values = np.asarray(self.line.get(opt.knob_names))
                dk = opt.correction_direction(measured, knob_values=values,
                    knob_regularization_weight=self.settings.orbit_regularization_weight)
                self.line.set(opt.knob_names, values + dk)
            tw = self.line.twiss(co_guess=tw.particle_on_co, **kw)
            errors = self.errors(tw)
        return dict(iterations=iteration, before=first, after=errors, threshold=threshold)


def orbit_response_data(reference_dir):
    """Bind both inner corrections to the nominal beta-star cache from 100b."""
    cache = CachedResponses(Path(reference_dir) / GLOBAL_RESPONSES / 'optics_000')
    data = {key: cache[key] for key in ('orbit_x', 'orbit_y', 'tunes')}
    if cache.metadata['tunes'].get('separate_fit_matrix'):
        # An extended global fit has a different SVD. Use its physical two-family block.
        data['tunes'] = np.load(cache.directory / 'tunes_matrix.npy')
    return data


# These declarations also affect every nominal IP response probe.
FEEDBACK_SOURCES = (FeedbackSettings, OrbitTuneFeedback, IPFeedbackSettings, IPOrbitTuneFeedback,
                    orbit_response_data, build_orbit_corr_optimizer,
                    build_tune_corr_optimizer, build_tune_preservation_targets)


def nominal_model(reference_dir, settings):
    reference_dir = Path(reference_dir)
    reference = reference_dir/'optics/fccee_z_lcc_nominal.json'
    manifest = json.loads((reference_dir/'reference.json').read_text())
    if hashlib.sha256(reference.read_bytes()).hexdigest() != manifest['reference_sha256']:
        raise ValueError('Reference lattice changed; rebuild the reference and response caches')
    line = prepare_nominal_machine(reference, start=settings.start)
    line.set(OpticsScan(reference_dir/'optics').strengths(1.))
    apply_fixed_taper(line, reference_dir/GLOBAL_RESPONSES, manifest['reference_sha256'])
    tw = reference_twiss(line)
    kw = dict(correction_kwargs(tw.delta[0]), chrom=False)
    return Model(line,tw,kw,reference_dir)


class Evaluation:
    """Each trial starts from identical inner-corrector values and restores orbit/tunes."""
    def __init__(self, model, stage, feedback):
        self.model, self.stage, self.feedback = model, stage, feedback
        self.spec = model.definitions(stage)
        self.knobs = self.spec['knobs']
        self.last_twiss = None
        self.last_feedback = None

    def set(self, values):
        self.feedback.reset()
        self.model.line.set(self.knobs,values)

    def evaluate(self):
        tw, iterations = self.feedback.correct()
        self.last_feedback = check_inner_feedback(iterations)
        self.last_twiss = tw
        return self.model.vector(tw)


def prepare_ip_responses(reference_dir, *, settings=None, allow_build=True, progress_callback=None):
    """Prepare the waist and simultaneous chromatic Dy and coupling responses."""
    from ip_references import prepare_waist_response, prepare_chromatic_dy_and_coupling_response

    event = progress_callback or globals()['event']
    settings = settings or IPSettings()
    if not settings.momentum_offsets:
        raise ValueError('Chromatic Dy and coupling requires off-momentum response rows')
    nominal = nominal_model(reference_dir, settings)
    orbit_data = orbit_response_data(reference_dir)
    responses, definitions = {}, {}

    feedback = IPOrbitTuneFeedback(nominal, nominal.twiss(), orbit_data)
    optimizer = build_waist_corr_optimizer(nominal, feedback, feedback.base, settings=settings, ideal=True)
    responses['waist'], definitions['waist'] = prepare_waist_response(
        optimizer, settings=settings, allow_build=allow_build, event=event)

    feedback = IPOrbitTuneFeedback(nominal, nominal.twiss(), orbit_data)
    stage = 'chromatic_dy_and_coupling'
    responses[stage], definitions[stage] = prepare_chromatic_dy_and_coupling_response(
        nominal, feedback, settings, allow_build=allow_build, event=event)
    nominal.off_momentum = responses[stage]['clean_off']
    return nominal, responses, definitions


def reloaded_feedback_issues(skew):
    """Check both feedback loops on the independently loaded skew checkpoint."""
    if not skew.get('reload_checked'):
        raise ValueError('Chromatic Dy and coupling checkpoint was not verified after reload')
    require_finite(skew['reloaded_orbit_rms_m'], 'reloaded orbit')
    require_finite(skew['reloaded_tune_errors'], 'reloaded tunes')
    issues = []
    for name, value, limit in (
            ('orbit_rms_m', max(skew['reloaded_orbit_rms_m'].values()), skew.get('orbit_tolerance_m')),
            ('tune_error', max(map(abs, skew['reloaded_tune_errors'])), skew.get('tune_tolerance'))):
        if limit is not None and value > limit:
            issues.append(dict(stage='chromatic_dy_and_coupling', observable=name, delta=0.,
                value=value, limit=limit, relative_excess=value / limit - 1))
    return issues


def record_joint_quality(progress, settings, joint_fit):
    """Only a successfully reloaded, finite checkpoint can continue with misses."""
    waist, skew = progress['history']
    feedback = reloaded_feedback_issues(skew)
    waist['issues'] = target_issues('waist', waist['metrics'], settings)
    skew['issues'] = target_issues('chromatic_dy_and_coupling', skew['metrics'], settings, joint_fit,
                                   progress.get('waist_reference', skew['before']))
    skew['issues'].extend(feedback)
    for row in (waist, skew):
        if not row['target_met'] and not row['issues']:
            row['issues'] = [dict(stage=row['stage'], message=reason)
                             for reason in row.get('acceptance_failures') or [row['stop_reason']]]
        row['warnings'] = warning_issues(row['issues'])
    progress['issues'] = waist['issues'] + skew['issues']
    progress['warnings'] = waist['warnings'] + skew['warnings']


def run_ip_correction(input_file, output_dir, reference_dir, *, settings=None, progress_callback=None,
                      joint_fit=None, prepared=None):
    """Standalone file-based entry point for an existing global checkpoint."""
    return IPCorrection().run(input_file, output_dir, reference_dir, settings=settings,
        progress_callback=progress_callback, joint_fit=joint_fit, prepared=prepared)


class IPCorrection:
    """Run the radiating IP stages on a single line and retain their evaluations."""

    def correct_chromatic_dy_and_coupling(self, joint_fit):
        """Continue from the best finite waist checkpoint, including an unmet waist."""
        output, progress, event = self.output, self.progress, self.event
        result = output/'corrected_machine.json.gz'
        from corr_joint_ip import run_chromatic_dy_and_coupling
        stage = 'chromatic_dy_and_coupling'
        row = dict(stage=stage, iterations=[], response_source='nominal cache')
        progress['history'].append(row)
        candidate = output/'after_waist.json.gz'
        waist = progress['history'][0]
        require_finite(waist['metrics'], 'waist')
        if 'objective' in waist:
            require_finite(waist['objective'], 'waist objective')
        event(stage, 'correcting', 'Fitting chromatic Dy and coupling', response_source=row['response_source'],
              response_check=dict(skipped=True, reason='Nominal BPM RDT response'))

        def record_iteration(item):
            item = report_json(item)
            item['accepted'] = item['accepted_steps'] > row.get('accepted_steps', 0)
            row['accepted_steps'] = item['accepted_steps']
            row['iterations'].append(item)
            save_json(output/'progress.json', progress)
            event(stage, 'correcting', 'Chromatic Dy and coupling trial evaluated',
                  response_source=row['response_source'], **item)

        candidate, outcome = run_chromatic_dy_and_coupling(
            candidate, output, self.prepared[0], self.orbit_data, self.responses[stage],
            self.definitions[stage], self.settings, joint_fit, record_iteration, self)
        require_finite(outcome['metrics'], stage)
        if 'objective' in outcome:
            require_finite(outcome['objective'], 'chromatic Dy and coupling objective')
        row.update(report_json(outcome))
        record_joint_quality(progress, self.settings, joint_fit)
        final_metrics = row['metrics']
        failures = row['acceptance_failures']
        event(stage, 'completed' if row['target_met'] else 'incomplete',
              'Chromatic Dy and coupling correction accepted' if row['target_met'] else 'Chromatic Dy and coupling targets unmet',
              **{k:v for k,v in row.items() if k not in ('stage','iterations')})
        shutil.copy2(candidate, result)
        return final_metrics, failures

    def retry_chromatic_dy_and_coupling(self, output, fit):
        """Start from the saved waist on a separate line, keeping the original pass intact."""
        from corr_joint_ip import run_chromatic_dy_and_coupling
        output.mkdir(parents=True, exist_ok=True)
        stage = 'chromatic_dy_and_coupling'
        iterations = []

        def report(row):
            iterations.append(report_json(row))
            save_json(output/'progress.json', dict(status='running', iterations=iterations))
            self.event(stage, 'correcting', 'Recovery chromatic Dy and coupling trial evaluated', **iterations[-1])

        candidate, row = run_chromatic_dy_and_coupling(self.output/'after_waist.json.gz', output,
            self.prepared[0], self.orbit_data, self.responses[stage],
            self.definitions[stage], self.settings, fit, report)
        save_json(output/'progress.json', report_json(dict(row, iterations=iterations,
            joint_fit=asdict(fit), input=str(self.output/'after_waist.json.gz'), output=str(candidate))))
        require_finite(row['metrics'], 'recovery chromatic Dy and coupling')
        require_finite(row['objective'], 'recovery chromatic Dy and coupling objective')
        if reloaded_feedback_issues(row):
            raise ValueError('Recovery chromatic Dy and coupling failed orbit or tune validation after reload')
        return candidate

    def run(self, input_file, output_dir, reference_dir, *, settings=None,
            progress_callback=None, joint_fit=None, line=None, prepared=None, waist_reference=None):
        from corr_joint_ip import commissioning_ip_settings, commissioning_joint_fit
        from commissioning_settings import make_commissioning_settings
        if joint_fit is None:
            joint_fit = commissioning_joint_fit(make_commissioning_settings())
        if not joint_fit.bpm_rdt_limits or not joint_fit.feedback.joint:
            raise ValueError('Joint commissioning requires BPM RDT limits and joint orbit/tune checks')
        self.chromatic_dy_and_coupling_correction = None
        self.chromatic_optics_correction = None
        event = self.event = progress_callback or globals()['event']
        self.input_file = Path(input_file)
        settings = self.settings = settings or commissioning_ip_settings()
        output = self.output = Path(output_dir)
        output.mkdir(parents=True,exist_ok=True)
        started = time.perf_counter()
        progress = self.progress = dict(status='running',input=str(input_file),history=[],settings=asdict(settings),
            scope='Waist and simultaneous on- and off-momentum Dy and coupling correction',
            joint_fit=asdict(joint_fit))
        if waist_reference is not None:
            progress['waist_reference'] = waist_reference
        save_json(output/'progress.json',progress)
        try:
            if prepared is None:
                from ip_references import load_ip_references
                prepared = load_ip_references(reference_dir, settings)
            self.prepared = prepared
            nominal, self.responses, self.definitions = prepared
            if line is None:
                line = load_correction_line(input_file, reference_dir, start=settings.start)
            else:
                # Preserve the actual magnet taper and RF phases through the change of origin.
                line.cycle(name_first_element=settings.start, inplace=True)
                enable_mean_radiation(line)
            model = self.model = Model(line, nominal.ref, nominal.kw, reference_dir)
            self.initial = model.twiss()
            progress['before'] = model.metrics(self.initial)
            self.orbit_data = orbit_response_data(reference_dir)

            self.correct_ip_waist()
            result = output/'corrected_machine.json.gz'
            final_metrics, failures = self.correct_chromatic_dy_and_coupling(joint_fit)
            accepted = not failures and not progress.get('issues') and all(row['target_met'] for row in progress['history'])
            progress.update(status='completed',
                accepted=accepted, targets_met=accepted,
                acceptance_failures=failures, after=final_metrics,output=str(result),elapsed_s=time.perf_counter()-started,
                synchrobetatron_tune_residual=float(final_metrics['qx']-int(nominal.ref.qx)-2.2*abs(final_metrics['qs'])))
            save_json(output/'progress.json',progress)
            if progress_callback:
                event('validation',progress['status'],'IP restoration validated',metrics=final_metrics)
            else:
                logger.info('IP correction completed',extra={'event':'ip_finished','progress':progress})
            return result,progress
        except Exception as exc:
            progress.update(status='failed',error=repr(exc),elapsed_s=time.perf_counter()-started)
            save_json(output/'progress.json',progress)
            if progress_callback:
                event('validation','failed','IP restoration failed',error=repr(exc))
            else:
                logger.exception('IP correction failed; global-corrected input retained',extra={'event':'ip_finished','progress':progress})
            raise

    def correct_ip_waist(self):
        """Fit the waist with preservation targets fixed at the entrance."""
        stage = 'waist'
        model, settings = self.model, self.settings
        line = model.line
        progress, event, output = self.progress, self.event, self.output
        stage_started = time.perf_counter()
        spec = self.definitions[stage]
        stage_baseline = model.twiss()
        feedback = IPOrbitTuneFeedback(model, stage_baseline, self.orbit_data, settings=settings.waist_feedback)
        response = self.responses[stage]
        optimizer = build_waist_corr_optimizer(model, feedback, self.initial, settings=settings)
        optimizer.set_response(response)
        if ([v.step for v in optimizer.vary] != spec['steps']
                or line.metadata['commissioning']['fixed_taper_sha256'] != spec['taper']
                or model.kw['delta0'] != spec['delta0']
                or model.kw['radiation_method'] != spec['radiation_method']):
            raise ValueError('Actual waist probe settings differ from the cache')
        evaluation = self.waist_correction = optimizer.correction
        evaluation.spec = spec
        knobs,scales = spec['knobs'],np.asarray(spec['scales'])
        values = np.array(line.get(knobs),float)
        check = dict(skipped=True, reason='Cached-only mode: no directional probes', passed=None)
        if settings.check_directions:
            # Compare both directions in the same units used by the fit.
            def evaluate():
                return optimizer.weighted_residual(evaluation.measure(ideal=True))
            check = ip_response.check(optimizer.response.svd.matrix, evaluation.set, evaluate,
                values, scales, directions=settings.check_directions, tolerance=settings.response_tolerance)
        row = dict(stage=stage,nominal_response_check=check,response_source='nominal cache',iterations=[])
        progress['history'].append(row)
        event(stage,'correcting','IP response check complete',response_check=check,response_source=row['response_source'])
        measured = False
        def fallback(current,reason):
            if not settings.allow_measured_fallback:
                raise RuntimeError('Seed-specific response measurement is disabled')
            row['fallback_reason'] = reason
            row['response_source'] = 'measured on seed'
            save_json(output/'progress.json',progress)
            event(stage,'calibrating',reason,completed=0,total=len(knobs),
                  response_source=row['response_source'])
            matrix = measure_waist_response(optimizer)
            metadata=dict(spec,provenance=dict(reason=reason,values=current.tolist(),
                input_sha256=hashlib.sha256(self.input_file.read_bytes()).hexdigest()))
            return ip_response.save(output/f'{stage}_measured_response.npz',metadata,matrix)
        if check.get('passed') is False and settings.allow_measured_fallback:
            response=fallback(values,'Nominal directional check failed');measured=True
            optimizer.set_response(response['matrix'])
        def report_iteration(item):
            row['iterations'].append(item)
            save_json(output/'progress.json',progress)
            event(stage,'correcting','IP correction trial evaluated',response_source=row['response_source'],**item)
        outcome = fit_waist(evaluation, values, scales, settings=settings,
                            measured=measured, fallback=fallback, report=report_iteration)
        outcome.pop('u')
        row.update(outcome)
        row['elapsed_s'] = time.perf_counter()-stage_started
        line.to_json(output/f'after_{stage}.json.gz')
        save_json(output/f'{stage}_trims.json', trim_report(line, knobs, values))
        save_json(output/'progress.json',progress)
        event(stage,'completed' if outcome['target_met'] else 'incomplete',f"IP stage finished: {outcome['stop_reason']}",
              response_source=row['response_source'],**outcome)
