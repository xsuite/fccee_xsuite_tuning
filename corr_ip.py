"""IP waist and joint dispersion/coupling correction with reusable responses."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import inspect
import json
import logging
import re
import shutil
import time

import numpy as np
import xtrack as xt

from machine_preparation import prepare_nominal_machine
from radiation_tools import prepare_radiating_line, report_json, save_json
from commissioning_radiation import (GLOBAL_RESPONSES, apply_fixed_taper, correction_kwargs,
                                     enable_mean_radiation, reference_twiss, load_correction_line)
from optics_scan import OpticsScan
import ip_response_cache as ip_response
from ip_correction_steps import correct_stage
from corr_waist import build_waist_corr_optimizer, measure_waist_response, waist_targets_met
from correction_quality import require_finite, target_issues, warning_issues

IPS = ['ipa', 'ipd', 'ipg', 'ipj']
STAGES = ['waist', 'coupling_dispersion', 'chromatic_coupling_dispersion']
logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class IPSettings:
    start: str = 'inj_kick1.1.p'
    max_iterations: int = 12
    check_directions: int = 0  # Optional diagnostic; routine correction makes no probes.
    allow_measured_fallback: bool = False
    cached_restart: bool = True
    restart_max_iterations: int = 3
    restart_beta_change_rms: float = .005
    restart_dx_change_rms_m: float = .0002
    restart_phase_change_rms: float = 1e-4
    restart_orbit_change_rms_m: float = 2e-6
    restart_tune_change: float = 2e-6
    response_tolerance: float = .2
    minimum_relative_improvement: float = 1e-4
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


def stage_names(settings, *, joint=False):
    if joint:
        return ['waist', 'chromatic_dy_and_coupling']
    return STAGES if settings.momentum_offsets else STAGES[:2]


def plan_ip_correction(settings=None, *, joint=False):
    logger.info('IP correction planned', extra={'event':'ip_planned','progress':dict(stage_names=stage_names(settings or IPSettings(), joint=joint))})


# The raw waist blocks below describe historical IP studies. For the commissioning
# waist fit, edit build_waist_targets and build_waist_vary in corr_waist.py.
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

    def blocks(self, tw, stage):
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
        if stage == 'waist':
            for k in ['dx', 'dy']:
                out.append((f'bpm_{k}', tw[k][self.obs], 1e-4*self.norm))
        else:
            for k in ['f1001', 'f1010']:
                for part in ['real', 'imag']:
                    out.append((f'ip_{k}_{part}', getattr(tw[k][self.ii], part), 3e-4))
                    out.append((f'bpm_{k}_{part}', getattr(tw[k][self.obs], part), 2e-3*self.norm))
            out.extend([('ip_dy', tw.dy[self.ii], 1e-6),
                        ('ip_dpy', tw.dpy[self.ii], 1e-4),
                        ('bpm_dy', tw.dy[self.obs], 1e-4*self.norm),
                        ('global_cminus', np.array([tw.c_minus_re_0, tw.c_minus_im_0]), 3e-4)])
        return out

    def vector(self, tw, stage):
        return np.concatenate([np.asarray(values)/scale for _,values,scale in self.blocks(tw, stage)])

    def target(self, initial, stage):
        nominal = {name: values for name,values,_ in self.blocks(self.ref, stage)}
        result = []
        for name, values, scale in self.blocks(initial, stage):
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
        if stage == 'waist':
            pairs = [(k,n) for k,n in zip(meta['optics']['knobs'], meta['optics']['quadrupoles'])
                     if re.match(r'(qd0[ab]|qf1[abcd])[lr]\.', n)]
            scales = [1e-3/(float(self.line[n].length)*max(self.ref['betx',n], self.ref['bety',n])) for k,n in pairs]
        else:
            pairs = [(k,g[0]) for k,g in zip(meta['coupling']['knobs'], meta['coupling']['magnet_groups'])
                     if g[0].startswith(('sdy','sdm','sfm','sfx','scrab'))]
            scales = [1e-3/np.sqrt(self.ref['betx',n]*self.ref['bety',n]) for k,n in pairs]
        reference = json.loads((self.reference_dir / 'reference.json').read_text())
        definitions = dict(version=2, inner_feedback='restore baseline BPM orbit and tunes', stage=stage, reference_sha256=reference['reference_sha256'],
            implementation_sha256=hashlib.sha256(('\n'.join(inspect.getsource(item) for item in
                (Model, Feedback, Evaluation, nominal_model, make_evaluation, ip_response.measure))).encode()
                +Path(__file__).with_name('ip_response_workers.py').read_bytes()).hexdigest(),
            xtrack_version=xt.__version__, radiation='mean', method='5d',
            radiation_method=self.kw['radiation_method'], delta0=self.kw['delta0'],
            taper=self.line.metadata['commissioning']['fixed_taper_sha256'],
            delta='nominal local momentum',
            reference_tunes=[float(self.ref.qx), float(self.ref.qy), float(self.ref.qs)],
            knobs=[k for k,n in pairs], magnets=[n for k,n in pairs], scales=list(map(float,scales)),
            ips=IPS, bpm_names=[self.names[i] for i in self.obs], steps_R_matrix=self.kw['steps_R_matrix'],
            blocks=[dict(name=name, length=len(values), scale=float(scale)) for name,values,scale in self.blocks(self.ref,stage)],
            finite_difference_step=.25, ridge=.03)
        return definitions

    def metrics(self, tw):
        return dict(qx=float(tw.qx), qy=float(tw.qy), qs=float(tw.qs), c_minus=float(tw.c_minus),
                    max_ip_f1001=float(max(abs(tw.f1001[self.ii]))),
                    max_ip_f1010=float(max(abs(tw.f1010[self.ii]))),
                    max_ip_dy_m=float(max(abs(tw.dy[self.ii]))),
                    max_ip_alpha=float(max(max(abs(tw.alfx[self.ii])),max(abs(tw.alfy[self.ii])))),
                    max_ip_beta_relative_error=float(max(max(abs(tw.betx[self.ii]/self.ref.betx[self.ii]-1)),max(abs(tw.bety[self.ii]/self.ref.bety[self.ii]-1)))))

class Feedback:
    def __init__(self, model, baseline, orbit_data):
        self.model, self.line, self.base = model, model.line, baseline
        self.planes = {}
        for plane, data in orbit_data.items():
            self.planes[plane] = dict(data, indices=np.array([model.names.index(n) for n in data['names']]))
        self.tune_knobs = list(self.line.metadata['correction_knobs']['tunes']['knobs'])
        self.orbit_knobs = sum([p['knobs'] for p in self.planes.values()], [])
        self.names = self.orbit_knobs+self.tune_knobs
        self.original = np.array(self.line.get(self.names),float)
        # Reuse the nominal two-family response. The inner iterations verify
        # the actual 5D tune and orbit without seed-specific calibration.
        self.tune_jac = np.load(model.reference_dir / GLOBAL_RESPONSES / 'optics_000/tunes_matrix.npy')

    def reset(self):
        self.line.set(self.names,self.original)

    def errors(self, tw):
        return {p:float(np.sqrt(np.mean((tw[p][d['indices']]-self.base[p][d['indices']])**2)))
                for p,d in self.planes.items()}

    def orbit(self):
        # Restore the existing BPM orbit, not a new zero-orbit target. BPM
        # offsets cancel. Use the saved nominal response/SVD and actual 5D CO.
        kw = dict(self.model.kw, only_orbit=True)
        kw.pop('coupling_edw_teng')
        tw = self.line.twiss(**kw)
        first = self.errors(tw)
        threshold = {p:max(2e-11, first[p]*1e-3) for p in first}
        for iteration in range(10):
            errors = self.errors(tw)
            if all(errors[p] <= threshold[p] for p in errors):
                break
            for plane,data in self.planes.items():
                residual = tw[plane][data['indices']]-self.base[plane][data['indices']]
                weights = data['target_weights']
                s = data['s']
                inv = np.where(s>s[0]*1e-8, 1/s, 0.)
                step = -data['knob_weights']*(data['Vh'].T @ (inv*(data['U'].T @ (weights*residual))))
                values = np.array(self.line.get(data['knobs']),float)
                self.line.set(data['knobs'],values+step)
            tw = self.line.twiss(co_guess=tw.particle_on_co, **kw)
        return dict(iterations=iteration, before=first, after=self.errors(tw), threshold=threshold)

    def both(self):
        rows = []
        for iteration in range(5):
            orbit = self.orbit()
            tw = self.model.twiss()
            residual = np.array([tw.qx-self.base.qx, tw.qy-self.base.qy])
            rows.append(dict(orbit=orbit, tune_error=residual.tolist()))
            if max(abs(residual)) < 2e-9:
                return tw, rows
            self.line.set(self.tune_knobs,np.array(self.line.get(self.tune_knobs))-np.linalg.solve(self.tune_jac,residual))
        # Measure after the final change, rather than reporting stale optics.
        orbit = self.orbit()
        tw = self.model.twiss()
        rows.append(dict(orbit=orbit,tune_error=[float(tw.qx-self.base.qx),float(tw.qy-self.base.qy)]))
        return tw, rows


def orbit_response_data(reference_dir):
    cache = Path(reference_dir)/GLOBAL_RESPONSES/'optics_000'
    metadata = json.loads((cache/'responses.json').read_text())
    result = {}
    for plane in 'xy':
        name = 'orbit_'+plane
        layout = metadata[name]['layout']
        result[plane] = dict(names=[s.split('@',1)[1] for s in layout['rows']], knobs=layout['columns'],
            target_weights=np.asarray(layout['target_weights']), knob_weights=np.asarray(layout['knob_weights']),
            **{key:np.load(cache/f'{name}_{key}.npy',mmap_mode='r') for key in ['U','s','Vh']})
    return result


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
        tw, iterations = self.feedback.both()
        final = iterations[-1]
        orbit_error = max(final['orbit']['after'].values())
        tune_error = max(abs(v) for v in final['tune_error'])
        # Numerical tune derivatives have a few 1e-9 of noise on this lattice.
        if orbit_error > 1e-9 or tune_error > 1e-7:
            raise RuntimeError(f'Inner correction failed: orbit RMS={orbit_error:g}, tune error={tune_error:g}')
        self.last_twiss, self.last_feedback = tw, final
        return self.model.vector(tw,self.stage)


def make_evaluation(model, stage, feedback, settings):
    if stage == 'chromatic_coupling_dispersion':
        from ip_joint_correction import JointEvaluation
        return JointEvaluation(model, feedback, settings)
    return Evaluation(model, stage, feedback)


def measure_response(evaluation, values, scales, directory, settings, report):
    if settings.response_workers == 1:
        return ip_response.measure(evaluation.set, evaluation.evaluate, values, scales, report=report)
    from ip_response_workers import measure_parallel
    return measure_parallel(evaluation, values, scales, directory, settings, report)


def prepare_ip_responses(reference_dir, *, settings=None, allow_build=True, progress_callback=None, joint=False):
    event = progress_callback or globals()['event']
    settings = settings or IPSettings()
    if joint and not settings.momentum_offsets:
        raise ValueError('Joint correction requires off-momentum response rows')
    nominal = nominal_model(reference_dir,settings)
    orbit_data = orbit_response_data(reference_dir)
    responses, definitions = {}, {}
    for stage in stage_names(settings, joint=joint):
        # The chromatic matrix already contains all on- and off-momentum rows.
        cache_stage = 'chromatic_coupling_dispersion' if stage == 'chromatic_dy_and_coupling' else stage
        feedback = Feedback(nominal, nominal.twiss(), orbit_data)
        if stage == 'waist':
            from ip_references import prepare_waist_response
            optimizer = build_waist_corr_optimizer(nominal, feedback, feedback.base, settings=settings)
            responses[stage], definitions[stage] = prepare_waist_response(
                optimizer, settings=settings, joint=joint, allow_build=allow_build, event=event)
            continue
        evaluator = make_evaluation(nominal, cache_stage, feedback, settings)
        spec = evaluator.spec
        if cache_stage == 'chromatic_coupling_dispersion':
            nominal.off_momentum = evaluator.base_off
        # Content-addressed caches preserve old definitions and matrices.
        path = Path(reference_dir)/'ip_responses'/ip_response.fingerprint(spec)/f'{cache_stage}.npz'
        definitions[stage] = spec
        if path.exists():
            responses[stage] = ip_response.load(path,spec)
            event(stage,'cached','Loaded nominal IP response',response_source='nominal cache')
        else:
            if not allow_build:
                raise FileNotFoundError(f'Missing compatible IP cache: {path}. Run 100c_prepare_ip_responses.py first; correction never builds nominal responses.')
            values = np.array(nominal.line.get(spec['knobs']),float)
            event(stage,'calibrating','Preparing nominal IP response',completed=0,total=len(values))
            count = [0]
            def progress(message):
                count[0] += 1
                event(stage,'calibrating',message,completed=count[0],total=len(values))
            matrix = measure_response(evaluator,values,np.array(spec['scales']),path.parent/'workers',settings,progress)
            responses[stage] = ip_response.save(path,spec,matrix)
            save_json(path.with_suffix('.json'),spec)
        if stage == 'chromatic_dy_and_coupling':
            from corr_chromatic_dy_and_coupling import rdt_response
            responses[stage] = dict(rdt_response(responses[stage], evaluator.slices),
                                    clean_off=evaluator.base_off)
    return nominal,responses,definitions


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

    def correct_ip_waist(self):
        self.waist_correction = self.correct_stage('waist')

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
        self.sequential_corrections = {}
        self.chromatic_dy_and_coupling_correction = None
        self.chromatic_optics_correction = None
        event = self.event = progress_callback or globals()['event']
        self.input_file = Path(input_file)
        settings = self.settings = settings or IPSettings()
        output = self.output = Path(output_dir)
        output.mkdir(parents=True,exist_ok=True)
        started = time.perf_counter()
        progress = self.progress = dict(status='running',input=str(input_file),history=[],settings=asdict(settings),
            scope='Cached responses: on-momentum waist, on-momentum IP coupling/dispersion, then chromatic improvement; no beam-beam')
        if waist_reference is not None:
            progress['waist_reference'] = waist_reference
        if joint_fit is not None:
            if not joint_fit.bpm_rdt_limits or not joint_fit.check_after_tune:
                raise ValueError('Joint commissioning requires BPM RDT limits and joint orbit/tune checks')
            progress.update(scope='Waist and simultaneous on- and off-momentum Dy and coupling correction',
                            joint_fit=asdict(joint_fit))
        save_json(output/'progress.json',progress)
        try:
            if prepared is None:
                prepared = prepare_ip_responses(reference_dir, settings=settings, allow_build=False,
                    progress_callback=event, joint=joint_fit is not None)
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
            if joint_fit is not None:
                final_metrics, failures = self.correct_chromatic_dy_and_coupling(joint_fit)
            else:
                for stage in stage_names(settings)[1:]:
                    evaluation = self.correct_stage(stage)
                    if evaluation is None:
                        break
                    self.sequential_corrections[stage] = evaluation
                line.to_json(result)
                check=xt.load(result,with_progress=False);check.build_tracker()
                check.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK=False
                check.configure_radiation(model='mean')
                final=check.twiss(**model.kw)
                final_metrics = model.metrics(final)
                failures = settings.acceptance_failures(final_metrics)
                evaluation = self.sequential_corrections.get('chromatic_coupling_dispersion')
                if evaluation is not None:
                    # Check the saved machine, including its off-energy optics.
                    from copy import copy
                    evaluation = copy(evaluation)
                    evaluation.model = Model(check, nominal.ref, nominal.kw, reference_dir)
                    evaluation.last_twiss = final
                    evaluation.last_off = evaluation.off_twiss(final)
                    failures += [f for f in evaluation.acceptance() if f.startswith('Off-')]
                    final_metrics['off_momentum'] = evaluation.metrics()['off_momentum']
            accepted = not failures and not progress.get('issues') and all(row['target_met'] for row in progress['history'])
            progress.update(status='completed' if accepted or joint_fit is not None else 'incomplete',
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

    def correct_stage(self, stage):
        """Take the preservation targets from the actual stage entrance."""
        model, settings = self.model, self.settings
        line = model.line
        progress, event, output = self.progress, self.event, self.output
        stage_started = time.perf_counter()
        if stage == 'chromatic_coupling_dispersion' and settings.acceptance_failures(model.metrics(model.twiss())):
            row = dict(stage=stage, status='not_run', stop_reason='on_momentum_targets_unmet',
                target_met=False, accepted_steps=0, response_source='nominal cache', iterations=[],
                elapsed_s=0., metrics=model.metrics(model.twiss()))
            progress['history'].append(row)
            event(stage,'incomplete','Chromatic stage skipped: on-momentum restoration is incomplete',**{k:v for k,v in row.items() if k not in ('stage','status')})
            return None
        spec = self.definitions[stage]
        stage_baseline = model.twiss()
        feedback = Feedback(model,stage_baseline,self.orbit_data)
        response = self.responses[stage]
        if stage == 'waist':
            optimizer = build_waist_corr_optimizer(model, feedback, self.initial, settings=settings)
            optimizer.set_response(response)
            if ([v.step for v in optimizer.vary] != spec['steps']
                    or line.metadata['commissioning']['fixed_taper_sha256'] != spec['taper']
                    or model.kw['delta0'] != spec['delta0']
                    or model.kw['radiation_method'] != spec['radiation_method']):
                raise ValueError('Actual waist probe settings differ from the cache')
            evaluation = optimizer.measurement
            evaluation.spec = spec
            target = None  # The optimizer owns the physical targets.
        else:
            evaluation = make_evaluation(model,stage,feedback,settings)
            if evaluation.spec != spec:
                raise ValueError(f'Actual machine and cache definitions differ: {stage}')
            target = evaluation.target if hasattr(evaluation,'target') else model.target(self.initial,stage)
        knobs,scales = spec['knobs'],np.asarray(spec['scales'])
        values = np.array(line.get(knobs),float)
        check = dict(skipped=True, reason='Cached-only mode: no directional probes', passed=None)
        if settings.check_directions:
            # Compare both directions in the same units used by the fit.
            matrix = response['matrix']
            evaluate = evaluation.evaluate
            if stage == 'waist':
                matrix = optimizer.response.svd.matrix
                def evaluate():
                    return optimizer.weighted_residual(evaluation.run())
            check = ip_response.check(matrix,evaluation.set,evaluate,values,scales,
                directions=settings.check_directions,tolerance=settings.response_tolerance)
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
            count=[0]
            def notify(message):
                count[0]+=1
                event(stage,'calibrating',message,completed=count[0],total=len(knobs),response_source='measured on seed')
            if stage == 'waist':
                matrix = measure_waist_response(optimizer)
            else:
                matrix=measure_response(evaluation,current,scales,output/f'{stage}_workers',settings,notify)
            metadata=dict(spec,provenance=dict(reason=reason,values=current.tolist(),
                input_sha256=hashlib.sha256(self.input_file.read_bytes()).hexdigest()))
            return ip_response.save(output/f'{stage}_measured_response.npz',metadata,matrix)
        if check.get('passed') is False and settings.allow_measured_fallback:
            response=fallback(values,'Nominal directional check failed');measured=True
            if stage == 'waist':
                optimizer.set_response(response['matrix'])
        def report_iteration(item):
            item.setdefault('fit_method', 'standard')
            row['iterations'].append(item)
            save_json(output/'progress.json',progress)
            event(stage,'correcting','IP correction trial evaluated',response_source=row['response_source'],**item)
        if stage == 'chromatic_coupling_dispersion':
            from ip_joint_correction import correct_joint_stage
            outcome = correct_joint_stage(evaluation,response,values,scales,
                settings=settings,measured=measured,fallback=fallback,report=report_iteration)
        else:
            outcome = correct_stage(evaluation,response,values,scales,target,
                settings=settings,measured=measured,fallback=fallback,
                target_met=lambda metrics: settings.targets_met(stage,metrics),
                report=report_iteration)
            if (stage == 'coupling_dispersion' and settings.cached_restart
                    and not outcome['target_met'] and not outcome['measured']):
                from ip_cached_restart import restart_stage
                event(stage,'correcting','Restarting cached IP fit from best candidate',
                      response_source=row['response_source'],fit_method='cached_restart')
                outcome = restart_stage(evaluation,response,values,scales,outcome,
                    baseline=stage_baseline,settings=settings,output=output,
                    report=report_iteration)
        u = outcome.pop('u')
        metrics = outcome['metrics']
        row.update(outcome)
        row['elapsed_s'] = time.perf_counter()-stage_started
        line.to_json(output/f'after_{stage}.json.gz')
        save_json(output/f'{stage}_trims.json',{k:dict(before=float(a),after=float(b)) for k,a,b in zip(knobs,values,values+u*scales)})
        save_json(output/'progress.json',progress)
        event(stage,'completed' if outcome['target_met'] else 'incomplete',f"IP stage finished: {outcome['stop_reason']}",
              response_source=row['response_source'],**outcome)
        return evaluation
