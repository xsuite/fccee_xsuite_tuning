"""On-momentum IP waist/coupling correction with reusable responses and orbit feedback."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import logging
import re
import time

import numpy as np
import xtrack as xt

from machine_preparation import prepare_machine
from radiation_tools import prepare_radiating_line, STEPS_R_MATRIX, save_json
import ip_response_cache as ip_response
from ip_correction_steps import correct_stage

IPS = ['ipa', 'ipd', 'ipg', 'ipj']
STAGES = ['waist', 'coupling_dispersion']
logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class IPSettings:
    start: str = 'inj_kick1.1.p'
    max_iterations: int = 6
    check_directions: int = 3
    response_tolerance: float = .2
    minimum_relative_improvement: float = 1e-4
    waist_alpha_tolerance: float = .01
    waist_beta_relative_tolerance: float = .005

    def targets_met(self, stage, metrics):
        # These are the waist residual scales used by Model.blocks. Coupling
        # keeps its existing objective-based stopping rule.
        return (stage == 'waist'
                and metrics['max_ip_alpha'] <= self.waist_alpha_tolerance
                and metrics['max_ip_beta_relative_error'] <= self.waist_beta_relative_tolerance)


def event(stage, status, message, **data):
    logger.info(message, extra={'event':'ip_progress', 'progress':dict(stage=stage,status=status,message=message,**data)})


def plan_ip_correction():
    logger.info('On-momentum IP correction planned', extra={'event':'ip_planned','progress':dict(stage_names=STAGES)})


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
                        ('bpm_dy', tw.dy[self.obs], 1e-4*self.norm)])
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
            elif name.startswith('ip_') or 'f1001' in name or 'f1010' in name:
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
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()+Path(ip_response.__file__).read_bytes()).hexdigest(),
            xtrack_version=xt.__version__, radiation='mean', method='6d', delta='synchronous only',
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
        # the actual 6D tune and orbit; no seed-specific tune calibration.
        self.tune_jac = np.load(model.reference_dir / 'global_responses/optics_000/tunes_matrix.npy')

    def reset(self):
        self.line.set(self.names,self.original)

    def errors(self, tw):
        return {p:float(np.sqrt(np.mean((tw[p][d['indices']]-self.base[p][d['indices']])**2)))
                for p,d in self.planes.items()}

    def orbit(self):
        # Restore the existing BPM orbit, not a new zero-orbit target. BPM
        # offsets cancel. Use the saved nominal response/SVD and actual 6D CO.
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
    cache = Path(reference_dir)/'global_responses/optics_000'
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
    line = prepare_machine(reference, seed=12345, start=settings.start)
    line['on_errors'] = 0.
    line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    orbit = line.twiss4d(chrom=False)
    line.configure_radiation(model='mean')
    line.compensate_radiation_energy_loss(co_guess=orbit.particle_on_co)
    kw = dict(method='6d',radiation_method='full',chrom=False,coupling_edw_teng=True,steps_R_matrix=STEPS_R_MATRIX)
    tw = line.twiss(**kw)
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


def prepare_ip_responses(reference_dir, *, settings=None):
    settings = settings or IPSettings()
    nominal = nominal_model(reference_dir,settings)
    orbit_data = orbit_response_data(reference_dir)
    responses, definitions = {}, {}
    for stage in STAGES:
        spec = nominal.definitions(stage)
        path = Path(reference_dir)/'ip_responses'/f'{stage}.npz'
        definitions[stage] = spec
        if path.exists():
            responses[stage] = ip_response.load(path,spec)
            event(stage,'cached','Loaded nominal IP response',response_source='nominal cache')
            continue
        feedback = Feedback(nominal,nominal.twiss(),orbit_data)
        evaluator = Evaluation(nominal,stage,feedback)
        values = np.array(nominal.line.get(spec['knobs']),float)
        event(stage,'calibrating','Preparing nominal IP response',completed=0,total=len(values))
        count = [0]
        def progress(message):
            count[0] += 1
            event(stage,'calibrating',message,completed=count[0],total=len(values))
        matrix = ip_response.measure(evaluator.set,evaluator.evaluate,values,np.array(spec['scales']),report=progress)
        responses[stage] = ip_response.save(path,spec,matrix)
        save_json(path.with_suffix('.json'),spec)
    return nominal,responses,definitions


def run_ip_correction(input_file, output_dir, reference_dir, *, settings=None):
    settings = settings or IPSettings()
    output = Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    started = time.perf_counter()
    progress = dict(status='running',input=str(input_file),history=[],scope='On momentum, no beam-beam; inner orbit/tune restoration')
    save_json(output/'progress.json',progress)
    try:
        nominal,responses,definitions = prepare_ip_responses(reference_dir,settings=settings)
        line,_ = prepare_radiating_line(input_file,'Global-corrected machine',start=settings.start)
        model = Model(line,nominal.ref,nominal.kw,reference_dir)
        initial = model.twiss()
        progress['before'] = model.metrics(initial)
        orbit_data = orbit_response_data(reference_dir)
        for stage in STAGES:
            spec = definitions[stage]
            if model.definitions(stage) != spec:
                raise ValueError(f'Actual machine and cache definitions differ: {stage}')
            feedback = Feedback(model,model.twiss(),orbit_data)
            evaluation = Evaluation(model,stage,feedback)
            knobs,scales = spec['knobs'],np.asarray(spec['scales'])
            values = np.array(line.get(knobs),float)
            target = model.target(initial,stage)
            response = responses[stage]
            check = ip_response.check(response['matrix'],evaluation.set,evaluation.evaluate,values,scales,
                directions=settings.check_directions,tolerance=settings.response_tolerance)
            row = dict(stage=stage,nominal_response_check=check,response_source='nominal cache',iterations=[])
            progress['history'].append(row)
            event(stage,'correcting','IP response check complete',response_check=check,response_source=row['response_source'])
            measured = False
            def fallback(current,reason):
                row['fallback_reason'] = reason
                row['response_source'] = 'measured on seed'
                save_json(output/'progress.json',progress)
                event(stage,'calibrating',reason,completed=0,total=len(knobs),
                      response_source=row['response_source'])
                count=[0]
                def notify(message):
                    count[0]+=1
                    event(stage,'calibrating',message,completed=count[0],total=len(knobs),response_source='measured on seed')
                matrix=ip_response.measure(evaluation.set,evaluation.evaluate,current,scales,report=notify)
                metadata=dict(spec,provenance=dict(reason=reason,values=current.tolist(),
                    input_sha256=hashlib.sha256(Path(input_file).read_bytes()).hexdigest()))
                return ip_response.save(output/f'{stage}_measured_response.npz',metadata,matrix)
            if not check['passed']:
                response=fallback(values,'Nominal directional check failed');measured=True
            def report_iteration(item):
                row['iterations'].append(item)
                save_json(output/'progress.json',progress)
                event(stage,'correcting','IP correction trial evaluated',response_source=row['response_source'],**item)
            outcome = correct_stage(evaluation,response,values,scales,target,
                settings=settings,measured=measured,fallback=fallback,
                target_met=lambda metrics: settings.targets_met(stage,metrics),
                report=report_iteration)
            u = outcome.pop('u')
            metrics = outcome['metrics']
            row.update(outcome)
            line.to_json(output/f'after_{stage}.json.gz')
            save_json(output/f'{stage}_trims.json',{k:dict(before=float(a),after=float(b)) for k,a,b in zip(knobs,values,values+u*scales)})
            save_json(output/'progress.json',progress)
            event(stage,'completed',f"IP stage finished: {outcome['stop_reason']}",
                  response_source=row['response_source'],**outcome)
        result=output/'corrected_machine.json.gz'
        line.to_json(result)
        check=xt.load(result,with_progress=False);check.build_tracker()
        check.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK=False
        check.configure_radiation(model='mean')
        final=check.twiss(**model.kw)
        progress.update(status='completed',after=model.metrics(final),output=str(result),elapsed_s=time.perf_counter()-started,
            synchrobetatron_tune_residual=float(final.qx-int(nominal.ref.qx)-2.2*abs(final.qs)))
        save_json(output/'progress.json',progress)
        logger.info('IP correction completed',extra={'event':'ip_finished','progress':progress})
        return result,progress
    except Exception as exc:
        progress.update(status='failed',error=repr(exc),elapsed_s=time.perf_counter()-started)
        save_json(output/'progress.json',progress)
        logger.exception('IP correction failed; global-corrected input retained',extra={'event':'ip_finished','progress':progress})
        raise
