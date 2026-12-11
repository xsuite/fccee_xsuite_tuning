"""Guarded, model-based off-momentum phase/dispersion/tune correction.

Work on an independent line and transfer only accepted existing trim values.
The hybrid response checks analytical off-momentum quadrupole blocks against
numerical directions and falls back per momentum point when needed.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.linalg as sla
import xtrack as xt

from post_correction_checks import STEPS_R_MATRIX
from response_builders import normal_quadrupole_response

logger = logging.getLogger(__name__)


@dataclass
class OffMomentumSettings:
    offsets: tuple = (-.010, -.005, 0., .005, .010)
    ips: tuple = ('ipa', 'ipd', 'ipg', 'ipj')
    start: str = 'septum.p'
    ir_half_length: float = 500.
    max_iterations: int = 14
    gains: tuple = (1., .5, .25, .125, .0625, .03125)
    response_mode: str = 'hybrid'
    response_step: float = .01
    analytical_tolerance: float = .2
    regularization: float = 1e-5
    minimum_improvement: float = 1e-5
    tune_tolerance: float = 1e-5
    chromaticity_tolerance: float = .1
    coupling_limit: float = 3e-4
    orbit_change_limit: float = 5e-6
    beta_change_limit: float = .005
    phase_change_limit: float = 1e-4
    dx_change_limit: float = .0002

    def validate(self):
        if self.response_mode not in ('hybrid', 'numerical'):
            raise ValueError('response_mode must be hybrid or numerical')
        ds = np.asarray(self.offsets)
        if (len(ds) < 3 or not np.isfinite(ds).all() or 0. not in ds
                or len(set(ds)) != len(ds) or not np.any(ds < 0) or not np.any(ds > 0)):
            raise ValueError('offsets must be unique, finite and include zero and both signs')
        self.offsets = tuple(float(d) for d in ds)
        if self.max_iterations < 1 or not self.ips:
            raise ValueError('Require positive iteration count and IP names')
        for key, value in asdict(self).items():
            if isinstance(value, float) and (not np.isfinite(value) or value <= 0):
                raise ValueError(f'{key} must be finite and positive')
        if not self.gains or any(not 0 < gain <= 1 for gain in self.gains):
            raise ValueError('gains must lie in (0, 1]')


def publish(event, **data):
    logger.info(data.get('message', event.replace('_', ' ')),
                extra={'event': event, 'progress': data})


def plan_off_momentum_correction():
    publish('off_momentum_planned', message='Off-momentum optics correction planned')


def save_report(path, report):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False,
        default=lambda value: value.tolist()) + '\n')
    temporary.replace(path)


def phase_advances(twiss, indices, plane):
    phase = twiss['mu' + plane][indices]
    return np.diff(np.r_[phase, phase[0] + twiss['q' + plane]])


def twiss_at(line, delta, seed=None):
    kwargs = dict(delta0=float(delta), chrom=(delta == 0.), delta_chrom=2e-4,
                  steps_R_matrix=STEPS_R_MATRIX)
    kwargs.update(co_search_at='ipd') if seed is None else kwargs.update(co_guess=seed.particle_on_co)
    try:
        twiss = line.twiss4d(**kwargs)
    except xt.twiss.ClosedOrbitSearchError:
        if seed is not None:
            raise
        # An IP-based zero guess can fail even when a closed orbit exists.
        # Retry at the analysis start, as in the post-correction momentum scan.
        publish('off_momentum_progress', phase='reference',
                message=f'Retrying closed-orbit search at the analysis start (delta={delta:+.4%})')
        kwargs['co_search_at'] = None
        twiss = line.twiss4d(**kwargs)
    keys = ['qx', 'qy', 'c_minus'] + (['dqx', 'dqy', 'ddqx', 'ddqy'] if delta == 0 else [])
    if not np.isfinite([twiss[key] for key in keys]).all():
        raise ValueError(f'Nonfinite optics at delta={delta}')
    return twiss


class OffMomentumProblem:
    def __init__(self, line, settings, report, save):
        self.line, self.settings, self.report, self.save = line, settings, report, save
        line.twiss_default.clear()
        line.cycle(name_first_element=settings.start, inplace=True)
        line.configure_radiation(model=None)
        line.build_tracker()
        line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = True
        circuits = line.metadata['correction_knobs']
        switches = {knob: float(line[knob]) for group, knob in circuits['switches'].items()
                    if group != 'nonlinear'}
        try:
            line.set(dict.fromkeys(switches, 0.))
            self.refs = self.grid('Clean reference')
        finally:
            line.set(switches)
        self.base = self.grid('Corrected machine')
        b0 = self.base[0.]
        self.all_idx = np.sort(b0.rows.indices[circuits['orbit']['x']['monitors']])
        def distance(positions):
            return np.min([np.minimum(abs(positions-b0['s', ip]),
                           b0.line_length-abs(positions-b0['s', ip])) for ip in settings.ips], axis=0)
        selected = set(self.all_idx[::24])
        selected.update(self.all_idx[distance(b0.s[self.all_idx]) < settings.ir_half_length])
        self.idx = np.array(sorted(selected))
        self.ip_idx = b0.rows.indices[list(settings.ips)]
        quads = circuits['optics']['quadrupoles']
        qi = b0.rows.indices[quads]
        choose = np.flatnonzero(distance(b0.s[qi]) < settings.ir_half_length)
        if not len(choose):
            raise ValueError('No existing IR quadrupole trims selected')
        self.quads = [quads[i] for i in choose]
        self.knobs = ([circuits['optics']['knobs'][i] for i in choose]
                      + circuits['tunes']['knobs'] + circuits['chromaticity']['knobs'])
        self.nq = len(choose)
        beta = np.maximum(b0.betx[qi[choose]], b0.bety[qi[choose]])
        lengths = np.array([line[name].length for name in self.quads])
        self.scales = np.r_[.01/(beta*lengths), np.full(len(circuits['tunes']['knobs']), 1e-7),
                            np.full(len(circuits['chromaticity']['knobs']), .001)]
        self.original = np.array(line.get(self.knobs))
        self.slices = {}
        cursor = 0
        for d in settings.offsets:
            size = len(self.core(self.base[d], d))
            self.slices[d] = slice(cursor, cursor+size)
            cursor += size
        self.constraints_slice = slice(cursor, None)
        self.v0 = self.vector(self.base)
        self.initial = self.metrics(self.base)
        report.update(knobs=self.knobs, initial_knobs=self.original.tolist(),
                      parameter_scales=self.scales.tolist(), initial=self.initial,
                      fit_bpms=len(self.idx), validation_bpms=len(self.all_idx))
        save()

    def progress(self, phase, message, **data):
        publish('off_momentum_progress', phase=phase, message=message, **data)

    def grid(self, title):
        self.progress('reference', f'{title}: on-momentum optics')
        zero = twiss_at(self.line, 0.)
        result = {0.: zero}
        for sign in (-1, 1):
            tw, current = zero, 0.
            for target in sorted([d for d in self.settings.offsets if d*sign > 0], key=abs):
                while abs(target-current) > 1e-12:
                    d = current + sign*min(.0005, abs(target-current))
                    self.progress('reference', f'{title}: delta={d:+.4%}')
                    candidate = twiss_at(self.line, d, tw)
                    if max(abs(candidate.qx-tw.qx), abs(candidate.qy-tw.qy)) > .25:
                        raise ValueError('Discontinuous tune branch')
                    tw, current = candidate, d
                result[target] = tw
        return result

    def core(self, t, delta):
        r = self.refs[delta]
        if delta != 0.:
            # Same observable types as the on-momentum phase-optics correction.
            ii, n = self.idx, len(self.idx)
            blocks = [(phase_advances(t, ii, p)-phase_advances(r, ii, p))
                      / (.002*np.sqrt(n)) for p in 'xy']
            blocks.extend([(t.dx[ii]-r.dx[ii])/(.01*np.sqrt(n)),
                           np.array([t.qx-r.qx, t.qy-r.qy])/.005])
            return np.concatenate(blocks)

        # Keep the nominal optics constraints unchanged.
        ii = self.all_idx
        n = len(ii)
        beta_tol, phase_tol, dx_tol, tune_tol, weight = .005, 1e-4, .0002, 1e-5, 10.
        blocks = []
        for p in 'xy':
            blocks.extend([weight*(t['bet'+p][ii]/r['bet'+p][ii]-1)/(beta_tol*np.sqrt(n)),
                weight*(phase_advances(t, ii, p)-phase_advances(r, ii, p))/(phase_tol*np.sqrt(n)),
                (t['bet'+p][self.ip_idx]/r['bet'+p][self.ip_idx]-1)/
                    (.01*np.sqrt(len(self.ip_idx)))])
        blocks.extend([weight*(t.dx[ii]-r.dx[ii])/(dx_tol*np.sqrt(n)),
                       weight*np.array([t.qx-r.qx, t.qy-r.qy])/tune_tol])
        return np.concatenate(blocks)

    def vector(self, tws):
        blocks = [self.core(tws[d], d) for d in self.settings.offsets]
        t, b, r = tws[0.], self.base[0.], self.refs[0.]
        ii = self.all_idx
        n = len(ii)
        blocks.append(10*np.array([t.dqx-r.dqx, t.dqy-r.dqy])/.1)
        blocks.extend((t[p][ii]-b[p][ii])/(5e-6*np.sqrt(n)) for p in 'xy')
        blocks.append((t.dy[ii]-b.dy[ii])/(1e-4*np.sqrt(n)))
        for key in ('f1001', 'f1010'):
            value = (t[key][ii]-b[key][ii])/(1e-3*np.sqrt(n))
            blocks.extend([value.real, value.imag])
        blocks.append(np.array([t.c_minus_re_0-b.c_minus_re_0, t.c_minus_im_0-b.c_minus_im_0])/3e-5)
        vector = np.concatenate(blocks)
        if not np.isfinite(vector).all():
            raise ValueError('Nonfinite correction residual')
        return vector

    def metrics(self, tws):
        out = {}
        ii = self.all_idx
        for d, t in tws.items():
            r, b = self.refs[d], self.base[d]
            m = {key: float(t[key]) for key in ('qx', 'qy', 'c_minus')}
            if d == 0:
                m.update({key: float(t[key]) for key in ('dqx', 'dqy', 'ddqx', 'ddqy')})
            for p in 'xy':
                rms = lambda value: float(np.sqrt(np.mean(value**2)))
                m['tune_error_'+p] = float(t['q'+p]-r['q'+p])
                m['beta_beating_rms_'+p] = rms(t['bet'+p][ii]/r['bet'+p][ii]-1)
                m['beta_change_rms_'+p] = rms(t['bet'+p][ii]/b['bet'+p][ii]-1)
                m['phase_error_rms_'+p] = rms(phase_advances(t, ii, p)-phase_advances(r, ii, p))
                m['phase_change_rms_'+p] = rms(phase_advances(t, ii, p)-phase_advances(b, ii, p))
                m['dispersion_error_rms_'+p] = rms(t['d'+p][ii]-r['d'+p][ii])
                m['dispersion_change_rms_'+p] = rms(t['d'+p][ii]-b['d'+p][ii])
                m['orbit_change_rms_'+p] = rms(t[p][ii]-b[p][ii])
            m['ip_beta'] = {ip: {p: float(t['bet'+p, ip]/r['bet'+p, ip]-1) for p in 'xy'}
                            for ip in self.settings.ips}
            out[str(d)] = m
        return out

    def violations(self, metrics):
        z, b, r, s = metrics['0.0'], self.initial['0.0'], self.refs[0.], self.settings
        failed = []
        if z['c_minus'] > s.coupling_limit:
            failed.append('on-momentum coupling')
        for names, tol, label in [(('qx', 'qy'), s.tune_tolerance, 'tunes'),
                                   (('dqx', 'dqy'), s.chromaticity_tolerance, 'chromaticities')]:
            if max(abs(z[key]-float(r[key])) for key in names) > tol:
                failed.append(label)
        for p in 'xy':
            for field, limit in [('orbit', s.orbit_change_limit), ('beta', s.beta_change_limit),
                                 ('phase', s.phase_change_limit)]:
                if z[field+'_change_rms_'+p] > limit:
                    failed.append(field+' '+p)
        if z['dispersion_change_rms_x'] > s.dx_change_limit:
            failed.append('horizontal dispersion')
        if z['dispersion_error_rms_y'] > b['dispersion_error_rms_y']*1.2:
            failed.append('vertical dispersion')
        return failed

    def analytic_core(self, delta):
        t = self.base[delta]
        names = list(t.name[self.idx])
        matrix, _ = normal_quadrupole_response(self.line, t, self.quads,
            [], [], names, phase_at=names)
        # Builder order: phase x/y, horizontal dispersion, then the two tunes.
        n = len(names)
        weights = np.r_[np.full(2*n, 1/(.002*np.sqrt(n))),
                        np.full(n, 1/(.01*np.sqrt(n))), np.full(2, 1/.005)]
        return matrix*weights[:, None]*self.scales[:self.nq]

    def calibrate(self):
        J = np.zeros((len(self.v0), len(self.knobs)))
        modes = {str(d): 'numerical' for d in self.settings.offsets}
        hybrid = self.settings.response_mode == 'hybrid'
        fallback = set()
        if hybrid:
            for d in self.settings.offsets:
                if d:
                    try:
                        block = self.analytic_core(d)
                        if not np.isfinite(block).all():
                            raise ValueError('Nonfinite analytical response')
                        J[self.slices[d], :self.nq] = block
                        modes[str(d)] = 'analytical'
                    except (ValueError, RuntimeError, ArithmeticError) as err:
                        fallback.add(d)
                        self.report['response_checks'].append(dict(delta=d, error=str(err)))
        def numerical(columns, offsets, title):
            h = self.settings.response_step
            for count, j in enumerate(columns, 1):
                ds = offsets(j)
                try:
                    self.line[self.knobs[j]] = self.original[j]+h*self.scales[j]
                    plus = dict(self.base)
                    plus.update({d: twiss_at(self.line, d, self.base[d]) for d in ds})
                    vp = self.vector(plus)
                    derivative = (vp-self.v0)/h
                    if j % 32 == 0 or j >= self.nq:
                        self.line[self.knobs[j]] = self.original[j]-h*self.scales[j]
                        minus = dict(self.base)
                        minus.update({d: twiss_at(self.line, d, self.base[d]) for d in ds})
                        derivative = (vp-self.vector(minus))/(2*h)
                    for d in ds:
                        J[self.slices[d], j] = derivative[self.slices[d]]
                    if 0. in ds:
                        J[self.constraints_slice, j] = derivative[self.constraints_slice]
                finally:
                    self.line[self.knobs[j]] = self.original[j]
                self.progress('response', f'{title}: {count}/{len(columns)}',
                              completed=count, total=len(columns), unit='knobs', response_modes=modes)
        numerical(list(range(len(self.knobs))),
            lambda j: [0.] if hybrid and j < self.nq else self.settings.offsets, 'Calibrating response')
        if not np.isfinite(J).all():
            raise ValueError('Nonfinite correction response')
        if hybrid:
            _, _, vh = sla.svd(J[:, :self.nq], full_matrices=False, check_finite=False)
            directions = [vh[0], vh[min(1, len(vh)-1)], np.random.default_rng(1977).normal(size=self.nq)]
            # Weak response modes can dominate the fit despite agreement on
            # leading singular vectors. Check the intended correction too.
            fit_direction = self.correction_step(J, self.v0)[:self.nq]
            if np.max(abs(fit_direction)) > 0:
                directions.append(fit_direction)
            for number, direction in enumerate(directions, 1):
                direction = direction/max(abs(direction))
                h = self.settings.response_step
                try:
                    values = self.original.copy()
                    values[:self.nq] += h*self.scales[:self.nq]*direction
                    self.line.set(self.knobs, values)
                    plus = {d: self.core(twiss_at(self.line, d, self.base[d]), d)
                            for d in self.settings.offsets if d}
                    values[:self.nq] -= 2*h*self.scales[:self.nq]*direction
                    self.line.set(self.knobs, values)
                    for d in plus:
                        measured = (plus[d]-self.core(twiss_at(self.line, d, self.base[d]), d))/(2*h)
                        predicted = J[self.slices[d], :self.nq]@direction
                        error = float(np.linalg.norm(predicted-measured)/max(np.linalg.norm(measured), 1e-15))
                        if not np.isfinite(error):
                            raise ValueError('Nonfinite response validation')
                        self.report['response_checks'].append(dict(direction=number, delta=d, relative_error=error))
                        if error > self.settings.analytical_tolerance:
                            fallback.add(d)
                except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
                    fallback.update(d for d in self.settings.offsets if d)
                    self.report['response_checks'].append(dict(direction=number, error=str(err)))
                finally:
                    self.line.set(self.knobs, self.original)
                self.progress('response', f'Checking analytical response: direction {number}/{len(directions)}',
                              completed=number, total=len(directions), unit='directions')
            if fallback:
                for d in fallback:
                    modes[str(d)] = 'numerical_fallback'
                numerical(list(range(self.nq)), lambda j: sorted(fallback), 'Calibrating fallback response')
        self.report['response_modes'] = modes
        if not np.isfinite(J).all():
            raise ValueError('Nonfinite correction response')
        self.save()
        return J

    def correction_step(self, J, vector):
        u, singular, vh = sla.svd(J, full_matrices=False, check_finite=False)
        if singular[0] <= 0:
            return np.zeros(J.shape[1])
        reg = singular[0]*self.settings.regularization
        step = -(vh.T@((singular/(singular**2+reg**2))*(u.T@vector)))
        return step*min(1., 1./max(float(max(abs(step))), 1e-30))

    def solve(self, folder):
        J = self.calibrate()
        np.savez_compressed(folder/'response.npz', response=J, initial_vector=self.v0,
            knobs=self.knobs, initial_knobs=self.original, parameter_scales=self.scales)
        current, accepted, v = self.original.copy(), dict(self.base), self.v0.copy()
        self.report.update(initial_objective=float(v@v), accepted_iterations=0)
        for iteration in range(self.settings.max_iterations):
            self.progress('optimizing', f'Computing correction step {iteration+1}',
                          completed=iteration, total=self.settings.max_iterations, unit='iterations')
            step = self.correction_step(J, v)
            if not np.any(step):
                self.report['stop_reason'] = 'zero_response'
                break
            record = dict(iteration=iteration+1, old_objective=float(v@v), trials=[])
            success = False
            for gain in self.settings.gains:
                self.progress('optimizing', f'Iteration {iteration+1}: checking gain {gain:g}',
                              completed=iteration, total=self.settings.max_iterations, unit='iterations')
                self.line.set(self.knobs, current+gain*self.scales*step)
                trial_record = dict(gain=gain)
                try:
                    trial = {d: twiss_at(self.line, d, accepted[d]) for d in self.settings.offsets}
                    vn = self.vector(trial)
                    cost = float(vn@vn)
                    metrics = self.metrics(trial)
                    guards = self.violations(metrics)
                    trial_record.update(objective=cost, failed_guards=guards)
                    if not guards and cost < float(v@v)*(1-self.settings.minimum_improvement):
                        dx = gain*step
                        J += np.outer(vn-v-J@dx, dx)/(dx@dx)
                        current += gain*self.scales*step
                        accepted, v, success = trial, vn, True
                        trial_record['accepted'] = True
                        self.report['accepted_iterations'] += 1
                except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
                    trial_record['error'] = f'{type(err).__name__}: {err}'
                record['trials'].append(trial_record)
                publish('off_momentum_iteration', iteration=iteration+1, gain=gain, accepted=success,
                    objective=trial_record.get('objective'), retained_objective=float(v@v),
                    failed_guards=trial_record.get('failed_guards', []), error=trial_record.get('error'),
                    metrics=self.metrics(accepted), message=f'Off-momentum step {iteration+1}: '
                        + ('accepted' if success else 'rejected')+f' (gain {gain:g})')
                if success:
                    break
            self.line.set(self.knobs, current)
            self.report['iterations'].append(record)
            self.report.update(final=self.metrics(accepted), final_knobs=current.tolist(), final_objective=float(v@v))
            self.save()
            if not success:
                self.report['stop_reason'] = 'no_acceptable_step'
                break
        else:
            self.report['stop_reason'] = 'iteration_limit'
        self.report.update(final=self.metrics(accepted), final_knobs=current.tolist(), final_objective=float(v@v))
        return self.knobs, current


def run_off_momentum_correction(line, output_dir, *, settings=None, correction_status='completed'):
    """Fit on a reload; transfer only accepted knobs. Failures retain the input."""
    settings = settings or OffMomentumSettings()
    settings.validate()
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    report = dict(status='in_progress', applied=False, settings=asdict(settings),
                  off_momentum_objective='bpm_phase_dispersion_tunes', iterations=[], response_checks=[])
    transfer = None
    def restore_input():
        if transfer is not None:
            line.set(*transfer)
        report['applied'] = False
        for source, target in [('initial', 'final'), ('initial_knobs', 'final_knobs'),
                               ('initial_objective', 'final_objective')]:
            if source in report:
                report[target] = report[source]

    def save():
        report['elapsed_seconds'] = perf_counter()-started
        save_report(folder/'summary.json', report)
    publish('off_momentum_started', output_dir=str(folder),
            off_momentum_objective=report['off_momentum_objective'],
            message='Starting off-momentum phase, dispersion and tune correction')
    try:
        if correction_status != 'completed':
            report.update(status='skipped', stop_reason='nominal_correction_incomplete',
                          message='Skipped: nominal correction did not complete')
            return report
        before = folder/'before_machine.json.gz'
        line.to_json(before)
        report['input_sha256'] = hashlib.sha256(before.read_bytes()).hexdigest()
        report['input'] = str(before)
        save()
        analysis = xt.load(before, with_progress=False)
        problem = OffMomentumProblem(analysis, settings, report, save)
        publish('off_momentum_progress', phase='response', baseline=problem.initial,
                initial_objective=float(problem.v0@problem.v0),
                message=f'Preparing response for {len(problem.knobs)} existing knobs')
        knobs, values = problem.solve(folder)
        if report['accepted_iterations']:
            transfer = knobs, np.array(line.get(knobs))
            line.set(knobs, values)
            report.update(status='completed', applied=True,
                message=f"Retained {report['accepted_iterations']} off-momentum correction steps")
        else:
            report.update(status='not_improved', message='No acceptable improvement; input machine retained')
    except KeyboardInterrupt:
        restore_input()
        report.update(status='interrupted', message='Interrupted; input machine retained')
        raise
    except Exception as err:
        restore_input()
        report.update(status='failed', error=f'{type(err).__name__}: {err}',
                      message='Off-momentum correction failed; input machine retained')
        logger.exception(report['message'])
    finally:
        try:
            save()
        except OSError as err:
            restore_input()
            if report['status'] != 'interrupted':
                report.update(status='failed', error=f'{type(err).__name__}: {err}',
                              message='Could not save off-momentum result; input machine retained')
            logger.exception('Could not save off-momentum summary')
        result = {key: report[key] for key in ('status', 'applied', 'stop_reason', 'message',
            'error', 'elapsed_seconds', 'accepted_iterations', 'response_modes',
            'initial_objective', 'final_objective', 'final', 'off_momentum_objective') if key in report}
        if 'initial' in report:
            result['baseline'] = report['initial']
        publish('off_momentum_finished', result=result, message=report.get('message', report['status']))
    return report
