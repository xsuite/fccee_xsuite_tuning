"""Joint chromatic IP correction, with no beam-beam in the model.

The local synchronous momentum (including the radiation sawtooth) anchors
all 5D energy offsets. The nominal matrix includes exactly the same inner
orbit/tune feedback as its directional checks and actual correction trials.
"""
import hashlib
import inspect
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

from corr_ip import Evaluation, IPS
import ip_response_cache as cache


class JointEvaluation(Evaluation):
    def __init__(self, model, feedback, settings):
        super().__init__(model, 'chromatic_coupling_dispersion', feedback)
        self.settings = settings
        self.baseline = feedback.base
        self.last_off = {}
        self.base_off = self.off_twiss(self.baseline)
        # Normalization is a fixed reference emittance, independent of BB.
        self.y_scale = .5*np.sqrt(model.ref.bety[model.ii]*settings.vertical_reference_emittance)
        self.py_scale = .5*np.sqrt(settings.vertical_reference_emittance/model.ref.bety[model.ii])
        self.layout = self.blocks(self.baseline, self.base_off)
        on_target = model.target(self.baseline, self.stage)
        targets = [on_target]
        for name, values, scale in self.layout[len(model.blocks(self.baseline, self.stage)):]:
            targets.append(values/scale if '_log_bet' in name else np.zeros(len(values)))
        self.target = np.concatenate(targets)
        self.spec.update(version=3, delta='local synchronous momentum plus fixed offsets',
            offsets=list(settings.momentum_offsets),
            vertical_reference_emittance=settings.vertical_reference_emittance,
            joint_implementation_sha256=hashlib.sha256(inspect.getsource(JointEvaluation).encode()).hexdigest(),
            blocks=[dict(name=n, length=len(v), scale=float(s)) for n,v,s in self.layout])
        self.slices = {}
        start = 0
        for name, values, scale in self.layout:
            self.slices[name] = (slice(start, start+len(values)), scale)
            start += len(values)
        self.constraints = self.make_constraints()
        self.last_vector = None

    def off_twiss(self, sync):
        return {d: self.model.line.twiss(method='5d', delta0=float(sync.delta[0])+d,
            co_guess=sync.particle_on_co, radiation_method='full', chrom=False,
            coupling_edw_teng=True, steps_R_matrix=self.model.kw['steps_R_matrix'])
            for d in self.settings.momentum_offsets}

    def blocks(self, sync, off):
        model = self.model
        blocks = model.blocks(sync, self.stage)
        # Complex components, rather than a derivative of |C-| at zero.
        for d, tw in off.items():
            prefix = f'off_{d:+.4f}'
            blocks.extend([(prefix+'_dy', tw.dy[model.obs], .003*model.norm),
                (prefix+'_ip_y', tw.y[model.ii]-sync.y[model.ii], self.y_scale),
                (prefix+'_ip_py', tw.py[model.ii]-sync.py[model.ii], self.py_scale)])
            # Per-IP angular/position scales differ. Expand into scalar blocks
            # so the cache layout records the exact weights.
            for key in ('ip_y', 'ip_py'):
                index = next(i for i,b in enumerate(blocks) if b[0] == prefix+'_'+key)
                name, values, scales = blocks.pop(index)
                scales = np.broadcast_to(scales, values.shape)
                blocks[index:index] = [(f'{name}_{ip}', np.array([v]), float(s))
                                      for ip,v,s in zip(IPS,values,scales)]
            for key in ('f1001','f1010'):
                for part in ('real','imag'):
                    values = getattr(tw[key], part)
                    blocks.extend([(prefix+f'_ip_{key}_{part}', values[model.ii], .003),
                                   (prefix+f'_bpm_{key}_{part}', values[model.obs], .003*model.norm)])
            blocks.append((prefix+'_cminus', np.array([tw.c_minus_re_0,tw.c_minus_im_0]), .001))
            for key in ('betx','bety'):
                blocks.append((prefix+'_log_'+key, np.log(tw[key][model.obs]), .01*model.norm))
        return blocks

    def evaluate(self):
        super().evaluate()
        self.last_off = self.off_twiss(self.last_twiss)
        self.last_vector = np.concatenate([v/s for _,v,s in self.blocks(self.last_twiss,self.last_off)])
        return self.last_vector

    def metrics(self):
        result = self.model.metrics(self.last_twiss)
        result['off_momentum'] = {f'{d:+.4f}': dict(c_minus=float(tw.c_minus),
            dy_rms_m=float(np.sqrt(np.mean(tw.dy[self.model.obs]**2))),
            before_c_minus=float(self.base_off[d].c_minus),
            before_dy_rms_m=float(np.sqrt(np.mean(self.base_off[d].dy[self.model.obs]**2))),
            max_ip_y_shift_m=float(max(abs(tw.y[self.model.ii]-self.last_twiss.y[self.model.ii]))),
            max_ip_f1001=float(max(abs(tw.f1001[self.model.ii]))),
            beta_change_rms={k:float(np.sqrt(np.mean((tw[k][self.model.obs]/self.base_off[d][k][self.model.obs]-1)**2))) for k in ('betx','bety')})
            for d,tw in self.last_off.items()}
        return result

    def make_constraints(self):
        """Convex constraints on predicted observables; recheck actual Twiss."""
        groups = []
        def bound(name, lower, upper):
            sl, scale = self.slices[name]
            for j in range(sl.start, sl.stop):
                groups.append(dict(indices=np.array([j]), center=np.array([(lower+upper)/2/scale]),
                                   radius=(upper-lower)/2/scale, name=name))
        def norm(names, radius, center=None):
            indices = np.concatenate([np.arange(self.slices[n][0].start,self.slices[n][0].stop) for n in names])
            groups.append(dict(indices=indices, center=np.zeros(len(indices)) if center is None else center,
                               radius=radius, name='/'.join(names)))
        for key in ('alfx','alfy'):
            bound('ip_'+key,-self.settings.waist_alpha_tolerance,self.settings.waist_alpha_tolerance)
        for key in ('betx','bety'):
            name = 'ip_log_'+key; sl,scale = self.slices[name]
            tolerance = self.settings.waist_beta_relative_tolerance
            for j,base in zip(range(sl.start,sl.stop),np.log(self.model.ref[key][self.model.ii])):
                lower,upper = base+np.log1p(-tolerance),base+np.log1p(tolerance)
                groups.append(dict(indices=np.array([j]),center=np.array([(lower+upper)/2/scale]),
                                   radius=(upper-lower)/2/scale,name=name))
        bound('ip_dy',-self.settings.ip_dy_tolerance,self.settings.ip_dy_tolerance)
        for key in ('f1001','f1010'):
            real,_ = self.slices['ip_'+key+'_real']; imag,scale = self.slices['ip_'+key+'_imag']
            for r,i in zip(range(real.start,real.stop),range(imag.start,imag.stop)):
                groups.append(dict(indices=np.array([r,i]),center=np.zeros(2),
                    radius=self.settings.ip_rdt_tolerance/scale,name=key))
        norm(['global_cminus'],self.settings.c_minus_tolerance/3e-4)
        for d,tw in self.base_off.items():
            prefix = f'off_{d:+.4f}'
            limit = max(self.settings.c_minus_tolerance,self.settings.off_coupling_growth*float(tw.c_minus))
            norm([prefix+'_cminus'],limit/.001)
            for key in ('betx','bety'):
                name=prefix+'_log_'+key;sl,scale=self.slices[name]
                # Conservative log bound also bounds relative beta RMS at
                # first order. The actual relative RMS is checked separately.
                norm([name],self.settings.off_beta_rms_tolerance/.01,
                     np.log(tw[key][self.model.obs])/scale)
        return groups

    def violations(self, vector=None):
        vector = self.last_vector if vector is None else vector
        return np.array([max(0.,np.linalg.norm(vector[g['indices']]-g['center'])/g['radius']-1.) for g in self.constraints])

    def acceptance(self):
        metrics = self.metrics()
        failures = self.settings.acceptance_failures(metrics)
        for d,tw in self.base_off.items():
            row = metrics['off_momentum'][f'{d:+.4f}']
            if row['c_minus'] > max(self.settings.c_minus_tolerance,self.settings.off_coupling_growth*float(tw.c_minus))*(1+1e-7):
                failures.append(f'Off-momentum C− limit at {d:+.4f}')
            if max(row['beta_change_rms'].values()) > self.settings.off_beta_rms_tolerance*(1+1e-7):
                failures.append(f'Off-momentum beta RMS limit at {d:+.4f}')
        return failures


def constrained_step(matrix, residual, total, vector, groups, ridge=.03, bound=20., *, fit=None,
                     extra_constraints=(), start=None):
    """Solve the linear-response problem with norm bounds, not penalty weights.

    All expensive quantities come from the response matrix; SLSQP does not
    call Twiss. The nonlinear machine is checked by the caller's line search.
    """
    objective_matrix=matrix if fit is None else matrix[fit]
    objective_residual=residual if fit is None else residual[fit]
    hessian=objective_matrix.T@objective_matrix+ridge**2*np.eye(matrix.shape[1])
    gradient=objective_matrix.T@objective_residual+ridge**2*total
    scale=max(1.,float(np.linalg.norm(gradient)))
    constraints=list(extra_constraints)
    for group in groups:
        indices=group['indices'];radius=group['radius']
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('Constraint radii must be finite and positive')
        a=matrix[indices]/radius
        b=(vector[indices]-group['center'])/radius
        q=a.T@a;c=a.T@b;b2=float(b@b)
        # Smooth at zero residual; small Gram matrices avoid large repeated products.
        constraints.append(dict(type='ineq',fun=lambda x,q=q,c=c,b2=b2:1-b2-2*c@x-x@q@x,
            jac=lambda x,q=q,c=c:-2*(q@x+c)))
    def solve(start):
        return minimize(lambda x:(.5*x@hessian@x+gradient@x)/scale,start,
            jac=lambda x:(hessian@x+gradient)/scale,method='SLSQP',constraints=constraints,
            bounds=[(-bound,bound)]*matrix.shape[1],options=dict(maxiter=1000,ftol=1e-10))
    def feasible(x):
        return (np.all(np.isfinite(x)) and np.all(abs(x)<=bound+1e-7)
            and min((float(c['fun'](x)) for c in constraints),default=0.)>=-1e-6)
    result=solve(np.zeros(matrix.shape[1]) if start is None else start)
    return result.x,dict(success=bool(result.success and feasible(result.x)),
        message=str(result.message),iterations=int(result.nit))


def correct_joint_stage(evaluation,response,values,scales,*,settings,measured,fallback,report):
    u=np.zeros(len(values));attempts=accepted_steps=0;response_attempt=0;stop='iteration_limit'
    def retained():
        evaluation.set(values+u*scales)
        vector=evaluation.evaluate()
        residual=vector-evaluation.target
        return vector,residual,float(residual@residual+.03**2*(u@u))
    vector,residual,cost=retained()
    while response_attempt < settings.max_iterations:
        old_violation=evaluation.violations(vector)
        step,solver=constrained_step(response['matrix'],residual,u,vector,evaluation.constraints)
        accepted=False;trials=[];before=cost
        if solver['success']:
            for gain in (1.,.5,.25,.125,.0625):
                evaluation.set(values+(u+gain*step)*scales)
                try:
                    trial_vector=evaluation.evaluate();trial=trial_vector-evaluation.target
                    violation=evaluation.violations(trial_vector)
                    failures=evaluation.acceptance()
                    # Feasible inputs stay feasible; infeasible inputs may
                    # approach the boundary without relaxing the final limits.
                    repair=(max(old_violation)>1e-7 and np.all(violation<=old_violation+1e-7)
                            and np.linalg.norm(violation)<.999*np.linalg.norm(old_violation))
                    trial_cost=float(trial@trial+.03**2*np.sum((u+gain*step)**2))
                    trials.append(dict(gain=gain,objective=trial_cost,rejected_by=failures))
                    if (not failures and trial_cost<cost) or repair:
                        u+=gain*step;accepted=True;accepted_steps+=1
                        vector,residual,cost=trial_vector,trial,trial_cost
                        break
                except (RuntimeError,ValueError) as error:
                    trials.append(dict(gain=gain,error=str(error)))
        if not accepted:
            vector,residual,cost=retained()
        metrics=evaluation.metrics();failures=evaluation.acceptance()
        report(dict(iteration=attempts,accepted=accepted,objective=cost,metrics=metrics,
            target_met=not failures,acceptance_failures=failures,trials=trials,solver=solver,
            inner_feedback=evaluation.last_feedback))
        attempts+=1;response_attempt+=1
        if not accepted:
            if not measured and settings.allow_measured_fallback:
                response=fallback(values+u*scales,'Nominal constrained fit stalled')
                measured=True;response_attempt=0
                vector,residual,cost=retained()
                continue
            stop='stalled' if solver['success'] else 'solver_failed';break
        if not failures and 0 <= before-cost < settings.minimum_relative_improvement*max(before,1.):
            stop='small_improvement';break
    return dict(u=u,metrics=evaluation.metrics(),objective=cost,stop_reason=stop,
        target_met=not evaluation.acceptance(),acceptance_failures=evaluation.acceptance(),
        accepted_steps=accepted_steps,attempts=attempts,measured=measured)
