"""Experimental measured phase/Dx/tune response in a small correction subspace.

Directions use the nominal SVD as a preconditioner. Their actual responses are
central differences of observable readings. No hidden errors or measured beta/
alpha enter the solve. All probes roll back; accepted steps reduce the same
weighted phase/Dx/tune objective used by the standard correction.
"""
import numpy as np

def measured_step(correction,opt,tw,max_directions=8):
    line=correction.line
    names=[v.name for v in opt.vary]
    baseline=np.array([line[k] for k in names])
    tune_opt=correction.optimizers.tunes
    tune_baseline={v.name:float(line[v.name]) for v in tune_opt.vary}
    weights=np.array([t.weight if t.weight is not None else 1. for t in opt.targets])
    scales=np.array([v.weight if v.weight is not None else 1. for v in opt.vary])
    svd=opt.response.svd
    keep=svd.s > 1e-6*svd.s[0]
    def precondition(residual):
        return scales*(svd.Vh[keep].T@((svd.U[:,keep].T@residual)/svd.s[keep]))
    def residual(table):
        data={action:table for action in opt.actions}
        return weights*np.array([t.eval(data)-t.value for t in opt.targets])
    def evaluate(values):
        line.set(dict(zip(names,values)))
        return correction.twiss(co_guess=tw.particle_on_co,chrom=False)
    r=residual(tw)
    remaining=r.copy()
    directions=[]
    responses=[]
    accepted=False
    try:
        for iteration in range(max_directions):
            direction=-precondition(remaining)
            original_norm=np.linalg.norm(direction)
            for _ in range(2):
                for previous in directions:
                    direction-=previous*np.dot(previous,direction)
            norm=np.linalg.norm(direction)
            if norm < max(1e-14,original_norm*1e-8): break
            direction/=norm
            h=1e-3/np.max(np.abs(direction))
            for attempt in range(8):
                try:
                    plus=residual(evaluate(baseline+h*direction))
                    minus=residual(evaluate(baseline-h*direction))
                    break
                except correction.correction_errors:
                    h/=2
            else: break
            phase_signal=((plus-minus)/weights)[:2*len(opt.monitor_names)]/2
            correction.log(f'Probe max trim {h*np.max(np.abs(direction)):.3g}; phase half-difference RMS {np.sqrt(np.mean(phase_signal**2)):.4g} turns')
            line.set(dict(zip(names,baseline)))
            directions.append(direction)
            responses.append((plus-minus)/(2*h))
            matrix=np.column_stack(responses)
            coefficients=np.linalg.lstsq(matrix,-r,rcond=1e-6)[0]
            remaining=r+matrix@coefficients
            correction.log(f'Measured phase directions {iteration+1}: predicted objective ratio {np.linalg.norm(remaining)/np.linalg.norm(r):.4g}')
            if np.linalg.norm(remaining)<.1*np.linalg.norm(r): break
        if not directions: return tw,False
        delta=np.column_stack(directions)@coefficients
        maximum=max(abs(delta))
        scale=min(1.,.5/maximum) if maximum else 1.
        for _ in range(12):
            try:
                line.set(tune_baseline)
                trial=evaluate(baseline+scale*delta)
                from correction_from_threading import guarded_step
                for tune_iteration in range(3):
                    if tune_opt.goal(trial): break
                    trial,changed=guarded_step(correction,tune_opt,trial)
                    if not changed: break
                trial_residual=residual(trial)
                if np.linalg.norm(trial_residual)<np.linalg.norm(r):
                    correction.log(f'Measured phase step accepted: scale {scale:g}, objective ratio {np.linalg.norm(trial_residual)/np.linalg.norm(r):.4g}')
                    correction.last_accepted_twiss=trial
                    accepted=True
                    return trial,True
            except correction.correction_errors:
                pass
            scale/=2
        return tw,False
    finally:
        if not accepted:
            line.set(dict(zip(names,baseline)))
            line.set(tune_baseline)
            correction.last_accepted_twiss=tw
