"""Chromatic Dy and coupling correction starting at the IP waist checkpoint.

100c and 101 use the same target, vary and constraint declarations. The
standalone studies can also use the original array fit with direct C- rows.
"""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import xtrack as xt

from beam_measurements import IPOpticsMeasurement
from constraints import Constraint, response_targets
from ip_acquisition import ChromaticOpticsReading, IPOpticsAcquisition, MultiMomentumCorrection
from measurement import Measurement, MultiMomentumAcquisition
from correction_optimizer import CorrectionOptimizer
from corr_ip import Evaluation, Feedback, IPS
from ip_joint_correction import JointEvaluation, constrained_step
from ip_response_cache import fingerprint, solve
from joint_ip_cminus import BPMCoupling, phase_target_constraints


@dataclass(frozen=True)
class ChromaticDyAndCouplingSettings:
    max_iterations: int = 6
    gains: tuple = (1., .5, .25)
    step_limit: float = 20.
    # Leave room for model errors at the active IP skew constraints.
    skew_margin: float = .15
    off_coupling_margin: float = 0.
    # None retains the two cached global C- rows as the proposal constraint.
    bpm_coupling_margin: float | None = None
    bpm_coupling_off_momentum: bool = False
    # (absolute momentum offset, BPM RMS |f1001| limit, BPM RMS |f1010| limit)
    bpm_rdt_limits: tuple = ()
    # None disables the nonlinear prediction. Zero enforces the exact limit.
    phase_margin: float | None = None
    minimum_relative_improvement: float = .001
    dy_limit_m: float = .003
    retry_tunes: bool = False
    check_after_tune: bool = False
    joint_repair: bool = False
    # Recovery only, after both standard endpoint searches fail.
    bpm_repair_fractions: tuple = ()

    def __post_init__(self):
        if self.bpm_repair_fractions and (not self.bpm_rdt_limits or
                not all(0 < f <= 1 for f in self.bpm_repair_fractions)):
            raise ValueError('BPM repair requires fixed RDT limits and fractions in (0, 1]')
        if self.phase_margin is not None:
            if not 0 <= self.phase_margin < 1 or not self.bpm_rdt_limits:
                raise ValueError('Phase prediction requires fixed RDT bounds and a margin in [0, 1)')
        if self.bpm_rdt_limits:
            offsets = set()
            if self.bpm_coupling_margin is not None or self.off_coupling_margin:
                raise ValueError('Fixed RDT limits exclude C- prediction margins')
            for d, a, b in self.bpm_rdt_limits:
                if not np.isfinite([d, a, b]).all() or d < 0 or min(a, b) <= 0 or d in offsets:
                    raise ValueError('Invalid BPM RDT limits')
                offsets.add(d)
        if self.retry_tunes and self.check_after_tune:
            raise ValueError('Select only one feedback experiment')
        if self.bpm_coupling_off_momentum and (self.bpm_coupling_margin is None
                                              or self.off_coupling_margin):
            raise ValueError('Set only bpm_coupling_margin for distributed off-momentum coupling')
        if (self.max_iterations < 1 or not self.gains
                or not all(0 < g <= 1 for g in self.gains)
                or not 0 <= self.skew_margin < 1 or self.step_limit <= 0
                or not 0 <= self.off_coupling_margin < 1
                or (self.bpm_coupling_margin is not None and not 0 <= self.bpm_coupling_margin < 1)
                or self.minimum_relative_improvement < 0 or self.dy_limit_m <= 0):
            raise ValueError('Invalid joint fit settings')


def build_chromatic_dy_and_coupling_targets(measurement):
    """Fit physical readings with weight 1/scale. Preserve the incoming BPM Dy."""
    ev = measurement.evaluation
    targets = measurement.targets
    ip, bpm = ev.model.ii, ev.model.obs
    ref = ev.model.ref
    norm = ev.model.norm
    objective = [
        *targets('tunes', value=[ev.baseline.qx, ev.baseline.qy], scale=1e-4),
        *targets('bpm_x', value=ev.baseline.x[bpm], scale=2e-6*norm),
        *targets('bpm_y', value=ev.baseline.y[bpm], scale=2e-6*norm),
        *targets('bpm_log_betx', value=np.log(ev.baseline.betx[bpm]), scale=.01*norm),
        *targets('bpm_log_bety', value=np.log(ev.baseline.bety[bpm]), scale=.01*norm),
        *targets('bpm_mux', value=ev.baseline.mux[bpm], scale=1e-3*norm),
        *targets('bpm_muy', value=ev.baseline.muy[bpm], scale=1e-3*norm),
        *targets('ip_alfx', value=0., scale=.01),
        *targets('ip_alfy', value=0., scale=.01),
        *targets('ip_log_betx', value=np.log(ref.betx[ip]), scale=.005),
        *targets('ip_log_bety', value=np.log(ref.bety[ip]), scale=.005),
    ]

    def coupling(prefix, ip_scale, bpm_scale):
        for rdt in ('f1001', 'f1010'):
            for part in ('real', 'imag'):
                key = f'{rdt}_{part}'
                yield from targets(prefix+'ip_'+key, value=0., scale=ip_scale)
                yield from targets(prefix+'bpm_'+key, value=0., scale=bpm_scale)

    objective.extend(coupling('', 3e-4, 2e-3*norm))
    objective.extend([
        *targets('ip_dy', value=0., scale=1e-6),
        *targets('ip_dpy', value=0., scale=1e-4),
        *targets('bpm_dy', value=ev.baseline.dy[bpm], scale=1e-4*norm),
    ])
    for d in ev.base_off:
        prefix = f'off_{d:+.4f}_'
        clean = ev.clean_off[d]
        objective.extend(targets(prefix+'dy', value=0., scale=.003*norm))
        # Off-energy IP displacements are relative to the synchronous orbit.
        for key, scales in [('ip_y', ev.y_scale), ('ip_py', ev.py_scale)]:
            for name, scale in zip(IPS, scales, strict=True):
                objective.extend(targets(prefix+key+'_'+name, value=0., scale=scale))
        objective.extend(coupling(prefix, .003, .003*norm))
        for key in ('betx', 'bety'):
            objective.extend(targets(prefix+'log_'+key, value=np.log(clean[key][bpm]), scale=.01*norm))
    return objective


def build_chromatic_dy_and_coupling_vary(line, reference):
    """Scale each skew trim by the beta functions at its first magnet."""
    coupling = line.metadata['correction_knobs']['coupling']
    vary = []
    for knob, group in zip(coupling['knobs'], coupling['magnet_groups'], strict=True):
        magnet = group[0]
        if magnet.startswith(('sdy', 'sdm', 'sfm', 'sfx', 'scrab')):
            scale = 1e-3 / np.sqrt(reference['betx', magnet] * reference['bety', magnet])
            vary.append(xt.Vary(knob, weight=scale, step=.25*scale))
    return vary


def build_chromatic_dy_and_coupling_constraints(measurement):
    """Physical bounds before applying prediction margins to the IP skew limits."""
    ev = measurement.evaluation
    settings, fit = ev.settings, ev.fit
    rows = measurement.rows
    limits = []
    for key in ('ip_alfx', 'ip_alfy'):
        tol = settings.waist_alpha_tolerance
        limits.append(Constraint.bounds(rows(key), lower=-tol, upper=tol, tag=key))
    for key in ('betx', 'bety'):
        name = 'ip_log_'+key
        beta = np.log(ev.model.ref[key][ev.model.ii])
        tol = settings.waist_beta_relative_tolerance
        # At 100% or more there is no positive lower bound.
        lower = beta + np.log1p(-tol) if tol < 1 else np.log(np.finfo(float).tiny)
        limits.append(Constraint.bounds(rows(name), lower=lower, upper=beta+np.log1p(tol), tag=name))
    tol = settings.ip_dy_tolerance
    limits.append(Constraint.bounds(rows('ip_dy'), lower=-tol, upper=tol, tag='ip_dy'))
    for key in ('f1001', 'f1010'):
        for real, imag in zip(rows('ip_'+key+'_real'), rows('ip_'+key+'_imag'), strict=True):
            limits.append(Constraint.norm([real, imag], limit=settings.ip_rdt_tolerance, tag=key))
    limits.append(Constraint.rms(rows('bpm_dy'), limit=fit.dy_limit_m, tag='bpm_dy'))

    bounds = {d: (a, b) for d, a, b in fit.bpm_rdt_limits}
    for d, tw in [(0., ev.baseline), *ev.base_off.items()]:
        prefix = f'off_{d:+.4f}_' if d else ''
        if abs(d) not in bounds:
            raise ValueError(f'Missing BPM RDT limits at {d:+.4f}')
        components = []
        for key, limit in zip(('f1001', 'f1010'), bounds[abs(d)]):
            name = prefix+'bpm_'+key
            pair = rows(name+'_real') + rows(name+'_imag')
            # RMS of a complex RDT divides by the number of BPMs.
            limits.append(Constraint.norm(pair, limit=limit*ev.model.norm, tag=name))
            components.extend(pair)
        if fit.phase_margin is not None:
            limit = settings.c_minus_tolerance
            if d:
                limit = max(limit, settings.off_coupling_growth * tw.c_minus)
            phase = BPMCoupling(tw)
            limits.append(Constraint.from_callable(components, function=phase,
                gradient=phase.gradient, upper=limit*(1-fit.phase_margin), tag=f'{d:+.4f}'))
    return limits


class JointOrbitTuneFeedback(Feedback):
    """Stop correcting orbit once the joint feedback requirements are met.

    Re-anchoring the relative orbit threshold to a few picometres on each
    tune iteration can undo the tune correction. Keep the first orbit solve
    and check both quantities on one 6D Twiss after every tune change.
    """

    # Absolute tune drift per plane from the incoming radiating 6D Twiss.
    tune_tolerance = 1e-6
    orbit_tolerance_m = 1e-9

    def both(self):
        rows = []
        orbit = self.orbit()
        tw = self.model.twiss()
        for iteration in range(6):
            if iteration:
                errors = self.errors(tw)
                if not np.isfinite([*errors.values(), tw.qx, tw.qy]).all():
                    raise ValueError('Nonfinite orbit or tune residual')
                if max(errors.values()) > self.orbit_tolerance_m:
                    orbit = self.orbit()
                    tw = self.model.twiss()
                else:
                    orbit = dict(before=errors, iterations=0, skipped=True,
                                 threshold={p: self.orbit_tolerance_m for p in errors})
            orbit['after'] = self.errors(tw)
            residual = np.array([tw.qx - self.base.qx, tw.qy - self.base.qy])
            if not np.isfinite([*orbit['after'].values(), *residual]).all():
                raise ValueError('Nonfinite orbit or tune residual')
            rows.append(dict(orbit=orbit, tune_error=residual.tolist()))
            tune_error = max(abs(residual))
            orbit_error = max(orbit['after'].values())
            if tune_error <= self.tune_tolerance and orbit_error <= self.orbit_tolerance_m:
                return tw, rows
            if iteration == 5:
                raise RuntimeError(f'Inner correction failed: orbit RMS={orbit_error:g}, '
                                   f'tune error={tune_error:g}')
            values = np.asarray(self.line.get(self.tune_knobs))
            self.line.set(self.tune_knobs, values - np.linalg.solve(self.tune_jac, residual))
            tw = self.model.twiss()


class RetryTuneFeedback(Feedback):
    """One continuation from the last tune trims, with unchanged tolerances."""

    def both(self):
        tw, rows = super().both()
        if max(abs(x) for x in rows[-1]['tune_error']) > 1e-7:
            tw, extra = super().both()
            rows.extend(extra)
        return tw, rows


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _distance(vector, group):
    """Express the normalized fit vector in the units of a constraint."""
    values = vector[group['indices']]
    if 'relative_scales' in group:
        values = values * group['relative_scales']
    return np.linalg.norm(values - group.get('center', 0.))


def rdt_fit_rows(slices, size):
    """Keep the nominal cache layout intact on disk, omit every C- row in the fit."""
    keep = np.ones(size, dtype=bool)
    for name, (sl, _) in slices.items():
        if name.endswith('_cminus'):
            keep[sl] = False
    return keep


def rdt_response(response, slices):
    matrix = response['matrix']
    selected = matrix[rdt_fit_rows(slices, len(matrix))]
    # The ridge fallback also needs factors of the reduced matrix.
    u, s, vh = np.linalg.svd(selected, full_matrices=False)
    return dict(matrix=selected, U=u, s=s, Vh=vh)


def rdt_constraints(groups, slices, keep, offsets, limits):
    """Bound the two complex RMS values independently at each momentum."""
    bounds = {d: (a, b) for d, a, b in limits}
    remap = np.cumsum(keep) - 1
    result = [dict(g, indices=remap[g['indices']]) for g in groups
              if not g['name'].endswith('_cminus')]
    for d in (0., *offsets):
        prefix = f'off_{d:+.4f}_' if d else ''
        if abs(d) not in bounds:
            raise ValueError(f'Missing BPM RDT limits at {d:+.4f}')
        for rdt, limit in zip(('f1001', 'f1010'), bounds[abs(d)]):
            name = prefix + 'bpm_' + rdt
            real, scale = slices[name + '_real']
            imag, other = slices[name + '_imag']
            if scale != other or real.stop-real.start != imag.stop-imag.start:
                raise ValueError('Incompatible complex BPM RDT blocks')
            indices = np.concatenate((remap[real], remap[imag]))
            result.append(dict(name=name, indices=indices, center=np.zeros(len(indices)),
                               radius=limit * np.sqrt(len(remap[real])) / scale))
    return result


class ChromaticDyAndCouplingCorrection(MultiMomentumCorrection, JointEvaluation):
    """Use identical cached rows for the first IP fit and later refinement."""

    fit = None

    def make_constraints(self):
        if self.fit is not None and self.fit.bpm_rdt_limits:
            # Commissioning constraints are declared together with the targets.
            return []
        tolerance = self.settings.waist_beta_relative_tolerance
        if tolerance < 1:
            return super().make_constraints()
        # An inherited error of 100% or more has no positive lower bound.
        # Build the other constraints without taking log(1 - tolerance).
        settings = self.settings
        try:
            self.settings = replace(settings, waist_beta_relative_tolerance=.005)
            groups = super().make_constraints()
        finally:
            self.settings = settings
        for group in groups:
            if group['name'] in ('ip_log_betx', 'ip_log_bety'):
                _, scale = self.slices[group['name']]
                lower = np.log(np.finfo(float).tiny) / scale
                upper = self.target[group['indices'][0]] + np.log1p(tolerance) / scale
                group.update(center=np.array([(upper + lower) / 2]), radius=(upper - lower) / 2)
        return groups

    def __init__(self, model, feedback, settings, clean_off, fit):
        self.fit = fit
        self.line = model.line
        self.nominal = clean_off is None
        super().__init__(model, feedback, settings)
        self.clean_off = self.base_off if self.nominal else clean_off
        self.fit_rows = slice(None)
        if fit.bpm_rdt_limits:
            self._prepare_measurement()
        else:
            self._direct_cminus_fit()
            self.last_twiss, self.last_off = self.baseline, self.base_off
            self.last_vector = self.fit_vector(self.layout)
        obs = model.obs
        # The nominal skew derivative of beta is nearly zero. Check actual
        # beta error against the reference at every trial instead of limiting
        # the distance travelled from potentially poor entrance optics.
        self.beta_limits = {}
        for d, tw in self.base_off.items():
            for key in ('betx', 'bety'):
                clean = self.clean_off[d][key][obs]
                self.beta_limits[d, key] = (rms(tw[key][obs] / clean - 1.)
                                            + settings.off_beta_rms_tolerance)

    def off_twiss(self, sync):
        return self.off(sync)

    def acquire(self, *, ideal=False):
        acquisition = super().acquire(ideal=ideal or self.nominal)
        if not isinstance(self.feedback, JointOrbitTuneFeedback):
            # Nominal probes use the tighter tune tolerance of Evaluation.
            final = acquisition.iterations[-1]
            orbit_error = max(final['orbit']['after'].values())
            tune_error = max(abs(v) for v in final['tune_error'])
            if orbit_error > 1e-9 or tune_error > 1e-7:
                raise RuntimeError(f'Inner correction failed: orbit RMS={orbit_error:g}, tune error={tune_error:g}')
        return acquisition

    def _prepare_measurement(self):
        model = self.model
        optics = IPOpticsMeasurement(self.line, model.ref, observation_names=model.ref.name[model.obs])
        self.measurement = ChromaticDyAndCouplingMeasurement(self, optics=optics)
        vary = build_chromatic_dy_and_coupling_vary(self.line, model.ref)
        initial = IPOpticsAcquisition(self.baseline, self.base_off, line=self.line,
            knobs=[v.name for v in vary], feedback=self.feedback, ideal=self.nominal)
        entrance = optics.from_acquisition(initial)
        self.baseline = entrance[0.]
        self.base_off = {d: entrance[d] for d in self.base_off}
        if self.nominal:
            self.clean_off = self.base_off
        else:
            reference = MultiMomentumAcquisition({0.: model.ref, **self.clean_off}, ideal=True)
            clean = optics.from_acquisition(reference)
            self.clean_off = {d: clean[d] for d in self.base_off}
        self.measurement.declare_fit(vary=vary)
        self.entrance = self.measurement.from_acquisition(initial)
        self.retain(self.entrance)

    def retain(self, measured):
        self.measured = measured
        self.last_twiss = measured.acquisition[0.].twiss
        self.last_off = {d: measured.acquisition[d].twiss for d in self.base_off}
        self.last_vector = measured.vector
        self.last_feedback = measured.feedback

    def readback(self, model):
        """Read the serialized candidate with no feedback or simulated errors."""
        self.model, self.line = model, model.line
        sync = model.twiss()
        if hasattr(self, 'measurement'):
            self.retain(self.measurement.from_acquisition(self.scan(sync, ideal=True)))
        else:
            self.last_twiss, self.last_off = sync, self.off(sync)
            self.last_vector = self.fit_vector(self.blocks(sync, self.last_off))
        self.validate()

    def _direct_cminus_fit(self):
        """Standalone studies with the original global C- response rows."""
        for d, tw in self.clean_off.items():
            for key in ('betx', 'bety'):
                sl, scale = self.slices[f'off_{d:+.4f}_log_{key}']
                self.target[sl] = np.log(tw[key][self.model.obs]) / scale
        self.constraints = [g for g in self.constraints if not (
            g['name'].startswith('off_') and '_log_bet' in g['name'])]
        sl, scale = self.slices['bpm_dy']
        self.constraints.append(dict(name='bpm_dy', indices=np.arange(sl.start, sl.stop),
            center=np.zeros(len(self.model.obs)), radius=self.fit.dy_limit_m * self.model.norm / scale))

    def fit_vector(self, blocks):
        if hasattr(self, 'measurement'):
            values = np.concatenate([v for _, v, _ in blocks])
            return values[self.fit_rows] / self.measurement.scales
        return np.concatenate([v / scale for _, v, scale in blocks])[self.fit_rows]

    def violations(self, vector=None):
        if vector is None:
            vector = self.last_vector
        return np.array([max(0., _distance(vector, g)/g['radius'] - 1.) for g in self.constraints])

    def correction_direction(self, measured, *, return_info=False):
        """Physical skew increments, including any configured BPM repair attempt."""
        scales = np.asarray(self.spec['scales'])
        total = (measured.acquisition.knob_values - self.entrance.acquisition.knob_values) / scales
        step, info = _scaled_direction(self, self.response, measured, total, self.constraints)
        if step is None and not return_info:
            raise RuntimeError('No feasible chromatic Dy and coupling proposal')
        dk = None if step is None else step * scales
        return (dk, info) if return_info else dk

    def repair_proposal(self, response, vector, total, failure, *, measured=None):
        """Retry with intermediate BPM RDT radii only for the endpoint prediction."""
        opt = self.optimizer
        for fraction in self.fit.bpm_repair_fractions:
            groups = self.constraints.copy()
            original = {}
            try:
                for i, group in enumerate(self.constraints):
                    if not group['name'].endswith(('bpm_f1001', 'bpm_f1010')):
                        continue
                    indices = group['indices']
                    radius = fraction * _distance(vector, group)
                    if radius <= group['radius']:
                        continue
                    constraint = opt.constraints[group['name'] + '@' + str(indices[0])]
                    original[constraint] = constraint.limit
                    constraint.limit = radius * opt.measurement.scales[indices[0]]
                    groups[i] = dict(group, radius=radius)
                if not original:
                    continue
                step, info = propose(response, vector, self.target, total, groups, self.fit,
                                     optimizer=opt, measured=measured)
            finally:
                for constraint, limit in original.items():
                    constraint.limit = limit
            if step is not None:
                info.update(bpm_repair_fraction=fraction, standard_failure=failure)
                return step, info
        return None, failure

    def evaluate(self):
        """Normalized array interface for response workers and standalone studies."""
        if hasattr(self, 'measurement'):
            self.retain(self.measure(ideal=self.nominal))
            return self.measured.vector
        if not isinstance(self.feedback, JointOrbitTuneFeedback):
            Evaluation.evaluate(self)
            self.last_off = self.off_twiss(self.last_twiss)
            self.last_vector = self.fit_vector(self.blocks(self.last_twiss, self.last_off))
            return self.last_vector
        # The joint feedback enforces both limits on the same Twiss. The
        # original Evaluation enforces the tighter response-generation limit.
        tw, rows = self.feedback.both()
        self.last_twiss = tw
        self.last_feedback = dict(rows[-1], tune_iterations=len(rows) - 1)
        self.last_off = self.off_twiss(tw)
        self.last_vector = self.fit_vector(self.blocks(tw, self.last_off))
        return self.last_vector

    def metrics(self, measured=None):
        if measured is None:
            measured = getattr(self, 'measured', None)
        if measured is None:
            measured = {0.: self.last_twiss, **self.last_off}
        sync = measured[0.]
        bpm, ip = self.model.obs, self.model.ii
        result = self.model.metrics(sync)
        result['dy_rms_m'] = rms(sync.dy[bpm])
        result['off_momentum'] = {}
        for d, base in self.base_off.items():
            tw, ref = measured[d], self.clean_off[d]
            result['off_momentum'][f'{d:+.4f}'] = dict(
                c_minus=float(tw.c_minus), dy_rms_m=rms(tw.dy[bpm]),
                before_c_minus=float(base.c_minus), before_dy_rms_m=rms(base.dy[bpm]),
                max_ip_y_shift_m=float(max(abs(tw.y[ip]-sync.y[ip]))),
                max_ip_f1001=float(max(abs(tw.f1001[ip]))),
                max_ip_f1010=float(max(abs(tw.f1010[ip]))),
                qx=float(tw.qx), qy=float(tw.qy),
                beta_change_rms={k: rms(tw[k][bpm]/base[k][bpm]-1) for k in ('betx', 'bety')},
                beta_error_rms={k: rms(tw[k][bpm]/ref[k][bpm]-1) for k in ('betx', 'bety')})
        if self.fit.bpm_rdt_limits:
            for d, tw in measured.items():
                row = result['off_momentum'][f'{d:+.4f}'] if d else result
                row['bpm_rdt_rms'] = {k: rms(abs(tw[k][bpm])) for k in ('f1001', 'f1010')}
        return result

    def acceptance(self, measured=None, *, verify_c_minus=True):
        if measured is None:
            measured = getattr(self, 'measured', None)
        metrics = self.metrics() if measured is None else self.metrics(measured)
        failures = self.settings.acceptance_failures(metrics)
        if not verify_c_minus:
            failures = [error for error in failures if not error.startswith('c_minus=')]
        if self.fit.bpm_rdt_limits:
            vector = self.last_vector if measured is None else measured.vector
            for group in self.constraints:
                if group['name'].endswith(('bpm_f1001', 'bpm_f1010')):
                    if _distance(vector, group) > group['radius'] * (1 + 1e-7):
                        failures.append('BPM RDT=' + group['name'])
        if not metrics['dy_rms_m'] <= self.fit.dy_limit_m:
            failures.append('On-momentum BPM Dy')
        for d, base in self.base_off.items():
            row = metrics['off_momentum'][f'{d:+.4f}']
            if verify_c_minus and not row['c_minus'] <= max(self.settings.c_minus_tolerance,
                                         self.settings.off_coupling_growth * base.c_minus):
                failures.append(f'Off-momentum C- {d:+.4f}')
            for k, err in row['beta_error_rms'].items():
                if not err <= self.beta_limits[d, k]:
                    failures.append(f'Off-momentum {k} error {d:+.4f}')
        return failures

    def validate(self, measured=None):
        if measured is None:
            measured = getattr(self, 'measured', None)
        vector = self.last_vector if measured is None else measured.vector
        off = self.last_off if measured is None else measured
        if not np.isfinite(vector).all():
            raise ValueError('Nonfinite optics or coupling')
        # Discontinuous mode assignment has produced implausible tunes on
        # some full-radiation maps. Never score such a trial as an improvement.
        for d, ref in self.clean_off.items():
            tw = off[d]
            if not all(abs(tw[k] - ref[k]) < .5 for k in ('qx', 'qy')):
                raise ValueError(f'Inconsistent off-momentum modes at {d:+.4f}')


# Compatibility for standalone studies using the original evaluation name.
ChromaticDyAndCouplingEvaluation = ChromaticDyAndCouplingCorrection


def proposal_constraints(ev, vector):
    """Estimate C- from the distributed coupling response for one step.

    The phase of the cached complex C- is local, while its magnitude is a
    ring average. Use both complex BPM RDTs and calibrate their combined
    norm to the current C- at each accepted iterate. This is a prediction
    only. Keep the true C- constraint for feasibility and acceptance.
    """
    margin = ev.fit.bpm_coupling_margin
    if margin is None:
        return ev.constraints
    groups = list(ev.constraints)

    def replace_bound(prefix, name, c_minus, limit):
        blocks = []
        for rdt in ('f1001', 'f1010'):
            for part in ('real', 'imag'):
                sl, _ = ev.slices[f'{prefix}bpm_{rdt}_{part}']
                blocks.append(np.arange(sl.start, sl.stop))
        indices = np.concatenate(blocks)
        # The four BPM blocks at this momentum share a scale that cancels.
        norm = np.linalg.norm(vector[indices])
        if c_minus <= 1e-12 or norm <= 1e-12:
            return
        radius = norm * ((1 - margin) * limit / c_minus)
        groups[:] = [g for g in groups if g['name'] != name]
        groups.append(dict(name=prefix + 'bpm_coupling', indices=indices,
                           c_minus_per_norm=c_minus / norm, center=np.zeros(len(indices)),
                           radius=radius))

    replace_bound('', 'global_cminus', ev.last_twiss.c_minus, ev.settings.c_minus_tolerance)
    if ev.fit.bpm_coupling_off_momentum:
        for d, base in ev.base_off.items():
            prefix = f'off_{d:+.4f}_'
            # Recalibrate the prediction at the latest accepted step, but
            # keep the physical limit anchored to the original waist.
            limit = max(ev.settings.c_minus_tolerance, ev.settings.off_coupling_growth * base.c_minus)
            replace_bound(prefix, prefix + 'cminus', ev.last_off[d].c_minus, limit)
    return groups


def _prediction_margin(name, fit):
    if name in ('ip_dy', 'f1001', 'f1010', 'global_cminus'):
        return fit.skew_margin
    if name.startswith('off_') and name.endswith('_cminus'):
        return fit.off_coupling_margin
    return 0.


def _guarded_groups(groups, fit):
    return [dict(g, radius=g['radius'] * (1 - _prediction_margin(g['name'], fit)))
            for g in groups]


class ChromaticDyAndCouplingMeasurement(Measurement):
    """Convert the selected chromatic response rows back to observable units."""

    def __init__(self, ev, *, optics=None):
        super().__init__(getattr(ev.model, 'line', None), reference=getattr(ev.model, 'ref', None))
        self.optics = optics
        self.evaluation = ev
        self.blocks = {}
        scales, tags = [], []
        for name, (rows, scale) in ev.slices.items():
            count = rows.stop - rows.start
            scales.extend([scale] * count)
            tags.extend(f'{name}@{i}' for i in range(count))
        self.scales = np.asarray(scales, float)[ev.fit_rows]
        self.tags = np.asarray(tags)[ev.fit_rows]

    def from_acquisition(self, acquisition):
        ev = self.evaluation
        tables = self.optics.from_acquisition(acquisition)
        off = {d: tables[d] for d in ev.base_off}
        vector = ev.fit_vector(ev.blocks(tables[0.], off))
        measured = ChromaticOpticsReading(tables, acquisition, vector, self.scales)
        rows = acquisition.iterations
        measured.feedback = rows[-1] if rows else None
        if rows and isinstance(ev.feedback, JointOrbitTuneFeedback):
            measured.feedback = dict(rows[-1], tune_iterations=len(rows)-1)
        return measured

    def rows(self, name):
        """Share one Target per reading, even for a constraint with no objective."""
        if name not in self.blocks:
            sl, scale = self.evaluation.slices[name]
            self.blocks[name] = [
                self.target(i, value=0., weight=1./scale, tag=str(self.tags[i]))
                for i in range(sl.start, sl.stop)]
        return self.blocks[name]

    def targets(self, name, *, value, scale):
        """Set the physical reference and the inverse weight of one block."""
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f'Expected positive finite scale for {name}')
        rows = self.rows(name)
        for row, goal in zip(rows, np.broadcast_to(value, len(rows)), strict=True):
            row.value = goal
            row.weight = 1./scale
            self.scales[row.tar] = scale
        return rows

    def declare_fit(self, *, vary=None):
        """Project the shared Twiss blocks into the exact optimizer row order."""
        ev = self.evaluation
        self.objectives = build_chromatic_dy_and_coupling_targets(self)
        limits = build_chromatic_dy_and_coupling_constraints(self)
        self.vary = (build_chromatic_dy_and_coupling_vary(ev.model.line, ev.model.ref)
                     if vary is None else vary)
        if not self.objectives or not self.vary:
            raise ValueError('Chromatic Dy and coupling needs objectives and varying knobs')
        self.readings = response_targets(self.objectives, limits)
        ev.fit_rows = np.array([t.tar for t in self.readings])
        self.scales = self.scales[ev.fit_rows]
        self.tags = self.tags[ev.fit_rows]
        for index, target in enumerate(self.readings):
            target.tar = ('value', index) if self.optics is not None else index
        ev.target = np.array([t.value for t in self.readings]) / self.scales
        ev.n_objectives = len(self.objectives)
        ev.knobs = [v.name for v in self.vary]
        ev.spec = self.response_spec()
        self.bind_limits(limits)

    def bind_limits(self, limits):
        """Keep unguarded limits for trials. Margins apply only to predictions."""
        ev = self.evaluation
        positions = {t: i for i, t in enumerate(self.readings)}
        self.constraints = []
        ev.constraints = []
        for limit in limits:
            if limit.kind == 'callable':
                self.constraints.append(limit)
                continue
            bound = limit.bind(positions, self.readings)
            for physical in bound.groups():
                indices = physical['indices']
                scales = self.scales[indices]
                # Recovery and feasibility operate in normalized coordinates.
                # Normalize before applying margins to preserve SLSQP rounding.
                group = dict(name=limit.tag, indices=indices, center=physical['center']/scales[0],
                             radius=physical['radius']/scales[0])
                if not np.all(scales == scales[0]):
                    group['relative_scales'] = scales / scales[0]
                ev.constraints.append(group)
                self.constraints.append(self.prediction_constraint(group))

    def prediction_constraint(self, group):
        """Express a guarded group in the optimizer's physical units."""
        indices = group['indices']
        scale = self.scales[indices[0]]
        if 'relative_scales' not in group and not np.all(self.scales[indices] == scale):
            raise ValueError('Skew constraint mixes different observable scales')
        radius = group['radius'] * (1 - _prediction_margin(group['name'], self.evaluation.fit))
        return Constraint.norm([self.readings[i] for i in indices], center=group['center']*scale,
                               limit=radius*scale, tag=group['name']+'@'+str(indices[0]))

    def response_spec(self):
        """Keep the original cache key only for the exact historical projection."""
        ev = self.evaluation
        raw = ev.spec
        scales = [float(v.weight) for v in self.vary]
        steps = [float(v.step) for v in self.vary]
        if not all(np.isfinite(s) and s > 0 for s in scales + steps):
            raise ValueError('Expected positive finite skew weights and probe steps')
        original = np.concatenate([np.full(len(v), s) for _, v, s in ev.layout])
        keep = rdt_fit_rows(ev.slices, len(original))
        if (np.array_equal(ev.fit_rows, np.flatnonzero(keep))
                and np.array_equal(self.scales, original[keep])
                and len(self.objectives) == len(self.readings)
                and ev.knobs == raw['knobs'] and scales == raw['scales']
                and steps == [raw['finite_difference_step']*s for s in scales]):
            return raw
        layout = dict(rows=self.tags.tolist(), scales=self.scales.tolist(),
                      objectives=len(self.objectives), steps=steps)
        spec = dict(raw, knobs=ev.knobs, scales=scales, projection_sha256=fingerprint(layout),
                    n_objectives=len(self.objectives), probe_steps=steps)
        spec.pop('finite_difference_step', None)
        if 'magnets' in raw:
            coupling = ev.model.line.metadata['correction_knobs']['coupling']
            magnets = dict(zip(coupling['knobs'], coupling['magnet_groups'], strict=True))
            spec['magnets'] = [magnets[k][0] if k in magnets else None for k in ev.knobs]
        return spec

    def run(self, allow_failure=False):
        if self.optics is None:
            return self.evaluation.evaluate() * self.scales
        return self.evaluation.measure(ideal=self.evaluation.nominal or self._probe_kwargs is not None)


def _array_measurement(ev):
    """Adapter for standalone array fits without commissioning declarations."""
    measurement = ChromaticDyAndCouplingMeasurement(ev)
    measurement.readings = measurement.objectives = [
        measurement.target(i, value=value*scale, weight=1./scale, tag=str(tag))
        for i, (value, scale, tag) in enumerate(
            zip(ev.target, measurement.scales, measurement.tags, strict=True))]
    measurement.vary = [xt.Vary(k, weight=s, step=.25*s)
                        for k, s in zip(ev.knobs, ev.spec['scales'], strict=True)]
    measurement.constraints = [measurement.prediction_constraint(g) for g in ev.constraints]
    if ev.fit.phase_margin is not None:
        measurement.constraints.extend(phase_target_constraints(ev, measurement.readings))
    return measurement


def compute_metrics(optimizer, measured):
    return optimizer.correction.metrics(measured)


def goal(optimizer, measured):
    """Include the final C- check, even when gain trials defer it."""
    return not optimizer.correction.acceptance(measured)


def build_chromatic_dy_and_coupling_optimizer(ev, response):
    """Bind the fixed skew response once, at the incoming waist machine."""
    measurement = getattr(ev, 'measurement', None) or _array_measurement(ev)
    scales = measurement.scales
    if measurement.optics is None:
        # Historical array fits do not carry the underlying optics tables.
        initial = ev.last_vector * scales
        metrics_fn = lambda opt, data: ev.metrics()
        goal_fn = lambda opt, data: not ev.acceptance()
    else:
        initial = ev.measured
        metrics_fn, goal_fn = compute_metrics, goal
    opt = CorrectionOptimizer(
        line=ev.model.line, reference_twiss=ev.last_twiss, settings=ev.fit,
        name='Chromatic Dy and coupling', vary=measurement.vary,
        targets=measurement.objectives, constraints=measurement.constraints,
        action_results={measurement: initial},
        compute_metrics=metrics_fn, goal=goal_fn)
    opt.measurement = measurement
    opt.correction = ev
    ev.optimizer, ev.response = opt, response
    physical = response['matrix'] * scales[:, None]
    physical /= np.asarray(ev.spec['scales'])
    opt.set_response(physical)
    return opt


def propose(response, vector, target, total, groups, fit, *, phase=None, optimizer=None, measured=None):
    """Solve for the endpoint, scaling long repairs to a bounded step."""
    guarded = _guarded_groups(groups, fit)

    def solve_at(bound):
        return _solve_endpoint(response, vector, target, total, guarded, phase, bound,
                               optimizer=optimizer, measured=measured)

    step, info = solve_at(fit.step_limit)
    if step is not None:
        return step, info

    # The current optics may be more than one step from feasibility. Keep
    # the same endpoint constraints and apply only a bounded fraction. The
    # line search checks the actual Twiss and the next fit starts there.
    search_bound = 2 * fit.step_limit
    endpoint, retry = solve_at(search_bound)
    retry.update(first_attempt=info, search_bound=search_bound, step_limit=fit.step_limit)
    if endpoint is None:
        return None, retry
    peak = float(np.max(np.abs(endpoint)))
    fraction = fit.step_limit / peak if peak > fit.step_limit else 1.
    retry.update(endpoint_max=peak, step_fraction=fraction)
    return fraction * endpoint, retry


def _solve_endpoint(response, vector, target, total, guarded, phase, bound, *,
                    optimizer=None, measured=None):
    """Solve at one search bound. A rejected phase fit never falls back to ridge."""
    n = optimizer.n_objectives if optimizer is not None else len(target)
    residual = vector[:n] - target[:n]
    if optimizer is None:
        # Standalone array API and the experimental recalibrated BPM norm.
        step, info = constrained_step(response['matrix'], residual, total, vector,
                                      guarded, bound=bound, nonlinear=phase)
    else:
        measurement = optimizer.measurement
        dk, info = optimizer.compute_constrained_lstsq_step(
            action_results={measurement: measured if measured is not None else vector * measurement.scales},
            knob_values=measured.acquisition.knob_values if measured is not None else None,
            knob_regularization_weight=.03,
            knob_regularization_target=optimizer.response.reference_knobs,
            max_scaled_step=bound, return_info=True)
        step = dk / np.array([v.weight for v in optimizer.vary])
    with_phase = 'active_constraints' in info
    if with_phase:
        info['active_offsets'] = info.pop('active_constraints')
        if info.get('rejected'):
            info['rejected'] = 'Nonlinear C- constraints'
            return None, info
    if not info['success']:
        # SLSQP sometimes stops on a boundary with a line-search warning.
        # Retain a verified feasible descent direction as a trial only.
        delta = response['matrix'] @ step
        endpoint = vector + delta
        feasible = (np.all(np.isfinite(endpoint)) and max(abs(step)) <= bound
                    and all(_distance(endpoint, g) <= g['radius'] * (1 + 1e-7) for g in guarded))
        change = (delta[:n] @ (2 * residual + delta[:n]) + .03**2 * step @ (2 * total + step))
        if feasible and change < 0:
            info['fallback'] = 'feasible descent'
            return step, info
        if with_phase:
            info['rejected'] = 'No feasible descent step'
            return None, info
        # The initial machine may be too far from the feasible set for
        # a single bounded step. Keep all momentum rows in the repair.
        step = solve(dict(response, matrix=response['matrix'][:n]), residual, total)
        step *= min(1., bound / max(1e-20, max(abs(step))))
        info['fallback'] = 'cached ridge'
    return step, info


def improves(old_failures, failures, old_violation, violation, cost, trial_cost,
             *, joint_repair=False):
    """Never leave feasibility. Until then require progress in physical limits."""
    if not np.isfinite(trial_cost):
        return False
    if not failures:
        return bool(old_failures) or trial_cost < cost
    def names(items):
        return {s.split('=')[0] for s in items}

    # During repair, treat the skew requirements as a single feasibility
    # problem. A provisional trial may redistribute their violations. Orbit,
    # waist and off-momentum guards stay active. Final limits never change.
    allowed = names(old_failures)
    if joint_repair and old_failures:
        allowed.update(('c_minus', 'BPM RDT', 'max_ip_f1001', 'max_ip_f1010', 'max_ip_dy_m'))
    return (bool(old_failures) and names(failures) <= allowed
            and violation < .999 * old_violation and trial_cost < cost)


def _scaled_direction(ev, response, measured, total, groups):
    """Freeze the tune splits of the accepted reading through both searches and all trials."""
    opt = ev.optimizer
    if opt is not None and ev.fit.phase_margin is not None:
        for d, tw in measured.items():
            opt.constraints[f'{d:+.4f}'].function.update_tunes(tw)
    snapshot = measured if opt is not None and opt.measurement.optics is not None else None
    step, info = propose(response, measured.vector, ev.target, total, groups, ev.fit,
                         optimizer=opt, measured=snapshot)
    if step is None and ev.fit.bpm_repair_fractions:
        step, info = ev.repair_proposal(response, measured.vector, total, info, measured=snapshot)
    return step, info


class _ArrayTrials(MultiMomentumCorrection):
    """Keep standalone direct C- experiments on the same trial and rollback loop."""

    def __init__(self, ev):
        self.ev = ev
        self.line, self.knobs, self.feedback = ev.model.line, ev.knobs, ev.feedback
        self.measured = self.capture()

    def capture(self):
        ev = self.ev
        acquisition = IPOpticsAcquisition(ev.last_twiss, ev.last_off, line=self.line,
            knobs=self.knobs, feedback=self.feedback)
        tables = {d: state.twiss for d, state in acquisition.items()}
        scales = ev.optimizer.measurement.scales if ev.optimizer is not None else 1.
        measured = ChromaticOpticsReading(tables, acquisition, ev.last_vector, scales)
        measured.feedback = ev.last_feedback
        return measured

    def measure(self):
        self.ev.evaluate()
        return self.capture()

    def retain(self, measured):
        ev = self.ev
        ev.last_twiss = measured[0.]
        ev.last_off = {d: tw for d, tw in measured.items() if d}
        ev.last_vector, ev.last_feedback = measured.vector, measured.feedback
        self.measured = measured

    def validate(self, measured):
        self.ev.validate()

    def metrics(self, measured):
        return self.ev.metrics()

    def acceptance(self, measured, **options):
        return self.ev.acceptance(**options)


def fit_chromatic_dy_and_coupling(ev, response, report):
    """Fit a private model. Always restore the last accepted knobs and feedback."""
    fit = ev.fit
    base = np.array(ev.model.line.get(ev.knobs), float)
    scales = np.asarray(ev.spec['scales'])
    total = np.zeros(len(base))
    matrix = response['matrix']
    if matrix.shape != (len(ev.target), len(base)):
        raise ValueError('Incompatible joint response shape')

    n = getattr(ev, 'n_objectives', len(ev.target))

    def objective(vector, u):
        r = vector[:n] - ev.target[:n]
        return float(r @ r + .03**2 * (u @ u))

    stop = 'iteration_limit'
    accepted = 0
    started = perf_counter()
    # The optional recalibrated BPM norm changes its row selection at each
    # iteration. The commissioning path has a fixed set of observable rows.
    optimizer = (build_chromatic_dy_and_coupling_optimizer(ev, response)
                 if fit.bpm_coupling_margin is None else None)
    ev.optimizer = optimizer
    correction = ev if hasattr(ev, 'measured') else _ArrayTrials(ev)

    def trial_failures(reading):
        if fit.bpm_rdt_limits:
            return correction.acceptance(reading, verify_c_minus=False)
        return correction.acceptance(reading)

    measured = correction.measured
    correction.validate(measured)
    cost = initial = objective(measured.vector, total)
    failures = trial_failures(measured)
    violation = np.linalg.norm(ev.violations(measured.vector))
    phase = ({c.tag: c for c in optimizer.constraints if c.kind == 'callable'}
             if optimizer is not None else {})
    try:
        for i in range(fit.max_iterations):
            vector = measured.vector
            groups = proposal_constraints(ev, vector)
            step, info = _scaled_direction(ev, response, measured, total, groups)
            if step is None:
                stop = 'no_feasible_proposal'
                report(dict(iteration=i, solver=info, trials=[], accepted_steps=accepted,
                            objective=cost, failures=failures, metrics=correction.metrics(measured),
                            elapsed_s=perf_counter() - started))
                break
            prediction = matrix @ step
            bpm_group = next((g for g in groups if g['name'] == 'bpm_coupling'), None)
            trials = []
            old_cost = cost
            was_feasible = not failures
            for gain in fit.gains:
                u = total + gain * step
                row = dict(gain=gain, predicted=objective(vector + gain * prediction, u))
                if phase:
                    values = (vector + gain * prediction) * optimizer.measurement.scales
                    row['predicted_c_minus'] = {
                        k: c.evaluate(values[c.indices]) for k, c in phase.items()}
                if bpm_group is not None:
                    idx = bpm_group['indices']
                    row['predicted_c_minus_from_bpms'] = (bpm_group['c_minus_per_norm']
                        * np.linalg.norm(vector[idx] + gain * prediction[idx]))
                trials.append(row)
                ev.set(base + scales * u)
                try:
                    candidate = correction.measure()
                    correction.validate(candidate)
                except (ValueError, RuntimeError) as error:
                    row['error'] = repr(error)
                    continue
                value = objective(candidate.vector, u)
                row['feedback'] = candidate.feedback
                if phase:
                    row['measured_c_minus'] = {f'{d:+.4f}': tw.c_minus for d, tw in candidate.items()}
                if bpm_group is not None:
                    row['actual_c_minus'] = candidate[0.].c_minus
                errors = trial_failures(candidate)
                distance = np.linalg.norm(ev.violations(candidate.vector))
                row.update(objective=value, failures=errors, violation=distance)
                if improves(failures, errors, violation, distance, cost, value,
                            joint_repair=fit.joint_repair):
                    measured = candidate
                    correction.retain(measured)
                    total, cost = u, value
                    failures, violation = errors, distance
                    accepted += 1
                    break
            else:
                stop = 'stalled'
                correction.retain(measured)
            report(dict(iteration=i, solver=info, trials=trials, accepted_steps=accepted,
                        objective=cost, failures=failures, metrics=correction.metrics(measured),
                        elapsed_s=perf_counter() - started))
            if stop == 'stalled':
                break
            if was_feasible and old_cost - cost < fit.minimum_relative_improvement * max(1., old_cost):
                stop = 'small_improvement'
                break
    finally:
        correction.restore(measured.acquisition)
        correction.retain(measured)
    # Verify the retained machine only after the last line search. A failed
    # C- check is reported without influencing any step or the fallback.
    verification = correction.acceptance(measured) if fit.bpm_rdt_limits else failures
    return dict(accepted_steps=accepted, stop_reason=stop, initial_objective=initial,
                objective=cost, fit_failures=failures, verification_failures=verification,
                failures=list(dict.fromkeys(failures + verification)), u=total,
                metrics=correction.metrics(measured))
