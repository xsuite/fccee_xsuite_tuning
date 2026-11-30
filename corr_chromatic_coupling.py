"""Model-based dispersive coupling sources and skew-sextupole knobs.

This is the ESRF source approximation, not the full momentum derivative of
matrix-equivalent coupling RDTs. All optics are evaluated at delta=0.
"""

from math import factorial
import numpy as np
import xtrack as xt


def install_arc_skew_sextupoles(line):
    """Ideal thin magnets at qf3a entrances, common k2sL per magnet per arc.

    No mechanical length or alignment/field errors are assigned to these new
    correctors. Existing magnets and longitudinal positions are preserved.
    """
    circuits = line.metadata['correction_knobs']
    existing = circuits.get('chromatic_coupling')
    if existing is not None:
        if existing.get('kind') != 'eight_arc_circuits':
            raise ValueError('Use the original polished machine, without local IR chromatic knobs')
        return existing
    records = line.metadata['tuning_errors']['magnets']
    arc_of = {n: record['arc_index'] for record in records.values() for n in record['names']}
    quadrupoles = [n for n in line.element_names if n.startswith('qf3a.')]
    groups = [[f'cs_{n}' for n in quadrupoles if arc_of[n] == arc] for arc in range(8)]
    knobs = [f'k2sl_chromatic_arc_{arc}' for arc in range(8)]
    if any(not group for group in groups):
        raise ValueError('Expected qf3a skew-sextupole sites in all eight arcs')
    if any(k in line.vars for k in knobs) or any(
            n in line.element_dict for group in groups for n in group):
        raise ValueError('Arc chromatic-coupling name collision')
    placements = []
    for group, knob in zip(groups, knobs):
        line[knob] = 0.
        for name in group:
            line.env.elements[name] = xt.Multipole(knl=[0., 0., 0.], ksl=[0., 0., 0.])
            line.ref[name].ksl[2] = line.ref[knob]
            placements.append(line.env.place(name, at=f'{name[3:]}@start'))
    line.insert(placements, with_progress=False)
    circuits['chromatic_coupling'] = dict(kind='eight_arc_circuits', knobs=knobs,
        magnet_groups=groups, units='m^-2 per magnet', observations=['septum'],
        placement='qf3a entrance, ideal thin skew sextupole')
    return circuits['chromatic_coupling']


class ArcChromaticCouplingKnobs:
    """Four global targets at septum, eight circuits, no local closure."""

    def __init__(self, line, reference, *, rcond=1e-9):
        circuits = line.metadata['correction_knobs']['chromatic_coupling']
        if circuits['kind'] != 'eight_arc_circuits':
            raise ValueError('Arc circuits must be installed before building responses')
        self.knobs, self.groups = circuits['knobs'], circuits['magnet_groups']
        self.observation_names = ['septum']
        self.layout = [dict(arc=arc, circuit=k, magnets=len(g))
                       for arc, (k, g) in enumerate(zip(self.knobs, self.groups))]
        columns = []
        for group in self.groups:
            indices = reference.rows.indices[group]
            response = rdt_response(reference, indices, self.observation_names)
            source = midpoint_optics(reference, indices)['dx']
            columns.append(real_vector(response @ source))
        self.response = np.column_stack(columns)
        u, singular, vh = np.linalg.svd(self.response, full_matrices=False)
        keep = singular > rcond * singular[0]
        if np.count_nonzero(keep) != 4:
            raise ValueError('Arc circuits do not span the four chromatic-coupling targets')
        self.matrix = (vh[keep].T / singular[keep]) @ u[:, keep].T
        self.response_info = dict(singular_values=singular.tolist(), rcond=rcond,
                                  condition_number=float(singular[0]/singular[-1]))


def midpoint_optics(tw, indices):
    """Entrance/exit averages on the existing lattice pieces (phases in turns)."""
    return {key: .5 * (tw[key][indices] + tw[key][indices + 1])
            for key in ('s', 'betx', 'bety', 'mux', 'muy', 'x', 'y', 'dx', 'dy')}


def rdt_response(tw, indices, observations):
    mid = midpoint_optics(tw, indices)
    obs = tw.rows.indices[observations]
    wrap = mid['s'][None, :] > tw.s[obs, None]
    phase = {p: tw['mu' + p][obs, None] - mid['mu' + p][None, :]
             + wrap * tw['q' + p] for p in 'xy'}
    weight = np.sqrt(mid['betx'] * mid['bety'])[None, :]
    return np.array([weight * np.exp(2j * np.pi * (phase['x'] + sign * phase['y']))
                     / (4 * (1 - np.exp(2j * np.pi * (tw.qx + sign * tw.qy))))
                     for sign in (-1, 1)])


def feeddown_source(knl, ksl, theta, z, dispersion):
    """Integrated chromatic skew source in Xsuite's factorial convention.

    z and dispersion are in the laboratory frame, relative to magnet offsets.
    Positive Xtrack roll rotates the particle into the magnet frame; hence the
    negative exponent when expressing multipoles in the laboratory frame.
    """
    effective = np.zeros_like(z, dtype=complex)
    for n in range(2, len(knl)):
        effective += ((knl[n] + 1j * ksl[n]) * np.exp(-1j * (n + 1) * theta)
                      * z**(n - 2) / factorial(n - 2))
    return np.imag(effective * dispersion)


def chromatic_rdts(line, tw, observations):
    strengths = line.get_strengths()
    knl = np.array([strengths[f'k{n}l'][:-1] for n in range(6)])
    ksl = np.array([strengths[f'k{n}sl'][:-1] for n in range(6)])
    indices = np.flatnonzero(np.any((knl[2:] != 0) | (ksl[2:] != 0), axis=0))
    if not np.array_equal(tw.name, line.get_table().name):
        raise ValueError('Chromatic coupling needs full, forward, element-aligned Twiss')
    mid = midpoint_optics(tw, indices)
    z = ((mid['x'] - np.asarray(line.attr['shift_x'])[indices])
         + 1j * (mid['y'] - np.asarray(line.attr['shift_y'])[indices]))
    source = feeddown_source(knl[:, indices], ksl[:, indices],
        strengths.rot_s_rad[indices], z, mid['dx'] + 1j * mid['dy'])
    result = rdt_response(tw, indices, observations) @ source
    if not np.all(np.isfinite(result)):
        raise ValueError('Non-finite chromatic coupling estimate')
    return result


def real_vector(rdts):
    return np.concatenate([rdts[0].real, rdts[0].imag,
                           rdts[1].real, rdts[1].imag])


def closed_knob(target, lock, rcond=1e-9):
    """Minimum Euclidean trim norm subject to zero downstream response."""
    _, singular, vh = np.linalg.svd(lock, full_matrices=True)
    rank = np.count_nonzero(singular > rcond * singular[0]) if len(singular) else 0
    null = vh[rank:].T
    reduced = target @ null
    if np.linalg.matrix_rank(reduced, tol=rcond * np.linalg.norm(target, 2)) < 4:
        raise ValueError('Local skew sextupoles cannot span four targets with closure')
    return null @ np.linalg.pinv(reduced, rcond=rcond)


class ChromaticCouplingKnobs:
    """Clean-model knobs, one physical sextupole trim shared by its pieces."""

    def __init__(self, line, reference, ip_names, *, window=2000., rcond=1e-9):
        self.ip_names = list(ip_names)
        self.window, self.rcond = window, rcond
        groups = line.metadata['correction_knobs']['coupling']['magnet_groups']
        circumference = reference.s[-1]
        local = []
        for ip in ip_names:
            selected = []
            for group in groups:
                idx = reference.rows.indices[group]
                center = .5 * (reference.s[idx[0]] + reference.s[idx[-1] + 1])
                distance = (center - reference['s', ip] + circumference/2) % circumference - circumference/2
                if abs(distance) < window:
                    selected.append((distance, group))
            selected.sort(key=lambda pair: pair[0])
            if not selected:
                raise ValueError(f'No sextupoles near {ip}')
            last = reference.rows.indices[selected[-1][1]][-1]
            lock = reference.name[(last + 1) % (len(reference.name) - 1)]
            local.append((ip, lock, [g for _, g in selected]))
        self.groups = list({tuple(g): g for _, _, gs in local for g in gs}.values())
        self.knobs = [f'dk2sl_chromatic_coupling_{g[0]}' for g in self.groups]
        group_index = {tuple(g): i for i, g in enumerate(self.groups)}
        self.matrix = np.zeros((len(self.groups), 4 * len(ip_names)))
        self.layout = []
        for ip_number, (ip, lock, gs) in enumerate(local):
            columns = []
            for group in gs:
                idx = reference.rows.indices[group]
                lengths = np.array([line.get(n).length for n in group])
                weights = lengths / lengths.sum()
                mid = midpoint_optics(reference, idx)
                columns.append(np.sum(rdt_response(reference, idx, [ip, lock])
                                      * (weights * mid['dx'])[None, None, :], axis=2))
            response = np.stack(columns, axis=-1)  # resonance, observation, magnet
            target = np.stack([response[0, 0].real, response[0, 0].imag,
                               response[1, 0].real, response[1, 0].imag])
            closure = np.stack([response[0, 1].real, response[0, 1].imag,
                                response[1, 1].real, response[1, 1].imag])
            knob = closed_knob(target, closure, rcond=rcond)
            rows = [group_index[tuple(g)] for g in gs]
            self.matrix[np.ix_(rows, [ip_number + k*len(ip_names) for k in range(4)])] += knob
            self.layout.append(dict(ip=ip, lock=lock, magnets=len(gs),
                                    closure_residual=float(np.linalg.norm(closure @ knob)),
                                    target_residual=float(np.linalg.norm(target @ knob - np.eye(4)))))

    def install(self, line):
        circuits = line.metadata['correction_knobs']
        existing = circuits.get('chromatic_coupling')
        if existing is not None:
            if existing['knobs'] != self.knobs or existing['magnet_groups'] != self.groups:
                raise ValueError('Installed chromatic-coupling knobs do not match requested layout')
            return
        if any(k in line.vars for k in self.knobs):
            raise ValueError('Chromatic-coupling knob name collision')
        for group, knob in zip(self.groups, self.knobs):
            line[knob] = 0.
            length = sum(line.get(n).length for n in group)
            for name in group:
                line.ref[name].ksl[2] += line.ref[knob] * line.get(name).length / length
        circuits['chromatic_coupling'] = dict(knobs=self.knobs, magnet_groups=self.groups,
            units='m^-2', window_m=self.window, ip_names=self.ip_names, layout=self.layout)


def correct_chromatic_coupling(correction, knobs, refine, *, max_iterations=5,
                              tolerance=5e-2, min_step=1/16, log=print):
    """Accept only complete refined trials; restore every control on rejection.

    refine(correction, event) runs the reviewed on-momentum correction/polishing.
    All observables here use model truth, without a measurement-noise model.
    """
    if max_iterations < 1 or tolerance <= 0 or not 0 < min_step <= 1:
        raise ValueError('Invalid chromatic-coupling correction budgets')
    line = correction.line
    for name in knobs.knobs:
        if name not in correction.control_names:
            correction.control_names.append(name)
            correction.correction_knobs.append(name)
    policy = correction.commissioning_readiness
    tw = correction.last_accepted_twiss
    if not all(policy.goals(correction, tw).values()):
        raise ValueError('Chromatic coupling requires an initially usable machine')
    coupling_limit = max(3e-4, abs(float(tw.c_minus)))
    best = correction.snapshot()
    observations = (knobs.observation_names if hasattr(knobs, 'observation_names')
                    else knobs.ip_names)
    rdts = chromatic_rdts(line, tw, observations)
    initial = rdts.copy()
    log(f'Chromatic coupling input: norm {np.linalg.norm(rdts):.6g}; '
        f'peak {np.max(np.abs(rdts)):.6g}; target {tolerance:g}')
    events = []
    reason, interrupted = 'iteration_limit', True
    try:
        for iteration in range(1, max_iterations + 1):
            if np.max(np.abs(rdts)) < tolerance:
                reason = 'target_met'
                break
            before = float(np.linalg.norm(rdts))
            direction = -knobs.matrix @ real_vector(rdts)
            event = dict(iteration=iteration, before_norm=before, trials=[], accepted=False)
            events.append(event)
            scale = 1.
            while scale >= min_step:
                correction.restore(best)
                line.set({k: best.knob_values[k] + scale*d for k, d in zip(knobs.knobs, direction)})
                trial = dict(scale=scale, accepted=False)
                event['trials'].append(trial)
                log(f'Chromatic coupling {iteration}: trying scale {scale:g}; '
                    f'max proposed trim change {np.max(np.abs(scale*direction)):.6g} m^-2')
                try:
                    correction.last_accepted_twiss = correction.twiss(
                        co_guess=best.last_accepted_twiss.particle_on_co, chrom=False)
                    if refine(correction, trial):
                        tw = correction.last_accepted_twiss
                        trial_rdts = chromatic_rdts(line, tw, observations)
                        trial['norm'] = float(np.linalg.norm(trial_rdts))
                        trial['peak'] = float(np.max(np.abs(trial_rdts)))
                        trial['c_minus'] = abs(float(tw.c_minus))
                        usable = all(policy.goals(correction, tw).values())
                        if (usable and trial['c_minus'] <= coupling_limit
                                and trial['norm'] < before * (1 - 1e-6)):
                            best, rdts = correction.snapshot(), trial_rdts
                            event['accepted'] = trial['accepted'] = True
                            log(f'Chromatic coupling {iteration}: scale {scale:g}; '
                                f'norm {before:.6g} -> {trial["norm"]:.6g}; peak {trial["peak"]:.6g}')
                            break
                        trial['rejection'] = 'refined_objective_or_readiness_not_improved'
                    else:
                        trial['rejection'] = 'refinement_failed'
                except correction.correction_errors as err:
                    trial['rejection'] = f'{type(err).__name__}: {err}'
                log(f'Chromatic coupling {iteration}: rejected scale {scale:g}; {trial["rejection"]}')
                scale /= 2
            if not event['accepted']:
                reason = 'no_improving_refined_trial'
                break
        interrupted = False
    finally:
        correction.restore(best)
        complete = bool(np.max(np.abs(rdts)) < tolerance)
        correction.chromatic_coupling_report = dict(
            status='interrupted' if interrupted else 'complete' if complete else 'incomplete',
            stop_reason='interrupted' if interrupted else 'target_met' if complete else reason,
            observable='model_dispersive_feeddown_source', tolerance=tolerance,
            coupling_limit=coupling_limit, max_iterations=max_iterations, min_step=min_step,
            before_real=initial.real.tolist(), before_imag=initial.imag.tolist(),
            after_real=rdts.real.tolist(), after_imag=rdts.imag.tolist(),
            before_peak=float(np.max(np.abs(initial))), after_peak=float(np.max(np.abs(rdts))),
            observation_names=observations, layout=knobs.layout, trials=events,
            response=getattr(knobs, 'response_info', None),
            circuit_strengths={k: float(line[k]) for k in knobs.knobs},
            max_abs_k2sl=float(np.max(np.abs(line.get(knobs.knobs)))),
            readiness=policy.goals(correction, correction.last_accepted_twiss))
    return complete
