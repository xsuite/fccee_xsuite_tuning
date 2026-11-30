"""Orbit correction, including live BPM alignment and orbit metrics."""

from copy import copy
from types import SimpleNamespace
import numpy as np
import xdeps as xd
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from response_builders import orbit_response, single_pass_orbit_response
from error_recipe import get_bpm_alignment


DEFAULT_ORBIT_CORR_SETTINGS = SimpleNamespace(
    orbit_tol=1e-5,
    rcond=1e-6,
)


def build_orbit_corr_optimizer(line, reference, *, plane, settings=None,
                               circuit='orbit', method='4d', **twiss_kwargs):
    """Build a correction optimizer with local targets, response and diagnostics."""
    if plane not in ('x', 'y'):
        raise ValueError('Orbit plane must be x or y')
    if settings is None:
        settings = copy(DEFAULT_ORBIT_CORR_SETTINGS)
    circuits = line.metadata['correction_knobs'][circuit]
    alignment = line.metadata['tuning_errors']['bpm_alignment_variables']
    monitors = circuits[plane]['monitors']
    targets = []
    for name in monitors:
        offset = alignment[name]['shift_' + plane]
        # Keep the BPM target as ref: its alignment offset changes with the error ramp.
        target = xt.Target(plane, at=name, value=line.ref[offset],
                           tol=1e-15, weight=1., tag=f'{plane}@{name}')
        targets.append(target)

    vary = []
    for knob in circuits[plane]['knobs']:
        vary.append(xt.Vary(knob, step=1e-7))
    if 'delta0' not in twiss_kwargs and 'zeta0' not in twiss_kwargs:
        if method == '4d':
            twiss_kwargs['delta0'] = 0.
        elif method == '5d':
            twiss_kwargs['zeta0'] = 0.
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        method=method, chrom=False, radiation_integrals=False,
        allow_twiss_failure=False,
        co_guess=dict(x=0, px=0, y=0, py=0, zeta=0, delta=0),
        **twiss_kwargs,
        compute_metrics=compute_metrics, goal=goal,
        print_metrics=print_metrics,
        name=f'orbit {plane}', vary=vary, targets=targets)
    optimizer.plane = plane
    optimizer.monitor_names = list(monitors)
    optimizer.monitor_indices = reference.rows.indices[optimizer.monitor_names]
    optimizer.alignment_variables = alignment
    optimizer.rcond = settings.rcond
    optimizer.set_response(orbit_response(
        reference, monitors, circuits[plane]['correctors'], plane))
    optimizer.orbit_tol = settings.orbit_tol

    return optimizer


class SinglePassTrajectory(xd.Action):
    """Fresh single-particle acquisition with the default 4D Twiss flags.

    Reuse only the element-by-element monitor allocation. Every acquisition
    resets the particle to the supplied launch and traverses the full range.
    Returned arrays are copies, so rejected trials cannot overwrite a baseline.
    """

    def __init__(self, line, *, start, end, init):
        if init.reference_frame == 'reverse' or line.twiss_default.get('reverse', False):
            raise ValueError('Single-pass acquisition requires forward tracking')
        if init.element_name not in (None, start):
            raise ValueError('Initial coordinates must be defined at the launch start')
        if line.tracker is None:
            line.build_tracker()
        names = list(line._element_names_unique)
        self.start = names.index(start)
        self.end = names.index(end)
        if self.end < self.start:
            raise ValueError('Single-pass acquisition requires a non-wrapping range')
        self.line = line
        self.names = np.array(names[self.start:self.end+1] + ['_end_point'])
        launch = init.copy()
        launch._finish_initialization(line, start)
        self.launch = launch.particle_on_co.copy()
        if len(self.launch.x) != 1:
            raise ValueError('Single-pass acquisition needs exactly one launch particle')
        self.launch.at_element = self.start
        self.launch.s = line.tracker._tracker_data_base.element_s_locations[self.start]
        self.launch.at_turn = xt.twiss.AT_TURN_FOR_TWISS
        self.monitor = None

    def run(self):
        particle = self.launch.copy()
        with xt.line._preserve_track_flags(self.line):
            self.line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = True
            # Match Twiss's default disable_apertures=True during first-pass
            # threading, including temporarily large uncorrected excursions.
            self.line.tracker.track_flags.XS_FLAG_IGNORE_GLOBAL_APERTURE = True
            self.line.tracker.track_flags.XS_FLAG_IGNORE_LOCAL_APERTURE = True
            self.line.track(particle, ele_start=self.start,
                num_elements=self.end-self.start+1,
                turn_by_turn_monitor=(self.monitor if self.monitor is not None else 'ONE_TURN_EBE'))
        self.monitor = self.line.record_last_track
        rows = slice(self.start, self.end+2)
        if (np.any(np.asarray(particle.state) != 1)
                or np.any(np.asarray(self.monitor.state)[0, rows] != 1)):
            raise ValueError('Beam lost or missing trajectory readings')
        data = {key: np.asarray(getattr(self.monitor, key))[0, rows].copy()
                for key in ('x', 'px', 'y', 'py', 'zeta', 'delta', 's')}
        if any(len(v) != len(self.names) or not np.all(np.isfinite(v)) for v in data.values()):
            raise ValueError('Missing or non-finite trajectory readings')
        return xd.Table(dict(name=self.names.copy(), **data))


def build_single_pass_corr_optimizer(line, reference, *, plane, start, end,
                                     init, launch_start=None, settings=None, endpoint_targets=None,
                                     endpoint_tolerances=(1e-8, 1e-9),
                                     endpoint_weights=(1000., 1000.)):
    """Correct one non-wrapping section with the existing physical orbit knobs.

    `start:end` selects the BPMs and correctors to use. Trajectories start at
    `launch_start` (default: `start`), with `init` defined at that launch point.
    This allows downstream sections to be corrected using fresh trajectories
    from injection, without supplying their incoming coordinates.
    Use a clean reference and nominal BPM geometry.
    Injected BPM offsets and rolls enter only the simulated readings, never the
    response model. Iterative corrections in both planes handle model mismatch.
    Keep this optimizer to reuse its cached SVD for all iterations/backtracking.
    Rebuild it when the reference optics or section changes.
    Optional endpoint_targets supplies lab-frame x/px/y/py at end. For closure
    these are the launch coordinates at the ring entrance, even when correcting
    only a downstream section. Positions and momenta have separate tolerances
    and least-squares weights. They also enter the step acceptance criterion.
    """
    if plane not in ('x', 'y'):
        raise ValueError('Orbit plane must be x or y')
    if settings is None:
        settings = copy(DEFAULT_ORBIT_CORR_SETTINGS)
    launch_start = start if launch_start is None else launch_start
    launch_index, start_index, end_index = reference.rows.indices[[launch_start, start, end]]
    if not launch_index <= start_index <= end_index:
        raise ValueError('Require launch_start <= start <= end in tracking order')
    trajectory_reference = reference.rows[launch_start:end]
    section = reference.rows[start:end]
    names = set(section.name)
    circuit = line.metadata['correction_knobs']['orbit'][plane]
    monitors = [name for name in circuit['monitors'] if name in names]
    pairs = [(name, knob) for name, knob in zip(circuit['correctors'], circuit['knobs'])
             if name in names]
    if not monitors or not pairs:
        raise ValueError('Section needs BPMs and correctors')
    correctors, knobs = map(list, zip(*pairs))
    alignment = line.metadata['tuning_errors']['bpm_alignment_variables']
    acquisition = SinglePassTrajectory(line, start=launch_start, end=end, init=init)

    def reading(tw, name):
        variables = alignment[name]
        x = tw['x', name] - line[variables['shift_x']]
        y = tw['y', name] - line[variables['shift_y']]
        roll = line[variables['rot_s_rad']]
        return (x * np.cos(roll) + y * np.sin(roll) if plane == 'x'
                else -x * np.sin(roll) + y * np.cos(roll))

    targets = [xt.Target(lambda tw, name=name: reading(tw, name),
                         action=acquisition, value=0., tol=1e-15, weight=1., tag=f'{plane}@{name}')
               for name in monitors]
    endpoint = []
    if endpoint_targets is not None:
        for coordinate, tolerance, weight in zip(
                (plane, 'p' + plane), endpoint_tolerances, endpoint_weights):
            target = float(endpoint_targets[coordinate])
            endpoint.append((coordinate, target, tolerance, weight))
            targets.append(xt.Target(coordinate, at=end, value=target,
                                     action=acquisition,
                                     tol=tolerance, weight=weight,
                                     tag=f'endpoint_{coordinate}'))

    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=trajectory_reference, settings=settings,
        method='4d', start=launch_start, end=end, init=init,
        only_orbit=True, chrom=False, radiation_integrals=False,
        allow_twiss_failure=False,
        compute_metrics=compute_metrics, goal=single_pass_goal, print_metrics=print_metrics,
        name=f'single pass {plane}',
        vary=[xt.Vary(knob, step=1e-7) for knob in knobs],
        targets=targets,
    )
    optimizer.plane = plane
    optimizer.monitor_names = monitors
    optimizer.monitor_indices = trajectory_reference.rows.indices[monitors]
    optimizer.alignment_variables = alignment
    optimizer.rcond = settings.rcond
    optimizer.orbit_tol = settings.orbit_tol
    optimizer.endpoint = endpoint
    optimizer.endpoint_name = end
    response = single_pass_orbit_response(section, monitors, correctors, plane)
    if endpoint:
        response = np.vstack([response,
            single_pass_orbit_response(section, [end], correctors, plane),
            single_pass_orbit_response(section, [end], correctors, plane, momentum=True)])
    optimizer.set_response(response)
    return optimizer


def single_pass_goal(optimizer, tw):
    return goal(optimizer, tw) and all(
        abs(tw[coordinate, optimizer.endpoint_name] - target) <= tolerance
        for coordinate, target, tolerance, weight in optimizer.endpoint)


def correct_single_pass(line, optimizers, *, start, end, init,
                        max_iterations=12, min_step=1 / 128, log=print):
    """Relaunch from `start` for each trial, reusing responses and rolling back.

    Return the accepted trajectory and whether both BPM RMS goals were met.
    Optimizers can select BPMs and knobs in a downstream section only; their
    launch_start must match `start` here. Only their orbit knobs are changed.
    No closed orbit is searched for.
    """
    if not 0 < min_step <= 1:
        raise ValueError('min_step must be in (0, 1]')

    measure = SinglePassTrajectory(line, start=start, end=end, init=init).run

    def score(tw):
        # Use the same weighted residual norm as the least-squares solver.
        return sum(np.sum(orbit_error(opt, tw)**2) + sum(
            (weight * (tw[coordinate, opt.endpoint_name] - target))**2
            for coordinate, target, tolerance, weight in opt.endpoint)
            for opt in optimizers)

    tw = measure()
    knobs = list(dict.fromkeys(v.name for opt in optimizers for v in opt.vary))
    for iteration in range(max_iterations):
        if all(opt.goal(tw) for opt in optimizers):
            return tw, True
        baseline = {name: float(line[name]) for name in knobs}
        before = score(tw)
        step = 1.
        accepted = False
        try:
            while step >= min_step:
                line.set(baseline)
                for opt in optimizers:
                    opt.run_lstsq(action_results=[tw], step_scale=step)
                try:
                    trial = measure()
                    after = score(trial)
                except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError):
                    after = np.inf
                if np.isfinite(after) and after < before:
                    tw = trial
                    accepted = True
                    break
                step /= 2
        finally:
            if not accepted:
                line.set(baseline)
        if not accepted:
            log(f'No improving trajectory step at iteration {iteration}')
            break
    return tw, all(opt.goal(tw) for opt in optimizers)


def install_orbit_knobs(line):
    """Install zero-valued orbit trims and record correctors and BPMs by plane.

    Complete the layout with horizontal and vertical correctors at every
    quadrupole entrance, preserving existing correctors and their expressions.
    The trims represent kicks in radians: -knl[0] for x and +ksl[0] for y.
    """
    env = line.env
    # Complete the presentation's corrector-in-every-quadrupole layout. Existing
    # correctors are preserved; missing zero-length trims go at the quad entrance.
    added_correctors = []
    placements = []
    layout = line.get_table()
    for name in dict.fromkeys(layout.rows.match(element_type='Quadrupole').env_name):
        for prefix in ('hcor_', 'vcor_'):
            corrector = prefix + name
            if corrector not in line.element_dict:
                placements.append(
                    env.new(corrector, xt.Multipole, knl=[0], ksl=[0], at=name + '@start')
                )
                added_correctors.append(corrector)
    if placements:
        line.insert(placements)
    print(
        'Added', len(added_correctors), 'H/V correctors to complete the quadrupole layout'
    )
    monitor_names = list(get_bpm_alignment(line))
    corrector_names = [
        [n for n in line.element_names if n.startswith(prefix)]
        for prefix in ('hcor_', 'vcor_')
    ]
    orbit_knobs = _install_orbit_circuit(
        line, 'orbit', 'orbit_corr', 'on_orbit_corr', corrector_names, monitor_names)
    line.steering_monitors_x = line.steering_monitors_y = monitor_names
    line.steering_correctors_x, line.steering_correctors_y = corrector_names
    print('BPMs:', len(monitor_names), 'H/V correctors:', [len(n) for n in corrector_names])

    circuits = line.metadata.setdefault('correction_knobs', {})
    circuits['added_correctors'] = added_correctors
    return orbit_knobs


def install_tapering_orbit_knobs(line):
    """Add independent tapering trims to the existing orbit correctors."""
    circuits = line.metadata['correction_knobs']['orbit']
    return _install_orbit_circuit(
        line, 'tapering_orbit', 'tapering_orbit_corr', 'on_tapering_orbit_corr',
        [circuits[plane]['correctors'] for plane in 'xy'],
        circuits['x']['monitors'])


def _install_orbit_circuit(line, circuit, prefix, switch, corrector_names, monitors):
    circuits = line.metadata.setdefault('correction_knobs', {})
    knobs = [f'{prefix}_{name}_{plane}'
             for plane, names in zip('xy', corrector_names) for name in names]
    if circuit in circuits or any(knob in line.vars for knob in knobs):
        raise ValueError(f'{circuit} correction knobs already exist')
    line[switch] = 1.
    for plane, names, field, sign in zip('xy', corrector_names, ('knl', 'ksl'), (-1, 1)):
        for name in names:
            knob = f'{prefix}_{name}_{plane}'
            line[knob] = 0.
            getattr(line.ref[name], field)[0] += sign * line.ref[switch] * line.ref[knob]
    circuits[circuit] = {
        plane: dict(knobs=[f'{prefix}_{name}_{plane}' for name in names],
                    correctors=list(names), monitors=list(monitors), units='rad')
        for plane, names in zip('xy', corrector_names)}
    circuits.setdefault('switches', {})[circuit] = switch
    return knobs


def monitor_alignment(optimizer):
    return [np.array([optimizer.line.env[optimizer.alignment_variables[name][coordinate]]
                      for name in optimizer.monitor_names], dtype=float)
            for coordinate in ('shift_x', 'shift_y', 'rot_s_rad')]


def orbit_error(optimizer, tw):
    dx, dy, roll = monitor_alignment(optimizer)
    x = tw.x[optimizer.monitor_indices] - dx
    y = tw.y[optimizer.monitor_indices] - dy
    if optimizer.plane == 'x':
        return x * np.cos(roll) + y * np.sin(roll)
    return -x * np.sin(roll) + y * np.cos(roll)


def compute_metrics(optimizer, tw):
    error = orbit_error(optimizer, tw)
    return {f'orbit_{optimizer.plane}_rms': float(np.sqrt(np.mean(error**2)))}


def goal(optimizer, tw):
    return optimizer.compute_metrics(tw)[f'orbit_{optimizer.plane}_rms'] <= optimizer.orbit_tol


def print_metrics(optimizer, tw, *, log=print):
    rms = optimizer.compute_metrics(tw)[f'orbit_{optimizer.plane}_rms']
    log(f'Orbit {optimizer.plane}: RMS {1e6 * rms:.3f} um '
        f'(goal {1e6 * optimizer.orbit_tol:.3f} um)')


class RegularizedOrbitCorrection:
    """Fixed nominal closed-orbit response with a total-strength penalty.

    Minimize ||(r + R dtheta) / bpm_scale||^2 +
    penalty * ||(theta + dtheta) / kick_scale||^2. The scales are positive
    normalizations, not hardware limits. theta includes all existing kicks in
    the ordinary orbit circuit, including those installed during threading.
    Other corrector circuits are held fixed and are not penalized.

    One thin SVD of A = R * kick_scale / bpm_scale is reused for every penalty
    and iteration. The minimum-norm *total* solution removes inherited null-
    space kicks as well as damping weakly observed modes. The response uses
    nominal uncoupled optics and nominal BPM geometry. Injected BPM alignment
    affects only the simulated readings; it is unknown to the response model.
    The actual coupled orbit must be remeasured after applying a trial.
    """

    def __init__(self, line, reference, *, plane, bpm_scale=50e-6, kick_scale=100e-6):
        if plane not in ('x', 'y'):
            raise ValueError('Orbit plane must be x or y')
        self.line, self.plane = line, plane
        circuit = line.metadata['correction_knobs']['orbit'][plane]
        self.knobs = list(circuit['knobs'])
        self.monitor_names = list(circuit['monitors'])
        self.monitor_indices = reference.rows.indices[self.monitor_names]
        self.alignment_variables = line.metadata['tuning_errors']['bpm_alignment_variables']
        self.bpm_scale = np.broadcast_to(bpm_scale, (len(self.monitor_names),)).copy()
        self.kick_scale = np.broadcast_to(kick_scale, (len(self.knobs),)).copy()
        for scale in (self.bpm_scale, self.kick_scale):
            if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
                raise ValueError('BPM and kick scales must be finite and positive')
        response = orbit_response(reference, self.monitor_names, circuit['correctors'], plane)
        self.response = response
        scaled = self.response * self.kick_scale[None, :] / self.bpm_scale[:, None]
        self.u, self.singular_values, self.vh = np.linalg.svd(scaled, full_matrices=False)
        self.svd_count = 1

    def release_response(self):
        """Drop the retired response and SVD; retain orbit metrics for reporting."""
        self.response = self.u = self.singular_values = self.vh = None

    def strengths(self):
        return np.array([float(self.line[name]) for name in self.knobs])

    def correction(self, tw, penalty):
        """Return dtheta without changing the line or recomputing an SVD."""
        if self.u is None:
            raise RuntimeError('Orbit response released; rebuild before solving')
        if not np.isfinite(penalty) or penalty <= 0:
            raise ValueError('penalty must be finite and positive')
        theta = self.strengths()
        residual = orbit_error(self, tw) / self.bpm_scale
        if not np.all(np.isfinite(residual)):
            raise ValueError('Non-finite orbit residual')
        # Solve for total scaled kicks z, with b = A*z_old - W*r. The Vh
        # projection also discards components in the right null space when
        # there are more correctors than BPMs (thin SVD).
        s = self.singular_values
        projected = s * (self.vh @ (theta / self.kick_scale)) - self.u.T @ residual
        total = self.kick_scale * (self.vh.T @ (s / (s*s + penalty) * projected))
        return total - theta

    def objective(self, tw, penalty):
        return float(np.sum((orbit_error(self, tw) / self.bpm_scale)**2)
                     + penalty * np.sum((self.strengths() / self.kick_scale)**2))

    def metrics(self, tw):
        theta = self.strengths()
        readings = orbit_error(self, tw)
        return dict(bpm_rms=float(np.sqrt(np.mean(readings**2))),
                    bpm_max=float(np.max(np.abs(readings))),
                    kick_rms=float(np.sqrt(np.mean(theta**2))),
                    kick_max=float(np.max(np.abs(theta))))


def cleanup_closed_orbit(line, corrections, penalties, *, initial_twiss=None,
                         max_iterations=15, min_step=1 / 128,
                         max_bpm_rms=100e-6, max_bpm_abs=2e-3,
                         relative_tolerance=1e-6, accept_trial=None,
                         on_accept=None, log=print):
    """Increase the strength penalty with stable-Twiss acceptance and rollback.

    The same correction objects/SVDs serve every stage. Accept only decreases
    in that stage's measured orbit-plus-strength objective, within the supplied
    per-plane BPM RMS and maximum absolute BPM-reading bounds. Both use the
    same offset/roll-transformed readout as the objective; no orbit values away
    from BPMs enter these bounds. A stalled stage keeps its last
    accepted state; the next penalty is then tried from that state. Return the
    last accepted Twiss and per-stage diagnostics, including stopping reasons.
    Errors, sextupoles, BPM targets and response optics stay fixed throughout.
    An optional accept_trial(current_twiss, trial_twiss) can impose additional
    optics safeguards when orbit correction is interleaved with other stages.
    on_accept(twiss, penalty, iteration) observes every accepted state, with
    the corresponding corrector settings still installed.
    """
    penalties = list(penalties)
    if (not penalties or any(not np.isfinite(p) or p <= 0 for p in penalties)
            or any(b < a for a, b in zip(penalties, penalties[1:]))):
        raise ValueError('penalties must be positive, finite and nondecreasing')
    if not 0 < min_step <= 1 or max_iterations < 1:
        raise ValueError('Invalid line-search or iteration settings')
    tw = initial_twiss if initial_twiss is not None else line.twiss4d(chrom=False)
    knobs = [name for correction in corrections for name in correction.knobs]
    if len(set(knobs)) != len(knobs):
        raise ValueError('Correction objects must have disjoint knobs')

    def objective(twiss, penalty):
        return sum(c.objective(twiss, penalty) for c in corrections)

    history = []
    for penalty in penalties:
        stage = dict(penalty=float(penalty), iterations=[], stop_reason='iteration_limit',
                     iterations_attempted=0, twiss_trials=0)
        for iteration in range(max_iterations):
            stage['iterations_attempted'] += 1
            baseline = {name: float(line[name]) for name in knobs}
            before = objective(tw, penalty)
            direction = np.concatenate([c.correction(tw, penalty) for c in corrections])
            if not np.all(np.isfinite(direction)):
                raise ValueError('Non-finite correction direction')
            step, accepted, rejection = 1., False, None
            try:
                while step >= min_step:
                    line.set({name: baseline[name] + step * delta
                              for name, delta in zip(knobs, direction)})
                    try:
                        stage['twiss_trials'] += 1
                        trial = line.twiss4d(chrom=False, co_guess=tw.particle_on_co)
                        after = objective(trial, penalty)
                        metrics = [c.metrics(trial) for c in corrections]
                        within_bounds = (
                            max(m['bpm_rms'] for m in metrics) <= max_bpm_rms
                            and max(m['bpm_max'] for m in metrics) <= max_bpm_abs)
                        acceptable_optics = (accept_trial is None or accept_trial(tw, trial))
                        if np.isfinite(after) and after < before and within_bounds and acceptable_optics:
                            tw, accepted = trial, True
                            break
                        rejection = ('optics_guard' if not acceptable_optics
                                     else 'objective_or_bpm_bound')
                    except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
                        rejection = type(err).__name__
                    step /= 2
            finally:
                if not accepted:
                    line.set(baseline)
            if not accepted:
                stage['stop_reason'] = 'no_acceptable_step'
                stage['last_rejection'] = rejection
                break
            stage['iterations'].append(dict(step=step, objective_before=before,
                                             objective_after=after))
            if on_accept is not None:
                on_accept(tw, penalty, iteration)
            if (before - after) <= relative_tolerance * max(before, 1e-30):
                stage['stop_reason'] = 'small_objective_change'
                break
        stage['metrics'] = {c.plane: c.metrics(tw) for c in corrections}
        history.append(stage)
        log(f'Penalty {penalty:g}: {stage["stop_reason"]}, '
            f'{len(stage["iterations"])} accepted steps; {stage["metrics"]}')
    return tw, history


def clean_initial_orbit(line, corrections, *, initial_twiss=None,
                       target_bpm_rms=50e-6, max_bpm_rms=100e-6,
                       max_bpm_abs=2e-3, penalty_min=1e-3, penalty_max=100.,
                       max_penalty_trials=12, max_total_iterations=90,
                       max_iterations=15, penalty_log_tolerance=.1,
                       min_step=1/128, relative_tolerance=1e-6,
                       preferred_penalty=None, log=print):
    """Best-effort initial cleanup, with bounded adaptive penalty selection.

    Increase lambda by decades from penalty_min while the stage endpoint meets
    the target; after a miss, bisect the logarithmic bracket. This is a bounded
    heuristic, not a monotonicity or global-optimality assumption about the
    erroneous machine. Every stage starts from the best retained state.

    Retain the minimum sum of squared total trims among ALL accepted states
    meeting the target and outer bounds (including the input). Without a target
    state, prefer the usable state with smallest worst-plane BPM RMS, then
    smallest trim norm. If none is usable, restore the input and report not
    ready. Ordinary stalls/budget exhaustion return diagnostics, not errors.
    For interleaved recovery, an optional previously successful penalty is tried
    first. Return if a retained state meets the preferred BPM target; otherwise
    run the normal search from the best retained state. This extra attempt counts
    against the same penalty/iteration budgets. No optimality across untried
    penalties is claimed for this shortcut.
    """
    if (not corrections or not 0 < target_bpm_rms <= max_bpm_rms
            or not np.isfinite(max_bpm_rms) or not 0 < max_bpm_abs < np.inf
            or not 0 < penalty_min <= penalty_max < np.inf
            or not 0 < penalty_log_tolerance < np.inf
            or min(max_penalty_trials, max_total_iterations, max_iterations) < 1):
        raise ValueError('Invalid initial orbit cleanup settings')
    if preferred_penalty is not None and not penalty_min <= preferred_penalty <= penalty_max:
        raise ValueError('Preferred penalty must be within the search bounds')
    tw = initial_twiss if initial_twiss is not None else line.twiss4d(chrom=False)
    knobs = [name for c in corrections for name in c.knobs]
    if len(set(knobs)) != len(knobs):
        raise ValueError('Correction objects must have disjoint knobs')

    def describe(twiss):
        metrics = {c.plane: c.metrics(twiss) for c in corrections}
        finite = all(np.isfinite(v) for m in metrics.values() for v in m.values())
        rms = max(m['bpm_rms'] for m in metrics.values()) if finite else np.inf
        ready = (finite and rms <= max_bpm_rms
                 and max(m['bpm_max'] for m in metrics.values()) <= max_bpm_abs)
        target = ready and rms <= target_bpm_rms
        norm = float(sum(np.sum(c.strengths()**2) for c in corrections))
        rank = ((0, norm, rms) if target else
                (1, rms, norm) if ready else (2, np.inf, np.inf))
        return dict(metrics=metrics, ready=bool(ready), target_met=bool(target),
                    total_trim_squared=norm, rank=rank)

    best = describe(tw)
    best.update(twiss=tw, strengths={k: float(line[k]) for k in knobs},
                source=dict(stage='input', penalty=None, iteration=None))
    history = []

    def retain(twiss, penalty, iteration):
        nonlocal best
        candidate = describe(twiss)
        if candidate['rank'] < best['rank']:
            candidate.update(twiss=twiss, strengths={k: float(line[k]) for k in knobs},
                             source=dict(stage=len(history), penalty=float(penalty),
                                         iteration=iteration))
            best = candidate

    low, high = None, None
    penalty = penalty_min if preferred_penalty is None else preferred_penalty
    trying_preferred = preferred_penalty is not None
    preferred_accepted = False
    attempted = 0
    stop_reason = 'penalty_budget'
    try:
        for _ in range(max_penalty_trials):
            line.set(best['strengths'])
            tw, stages = cleanup_closed_orbit(
                line, corrections, [penalty], initial_twiss=best['twiss'],
                max_iterations=min(max_iterations, max_total_iterations-attempted),
                min_step=min_step, relative_tolerance=relative_tolerance,
                max_bpm_rms=max_bpm_rms, max_bpm_abs=max_bpm_abs,
                on_accept=retain, log=log)
            stage = stages[0]
            stage['endpoint_target_met'] = describe(tw)['target_met']
            history.append(stage)
            attempted += stage['iterations_attempted']
            if trying_preferred:
                trying_preferred = False
                if best['target_met']:
                    preferred_accepted = True
                    stop_reason = 'preferred_penalty_target_met'
                    break
                # The hint failed: use the ordinary search, retaining its best
                # usable state and charging this attempt to the shared budget.
                penalty = penalty_min
                if attempted >= max_total_iterations:
                    stop_reason = 'iteration_budget'
                    break
                continue
            if attempted >= max_total_iterations:
                stop_reason = 'iteration_budget'
                break
            if stage['endpoint_target_met']:
                low = penalty
                if penalty == penalty_max:
                    stop_reason = 'upper_penalty_bound'
                    break
            else:
                high = penalty
                if low is None:
                    stop_reason = ('stalled' if stage['stop_reason'] == 'no_acceptable_step'
                                   else 'lower_penalty_target_unmet')
                    break
            if high is None:
                penalty = min(penalty * 10., penalty_max)
            elif np.log10(high/low) <= penalty_log_tolerance:
                stop_reason = 'penalty_bracket_converged'
                break
            else:
                penalty = float(np.sqrt(low * high))
    finally:
        # Also leave the best accepted machine installed on interruption.
        line.set(best['strengths'])

    search_stop_reason = stop_reason
    if (not any(s['iterations'] for s in history)
            and stop_reason not in ('iteration_budget', 'penalty_budget')):
        stop_reason = 'stalled'
    report = dict(target_met=best['target_met'], ready_for_optics=best['ready'],
                  status='ready' if best['ready'] else 'not_ready',
                  stop_reason=stop_reason, search_stop_reason=search_stop_reason,
                  selected_state=best['source'],
                  preferred_penalty_accepted=preferred_accepted,
                  after=best['metrics'], total_trim_squared=best['total_trim_squared'],
                  history=history, iterations_attempted=attempted,
                  twiss_trials=sum(s['twiss_trials'] for s in history),
                  settings=dict(target_bpm_rms=target_bpm_rms, max_bpm_rms=max_bpm_rms,
                      max_bpm_abs=max_bpm_abs, penalty_min=penalty_min,
                      penalty_max=penalty_max, max_penalty_trials=max_penalty_trials,
                      max_total_iterations=max_total_iterations,
                      max_iterations=max_iterations,
                      preferred_penalty=preferred_penalty,
                      penalty_log_tolerance=penalty_log_tolerance, min_step=min_step,
                      relative_tolerance=relative_tolerance))
    log(f'Initial orbit cleanup: {report["status"]}; target met: '
        f'{report["target_met"]}; stop: {stop_reason}; selected: {best["source"]}')
    return best['twiss'], report
