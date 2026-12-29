"""Orbit correction, including live BPM alignment and orbit metrics."""

from copy import copy
from types import SimpleNamespace
import numpy as np
import xtrack as xt

from fccee_tuning.corrections.measurement import Measurement, alignment_refs, aligned_positions
from fccee_tuning.corrections.correction import Correction
from fccee_tuning.corrections.correction_optimizer import CorrectionOptimizer
from fccee_tuning.responses.response_builders import orbit_response
from fccee_tuning.machine.machine_layout import bpm_names


__all__ = ['install_orbit_knobs', 'build_orbit_correction', 'OrbitCorrection']


DEFAULT_ORBIT_CORR_SETTINGS = SimpleNamespace(
    orbit_tol=1e-5,
    rcond=1e-6,
    corrector_weight=0.,  # metres/radian; zero disables the strength penalty.
)


DEFAULT_ORBIT_CLEANUP_SETTINGS = SimpleNamespace(
    bpm_scale=50e-6, kick_scale=100e-6, noise_std=0.,
    target_bpm_rms=50e-6, max_bpm_rms=100e-6, max_bpm_abs=2e-3,
    corrector_strength_weight_min=1e-3, corrector_strength_weight_max=100.,
    weight_log_tolerance=.1,
    max_weight_trials=12, max_total_iterations=90, max_iterations=15,
    max_backtracks=7, relative_tolerance=1e-6,
)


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
    monitor_names = bpm_names(layout)
    corrector_names = [
        [n for n in line.element_names if n.startswith(prefix)]
        for prefix in ('hcor_', 'vcor_')
    ]
    orbit_knobs = [f'orbit_corr_{name}_{plane}'
                   for plane, names in zip('xy', corrector_names) for name in names]
    assert all(knob not in line.vars for knob in orbit_knobs), 'Orbit correction knobs already exist'
    line['on_orbit_corr'] = 1.0
    for plane, names, field, sign in zip('xy', corrector_names, ('knl', 'ksl'), (-1, 1)):
        for name in names:
            knob = f'orbit_corr_{name}_{plane}'
            line[knob] = 0.0
            getattr(line.ref[name], field)[0] += (
                sign * line.ref['on_orbit_corr'] * line.ref[knob]
            )
    line.steering_monitors_x = line.steering_monitors_y = monitor_names
    line.steering_correctors_x, line.steering_correctors_y = corrector_names
    print('BPMs:', len(monitor_names), 'H/V correctors:', [len(n) for n in corrector_names])

    circuits = line.metadata.setdefault('correction_knobs', {})
    circuits['orbit'] = {
        plane: dict(
            knobs=[f'orbit_corr_{name}_{plane}' for name in names],
            correctors=names, monitors=monitor_names, units='rad')
        for plane, names in zip('xy', corrector_names)
    }
    circuits.setdefault('switches', {})['orbit'] = 'on_orbit_corr'
    circuits['added_correctors'] = added_correctors
    return orbit_knobs


def build_orbit_correction(line, reference_twiss, *, settings=None, rng=None, measurement=None, responses=None):
    """Prepare both planes for global orbit correction and the strength-weight search."""
    settings = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS if settings is None else settings)
    _validate_settings(settings)
    if measurement is None:
        measurement = OrbitMeasurement(line=line, noise_std=settings.noise_std, rng=rng)
    elif measurement.line is not line:
        raise ValueError('Measurement must use the supplied line')
    reference_reading = measurement.from_twiss(twiss=reference_twiss, ideal=True)
    orbit_settings = copy(DEFAULT_ORBIT_CORR_SETTINGS)
    orbit_settings.orbit_tol = settings.target_bpm_rms
    orbit_settings.corrector_weight = 0.
    orbit_settings.rcond = 0.  # The strength penalty already damps weak modes.
    optimizers = []
    for plane in 'xy':
        opt = build_orbit_corr_optimizer(line=line, reference_twiss=reference_twiss, plane=plane,
            measurement=measurement, orbit_reading=reference_reading, settings=orbit_settings,
            response=None if responses is None else responses[plane],
            bpm_weight=1 / settings.bpm_scale, kick_weight=settings.kick_scale)
        optimizers.append(opt)
    return OrbitCorrection(line=line, optimizers=optimizers, measurement=measurement, settings=settings)


class OrbitCorrection(Correction):
    """Fit both planes with one gain per orbit, relative to the declared BPM targets.

    Global cleanup uses correct() with a fixed strength weight and BPM bounds.
    IP feedback applies full unregularized steps and checks its own tolerances.
    """

    knob_regularization_target = 0.
    retry_set_errors = False

    def __init__(self, line, *, optimizers, measurement, settings=None):
        self.line = line
        self.settings = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS) if settings is None else settings
        self.optimizers, self.measurement = optimizers, measurement
        self.targets = {opt.plane: bpm_targets(opt) for opt in optimizers}
        self.knobs = [name for opt in optimizers for name in opt.knob_names]
        if len(set(self.knobs)) != len(self.knobs):
            raise ValueError('The two planes must have disjoint correction knobs')
        self.corrector_strength_weight = 0.
        self.stage_index = 'orbit_correction'

    _snapshot_fields = Correction._snapshot_fields + (
        'corrector_strength_weight', 'stage_index')

    @property
    def default_gains(self):
        return tuple(2.**-i for i in range(self.settings.max_backtracks + 1))

    @property
    def knob_regularization_weight(self):
        # Xdeps squares its weight. The cleanup schedule weights the squared kick.
        return np.sqrt(self.corrector_strength_weight)

    def state_from_orbit(self, orbit_reading, source=None):
        """Project one BPM readout onto the two declared orbit targets."""
        state = OrbitState(orbit_reading=orbit_reading, optimizers=self.optimizers, settings=self.settings,
                           source=source, targets=self.targets)
        # The orbit already contains the trim readbacks, even for an earlier point.
        self._capture_settings(orbit_reading.acquisition, knob_values=state.strengths)
        return state

    def retain(self, orbit_state):
        super().retain(orbit_state)
        self.retained_metrics = orbit_state.metrics

    def measure(self):
        orbit_reading = self.measurement.run(co_guess=self.retained_reading.orbit_reading.particle_on_co)
        return self.state_from_orbit(orbit_reading, dict(stage=self.stage_index,
            corrector_strength_weight=self.corrector_strength_weight, iteration=self.iterations_attempted))

    def _planes(self, orbit_state):
        options = self._fit_options(orbit_state)
        strengths = options.pop('knob_values')
        start = 0
        for opt in self.optimizers:
            stop = start + len(opt.knob_names)
            yield opt, slice(start, stop), dict(knob_values=strengths[start:stop], **options)
            start = stop

    def _direction(self, orbit_state):
        return np.concatenate([opt.correction_direction(orbit_state.orbit_reading, **options)
                               for opt, _, options in self._planes(orbit_state)])

    def objective(self, orbit_state, *, return_residual=False):
        # Reuse both sums when the search changes weight at the same orbit.
        cost = (orbit_state.scaled_bpm_sum_squared
                + self.corrector_strength_weight * orbit_state.scaled_trim_sum_squared)
        if return_residual:
            residual = np.concatenate([
                opt.weighted_residual(orbit_state.orbit_reading, knob_values=options['knob_values'])
                for opt, _, options in self._planes(orbit_state)])
            return cost, residual
        return cost

    def predicted_objective(self, orbit_state, dk, *, return_change=False):
        dk = np.asarray(dk, dtype=float)
        if dk.shape != orbit_state.strengths.shape:
            raise ValueError('Expected one increment per orbit corrector')
        return sum(
            opt.predicted_objective(orbit_state.orbit_reading, dk[indices], return_change=return_change, **options)
            for opt, indices, options in self._planes(orbit_state))

    def is_accepted(self, candidate_state, orbit_state, *, return_info=False):
        before, after = self.objective(orbit_state), self.objective(candidate_state)
        improves_bounds = not orbit_state.ready and candidate_state.bpm_bound_ratio < orbit_state.bpm_bound_ratio
        accepted = bool(np.isfinite(after) and after < before and (candidate_state.ready or improves_bounds))
        if not return_info:
            return accepted
        small = (orbit_state.ready and candidate_state.ready
                 and abs(before - after) <= self.settings.relative_tolerance * max(before, 1e-30))
        return accepted, dict(objective=after, metrics=candidate_state.metrics,
                              within_bounds=candidate_state.ready, small_change=small)

    def _goal(self, orbit_state):
        # Keep minimizing at this weight even inside the preferred BPM bounds.
        return False

    def _scan_options(self, dk, current_cost):
        self.retained_objective = self.objective(self.retained_reading)
        return {}

    def _trial_stop_reason(self, trial):
        if trial.get('small_change'):
            return 'small_objective_change'

    def _format_trial(self, row):
        objective = row.pop('objective')
        if objective is None:
            del row['metrics']
        else:
            row['objective_after'] = objective
        row.pop('small_change', None)

    def _finish_step(self, row, solver, previous):
        if self.scan_stop_reason:
            return self.scan_stop_reason
        if not row['accepted']:
            return 'no_acceptable_step'

    def correct(self, orbit_reading=None, *, corrector_strength_weight, co_guess=None,
                max_iterations=None, stage_index='orbit_correction', on_iteration=None, require_ready=False):
        """Fit both planes even when the input meets the preferred RMS target.

        Start from the supplied orbit or measure once with co_guess. Retry
        smaller gains from the last accepted settings and closed orbit.
        Stop on a small change of either sign only when both readings are
        within bounds. Keep a small improvement and roll back a small loss.
        Return the retained orbit and the trial report.
        """
        self._reset_iterations()
        if orbit_reading is None:
            orbit_reading = self.measurement.run(co_guess=co_guess)
        self.stage_index = stage_index
        self.corrector_strength_weight = float(corrector_strength_weight)
        source = dict(stage='input', corrector_strength_weight=None, iteration=None)
        self.retain(self.state_from_orbit(orbit_reading, source))
        self.restore()
        self.report = report = dict(corrector_strength_weight=self.corrector_strength_weight, trials=[])

        def notify(row):
            on_iteration(self.retained_reading, self.iterations_attempted, row['accepted'])

        if max_iterations is None:
            max_iterations = self.settings.max_iterations
        result = self._iterate(max_iterations=max_iterations, initial_objective=self.objective(self.retained_reading),
                               report=notify if on_iteration is not None else None)
        endpoint = self.retained_reading
        report.update(iterations_attempted=self.iterations_attempted, stop_reason=result['stop_reason'],
                      endpoint_target_met=endpoint.target_met, ready=endpoint.ready, metrics=endpoint.metrics)
        if require_ready and not endpoint.ready:
            raise ValueError('Orbit correction endpoint is outside the BPM bounds')
        return SimpleNamespace(orbit_reading=endpoint.orbit_reading, report=report)


class OrbitMeasurement(Measurement):
    """Acquire closed-orbit BPM readings with optional Gaussian noise and correction trims.

    Parameters
    ----------
    line : xtrack.Line
        Machine with installed orbit knobs and optional BPM alignment errors.
    observation_names : sequence of str, optional
        Read only these BPMs without collecting correction trims.
    apply_alignment : bool, optional
        Apply the installed BPM offsets and rolls. Defaults to True.
    noise_std : float, optional
        Independent Gaussian RMS per BPM and plane, in metres. Default is zero.
    rng : numpy.random.Generator, optional
        Persistent readout stream, required when noise_std is nonzero.
    **twiss_kwargs
        Additional Twiss options, such as ``co_guess`` or aperture settings.
        Use the 5D orbit with radiation, or 4D when radiation is off.

    Notes
    -----
    Both correction planes can share this action. Alignment references are
    resolved once, but their values remain live during an error ramp. Offsets
    and rolls belong only to the simulated readout, never to the response model.
    Rebuild after changing BPM names, correction knobs or alignment metadata.
    """

    def __init__(self, line, *, noise_std=0., rng=None, observation_names=None,
                 apply_alignment=True, **twiss_kwargs):
        super().__init__(line=line, rng=rng, **dict(twiss_kwargs, only_orbit=True))
        self.noise_std = noise_std
        if observation_names is None:
            circuits = line.metadata['correction_knobs']['orbit']
            self.bpm_names = list(dict.fromkeys(
                circuits['x']['monitors'] + circuits['y']['monitors']))
            self.knob_names = list(dict.fromkeys(
                circuits['x']['knobs'] + circuits['y']['knobs']))
        else:
            self.bpm_names = list(observation_names)
            self.knob_names = []
        self.alignment_refs = alignment_refs(line, self.bpm_names) if apply_alignment else None
        self.knob_refs = [line.vars[name].xdeps for name in self.knob_names]

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        indices = twiss.rows.indices[self.bpm_names]
        data = dict(name=np.array(self.bpm_names), bx=twiss.x[indices].copy(),
                    by=twiss.y[indices].copy())
        data.update(zip(self.knob_names, [ref.value for ref in self.knob_refs]))
        if 'particle_on_co' in twiss:
            data['particle_on_co'] = twiss.particle_on_co
        return xt.Table(data, col_names=['name', 'bx', 'by'])

    def _apply_systematics(self, reading, twiss):
        positions = SimpleNamespace(x=reading.bx, y=reading.by)
        reading.bx, reading.by = aligned_positions(positions, self.alignment_refs)

    def _apply_noise(self, reading):
        if self.noise_std:
            noise = self.rng.normal(scale=self.noise_std, size=(2, len(self.bpm_names)))
            reading.bx += noise[0]
            reading.by += noise[1]
        reading.uncertainty.update(bx=self.noise_std, by=self.noise_std)

    def _validate(self, reading):
        if not (np.all(np.isfinite([reading.bx, reading.by]))
                and np.all(np.isfinite([reading[name] for name in self.knob_names]))):
            raise ValueError('Non-finite closed-orbit BPM reading or correction trim')


def orbit_fit_response(optimizer):
    """Select physical kicks by Vary name and place BPM and trim rows in Target order."""
    circuits = optimizer.line.metadata['correction_knobs']['orbit'][optimizer.plane]
    magnets = dict(zip(circuits['knobs'], circuits['correctors'], strict=True))
    correctors = [magnets[name] for name in optimizer.knob_names]
    bpm = orbit_response(optimizer.reference_twiss, optimizer.monitor_names, correctors, optimizer.plane)
    if len(bpm) == len(optimizer.targets):
        return bpm
    matrix = np.zeros((len(optimizer.targets), len(correctors)))
    matrix[optimizer.bpm_rows] = bpm
    columns = {name: i for i, name in enumerate(optimizer.knob_names)}
    for i, target in enumerate(optimizer.targets):
        if isinstance(target.tar, str):
            matrix[i, columns[target.tar]] = 1.
    return matrix


def build_orbit_corr_optimizer(line, reference_twiss, *, plane, settings=None,
                               measurement=None, orbit_reading=None, target_orbit_reading=None, response=None,
                               bpm_weight=None, kick_weight=1., use_response_weights=False, **twiss_kwargs):
    """Build a fixed-response BPM correction with optional strength penalty.

    A raw matrix or exported Xdeps response covers all rows, including any
    strength targets. IP feedback uses the cached weights for each row and
    column with its own incoming orbit as the target. Global correction
    checks the cached weights against the current declarations.

    By default the cost is mean((b - target)**2) + corrector_weight**2
    * mean(theta**2), where theta includes any existing threading trims.
    The RMS goal uses only BPMs. Both planes can share a measurement.
    Supply measurement options when constructing the shared action.
    """
    if plane not in ('x', 'y'):
        raise ValueError('Orbit plane must be x or y')
    if settings is None:
        settings = copy(DEFAULT_ORBIT_CORR_SETTINGS)
    if not np.isfinite(settings.orbit_tol) or settings.orbit_tol <= 0:
        raise ValueError('orbit_tol must be finite and positive')
    if not np.isfinite(settings.corrector_weight) or settings.corrector_weight < 0:
        raise ValueError('corrector_weight must be finite and nonnegative')
    if measurement is None:
        measurement = OrbitMeasurement(line=line, **twiss_kwargs)
    elif measurement.line is not line or twiss_kwargs:
        raise ValueError('Use a measurement for this line and set Twiss options on that action')
    measurement.reference_twiss = reference_twiss
    if orbit_reading is None:
        orbit_reading = measurement.from_twiss(twiss=reference_twiss)

    # Vary the correctors in this plane, with kicks in physical units.
    circuits = line.metadata['correction_knobs']['orbit'][plane]
    monitors = circuits['monitors']
    vary = [xt.Vary(name, step=1e-7, weight=kick_weight) for name in circuits['knobs']]
    if not monitors or not vary:
        raise ValueError('Orbit correction needs BPMs and correctors')

    # Target zero or the incoming orbit, optionally penalizing total kicks.
    key = 'b' + plane
    if bpm_weight is None:
        bpm_weight = 1 / np.sqrt(len(monitors))
    desired = (np.zeros(len(monitors)) if target_orbit_reading is None else
               target_orbit_reading[key][target_orbit_reading.rows.indices[monitors]])
    targets = [measurement.target(key, at=name, value=value, tol=settings.orbit_tol,
                                  weight=bpm_weight, tag=f'{key}@{name}')
               for name, value in zip(monitors, desired, strict=True)]
    if settings.corrector_weight > 0:
        targets += [measurement.target(v.name, value=0., tol=1e-15,
                    weight=settings.corrector_weight / np.sqrt(len(vary)),
                    tag=f'strength@{v.name}') for v in vary]

    # IP feedback keeps the weights used to calibrate the response.
    if use_response_weights:
        layout = response['layout']
        for t, weight in zip(targets, layout['target_weights'], strict=True):
            t.weight = weight
        for v, weight in zip(vary, layout['knob_weights'], strict=True):
            v.weight = weight

    # Build the optimizer and identify its BPM rows for diagnostics.
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference_twiss, settings=settings,
        action_results={measurement: orbit_reading},
        compute_metrics=compute_metrics, goal=goal, print_metrics=print_metrics,
        name=f'orbit {plane}',
        vary=vary, targets=targets)
    optimizer.plane = plane
    optimizer.knob_names = [v.name for v in optimizer.vary]
    optimizer.bpm_rows = []
    for i, target in enumerate(optimizer.targets):
        key = target.tar
        if target.optimize_log:
            raise ValueError(f'Analytical orbit response requires a linear target: {key}')
        if isinstance(key, tuple) and key[0] == 'b' + plane:
            optimizer.bpm_rows.append(i)
        elif not isinstance(key, str) or key not in optimizer.knob_names:
            raise ValueError(f'Unsupported analytical orbit target: {key}')
    if not optimizer.bpm_rows:
        raise ValueError('Orbit correction needs at least one BPM target')
    bpms = [optimizer.targets[i] for i in optimizer.bpm_rows]
    optimizer.monitor_names = [t.tar[1] for t in bpms]
    optimizer.monitor_indices = orbit_reading.rows.indices[optimizer.monitor_names]
    optimizer.bpm_weights = np.array([t.weight for t in bpms])
    optimizer.kick_scales = np.array([v.weight for v in optimizer.vary])
    optimizer.rcond = settings.rcond
    optimizer.corrector_weight = settings.corrector_weight
    optimizer.orbit_tol = settings.orbit_tol
    optimizer.set_response(orbit_fit_response(optimizer) if response is None else response)
    return optimizer


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def bpm_targets(optimizer):
    """Select only BPM rows, wherever the strength targets appear."""
    return np.array([optimizer.targets[i].value for i in optimizer.bpm_rows])


def plane_values(optimizer, orbit_reading, *, target=None):
    """Select BPMs and trim readbacks in optimizer order. A target is in the same BPM order."""
    readings = orbit_reading['b' + optimizer.plane][optimizer.monitor_indices]
    if target is not None:
        readings = readings - target
    strengths = np.array([orbit_reading[name] for name in optimizer.knob_names])
    return readings, strengths


def plane_metrics(readings, strengths):
    """Report one plane's BPM errors in metres and installed kicks in radians."""
    return dict(bpm_rms=rms(readings), bpm_max=float(np.max(np.abs(readings))),
                kick_rms=rms(strengths), kick_max=float(np.max(np.abs(strengths))))


def within_bpm_bounds(rms, peak, settings):
    """Both limits are inclusive. The preferred cleanup target can be tighter."""
    return bool(np.isfinite(rms) and np.isfinite(peak)
                and rms <= settings.max_bpm_rms and peak <= settings.max_bpm_abs)


def full_orbit_ready(orbit_reading, settings):
    """Global optics requires both coordinates at every BPM, including unselected monitors."""
    return all(within_bpm_bounds(rms(values), np.max(np.abs(values)), settings)
               for values in (orbit_reading.bx, orbit_reading.by))


def compute_metrics(optimizer, orbit_reading):
    """Score the declared BPM targets and the total trim penalty for one plane."""
    plane = optimizer.plane
    readings, strengths = plane_values(optimizer, orbit_reading, target=bpm_targets(optimizer))
    metrics = plane_metrics(readings, strengths)
    valid = np.all(np.isfinite(orbit_reading.bx)) and np.all(np.isfinite(orbit_reading.by))
    bpm_rms = metrics['bpm_rms'] if valid else np.inf
    objective = optimizer.objective(orbit_reading, knob_values=strengths) if valid else np.inf
    return {f'orbit_{plane}_rms': bpm_rms,
            f'orbit_{plane}_corrector_rms': metrics['kick_rms'],
            f'orbit_{plane}_corrector_max': metrics['kick_max'],
            f'orbit_{plane}_objective': objective}


def goal(optimizer, orbit_reading):
    """Check the BPM RMS goal using the supplied measurement.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        Optimizer with the orbit tolerance in metres.
    orbit_reading : xtrack.Table
        Already acquired readings.

    Returns
    -------
    passed : bool
        Whether the selected plane meets its BPM RMS tolerance.
    """
    return optimizer.compute_metrics(orbit_reading)[f'orbit_{optimizer.plane}_rms'] <= optimizer.orbit_tol


def print_metrics(optimizer, orbit_reading, *, log=print):
    """Report BPM and corrector RMS without a new measurement.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        Orbit correction optimizer.
    orbit_reading : xtrack.Table
        Already acquired readings and trim readbacks.
    log : callable, optional
        Receives the formatted message.
    """
    metrics = optimizer.compute_metrics(orbit_reading)
    rms = metrics[f'orbit_{optimizer.plane}_rms']
    strength_rms = metrics[f'orbit_{optimizer.plane}_corrector_rms']
    log(f'Orbit {optimizer.plane}: RMS {1e6 * rms:.3f} um '
        f'(goal {1e6 * optimizer.orbit_tol:.3f} um), '
        f'corrector RMS {1e6 * strength_rms:.3f} urad')


class OrbitState:
    """Retain one orbit, its trim readbacks and the quantities used to rank endpoints.

    The global fit measures displacement from zero. IP fits supply the incoming
    orbit as their target. Keep the two scaled sums separate so changing the
    strength weight needs no new reading or residual calculation.
    """

    def __init__(self, *, orbit_reading, optimizers, settings, source, targets=None):
        self.orbit_reading = orbit_reading
        self.source = source
        self.metrics = {}
        strengths = {}
        self.scaled_bpm_sum_squared = self.scaled_trim_sum_squared = 0.
        for opt in optimizers:
            plane = opt.plane
            target = None if targets is None else targets[plane]
            readings, kicks = plane_values(opt, orbit_reading, target=target)
            self.metrics[plane] = plane_metrics(readings, kicks)
            strengths[plane] = kicks
            self.scaled_bpm_sum_squared += float(np.sum((readings * opt.bpm_weights)**2))
            self.scaled_trim_sum_squared += float(np.sum((kicks / opt.kick_scales)**2))

        self.strengths = np.concatenate([strengths['x'], strengths['y']])
        self.strengths_x, self.strengths_y = np.split(self.strengths, [len(strengths['x'])])
        self.total_trim_squared = float(np.sum(self.strengths**2))
        if all(np.isfinite(value) for metrics in self.metrics.values() for value in metrics.values()):
            self.worst_bpm_rms = max(m['bpm_rms'] for m in self.metrics.values())
            peak = max(m['bpm_max'] for m in self.metrics.values())
        else:
            self.worst_bpm_rms = peak = np.inf
        self.ready = within_bpm_bounds(self.worst_bpm_rms, peak, settings)
        self.target_met = bool(self.ready and self.worst_bpm_rms <= settings.target_bpm_rms)
        self.bpm_bound_ratio = max(self.worst_bpm_rms / settings.max_bpm_rms,
                                   peak / settings.max_bpm_abs)

    @property
    def twiss(self):
        return self.orbit_reading.twiss

    @property
    def acquisition(self):
        return self.orbit_reading.acquisition

    def better_than(self, other):
        """Prefer usable states, then target states. Exact ties retain the earlier state."""
        if not self.ready:
            return False
        if not other.ready:
            return True
        if self.target_met != other.target_met:
            return self.target_met
        if self.target_met:
            return (self.total_trim_squared, self.worst_bpm_rms) < (
                other.total_trim_squared, other.worst_bpm_rms)
        return (self.worst_bpm_rms, self.total_trim_squared) < (
            other.worst_bpm_rms, other.total_trim_squared)


def _validate_settings(settings):
    """Reject invalid controls before measuring or changing the machine.

    Parameters
    ----------
    settings : types.SimpleNamespace
        Cleanup scales, bounds, weight range and iteration budgets.
    """
    positive = ('bpm_scale', 'kick_scale', 'target_bpm_rms', 'max_bpm_rms',
                'max_bpm_abs', 'corrector_strength_weight_min',
                'corrector_strength_weight_max', 'weight_log_tolerance')
    if any(not np.isfinite(getattr(settings, name)) or getattr(settings, name) <= 0
           for name in positive):
        raise ValueError('Cleanup scales, bounds and weights must be finite and positive')
    if (settings.target_bpm_rms > settings.max_bpm_rms
            or settings.corrector_strength_weight_min > settings.corrector_strength_weight_max):
        raise ValueError('Invalid cleanup target/bound or weight range')
    for name in ('max_weight_trials', 'max_total_iterations', 'max_iterations', 'max_backtracks'):
        value = getattr(settings, name)
        minimum = 0 if name == 'max_backtracks' else 1
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f'Invalid cleanup {name}')
    if not np.isfinite(settings.relative_tolerance) or settings.relative_tolerance < 0:
        raise ValueError('Invalid relative objective tolerance')


def orbit_feedback_sources():
    """Identify the orbit state and direction used by nominal IP feedback."""
    return (bpm_targets, rms, plane_values, plane_metrics, within_bpm_bounds,
            OrbitState.__init__, OrbitCorrection.__init__, OrbitCorrection.state_from_orbit,
            OrbitCorrection._planes, OrbitCorrection._direction)
