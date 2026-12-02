"""Reusable single-particle trajectory measurements for commissioning."""

from types import SimpleNamespace

import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from response_builders import trajectory_response


COORDINATES = ('x', 'px', 'y', 'py', 'zeta', 'delta')


class TrajectoryMeasurement(xt.Action):
    """Acquire trajectories with reusable geometry and launch data.

    Parameters
    ----------
    line : xtrack.Line
        Machine with a built CPU tracker, radiation disabled and installed BPM
        alignment variables in its tuning metadata.
    bpm_names : sequence of str
        BPM element names, in the desired output order within each turn.
    end : int or str or None, optional
        Exclusive element index or name on the last turn. None means ring end.
    num_turns : int, optional
        Number of turns, including the final partial turn. Default is 1.
    enable_apertures : bool, optional
        Apply local and global aperture checks. Default is False.

    Notes
    -----
    Geometry and launch data are fixed at construction. Rebuild after changing
    element lengths/order, the reference particle, BPM selection or turn range.
    Corrector strengths, aperture policy and BPM alignment values may change.
    """

    def __init__(self, line, bpm_names, *, end=None, num_turns=1,
                 enable_apertures=False):
        if num_turns < 1 or int(num_turns) != num_turns:
            raise ValueError('num_turns must be a positive integer')
        if not len(bpm_names):
            raise ValueError('At least one BPM is required')
        self.line = line
        self.tracker = line.tracker
        self.bpm_names = tuple(bpm_names)
        self.num_turns = int(num_turns)
        self.enable_apertures = enable_apertures
        self.n_elements = len(line.element_names)
        self.stop = self.n_elements if end is None else (
            line.element_names.index(end) if isinstance(end, str) else int(end))
        if not 0 < self.stop <= self.n_elements:
            raise ValueError('end must be after the start and within the ring')
        self.init_particle = line.build_particles(x=0., px=0., y=0., py=0., zeta=0., delta=0.)

        table = line.get_table()
        indices = table.rows.indices[list(self.bpm_names)]
        turns = np.arange(self.num_turns)[:, None]
        unwrapped_indices = turns * self.n_elements + indices[None, :]
        self.bpm_enabled = unwrapped_indices < (self.num_turns - 1) * self.n_elements + self.stop
        self.unwrapped_indices = unwrapped_indices[self.bpm_enabled]
        self.base_table = xt.Table(dict(
            name=np.broadcast_to(table.name[indices], unwrapped_indices.shape)[self.bpm_enabled],
            turn=np.broadcast_to(turns, unwrapped_indices.shape)[self.bpm_enabled],
            s=(turns * table.s[-1] + table.s[indices])[self.bpm_enabled]))
        self.alignment_refs = None

    def run(self, allow_failure=False):
        """Track a fresh copy of the zero-coordinate launch particle.

        Parameters
        ----------
        allow_failure : bool, optional
            Accepted for action-interface compatibility. Lost or non-finite
            observations always remain invalid; tracking exceptions propagate.

        Returns
        -------
        trajectory : xtrack.Table
            Independent arrays of BPM names, zero-based turn numbers, unwrapped
            longitudinal positions ``s`` in metres, the six particle coordinates
            and a boolean ``valid`` mask. Columns ``bx`` and ``by`` contain BPM
            readings in metres. Unreached or non-finite observations have
            ``valid=False`` and NaN coordinates/readings. The final tracked
            particle is stored as metadata at ``trajectory.particle``.

        Raises
        ------
        ValueError
            If the tracker has changed since construction.

        Notes
        -----
        Coordinates remain continuous across turns. RF kicks are disabled and
        aperture flags follow ``self.enable_apertures``; these settings remain in place
        after tracking. Radiation must already be disabled.
        """
        if self.line.tracker is not self.tracker:
            raise ValueError('Tracker changed; rebuild the trajectory measurement')
        flags = self.tracker.track_flags
        flags.XS_FLAG_KILL_CAVITY_KICK = True
        flags.XS_FLAG_IGNORE_GLOBAL_APERTURE = not self.enable_apertures
        flags.XS_FLAG_IGNORE_LOCAL_APERTURE = not self.enable_apertures
        particle = self.init_particle.copy()
        self.line.track(particle, ele_stop=self.stop, num_turns=self.num_turns,
                        multi_element_monitor_at=self.bpm_names)
        trajectory = self._read_trajectory(particle)
        trajectory['bx'], trajectory['by'] = self.bpm_readings(trajectory)
        trajectory['particle'] = particle
        return trajectory

    def _read_trajectory(self, particle):
        """Copy the most recent monitor data and mask invalid observations.

        Parameters
        ----------
        particle : xtrack.Particles
            Tracked particle whose final position determines the reached BPMs.

        Returns
        -------
        trajectory : xtrack.Table
            Independent trajectory arrays with NaN coordinates at invalid BPMs.
        """
        monitor = self.line.record_multi_element_last_track
        # Unwrapped index where tracking stopped (loss or requested endpoint).
        # Only BPMs before this index are considered reached.
        final_unwrapped_index = (
            int(particle.at_turn[0]) * self.n_elements + int(particle.at_element[0]))
        mask_valid = self.unwrapped_indices < final_unwrapped_index
        data = {key: values.copy() for key, values in self.base_table.items()}
        for coordinate in COORDINATES:
            data[coordinate] = monitor.get(coordinate, particle_id=0)[self.bpm_enabled].copy()
            mask_valid &= np.isfinite(data[coordinate])
        for coordinate in COORDINATES:
            data[coordinate][~mask_valid] = np.nan
        data['valid'] = mask_valid
        return xt.Table(data)

    def bpm_readings(self, trajectory):
        """Convert positions to BPM readings using current alignment values.

        Parameters
        ----------
        trajectory : xtrack.Table
            Trajectory with the BPM visits and ordering of this measurement.

        Returns
        -------
        x : numpy.ndarray
            Horizontal BPM readings in metres, without measurement noise.
        y : numpy.ndarray
            Vertical BPM readings in metres, without measurement noise.

        Raises
        ------
        ValueError
            If the trajectory BPM names do not match the prepared visits.

        Notes
        -----
        Alignment variable references are resolved on first use. Their values
        are read on every call, including updates to expression-based variables.
        """
        if not np.array_equal(trajectory.name, self.base_table.name):
            raise ValueError('Trajectory BPM visits do not match this measurement')
        if self.alignment_refs is None:
            self.alignment_refs = _alignment_refs(self.line, trajectory.name)
        return _aligned_positions(trajectory, self.alignment_refs)


def build_trajectory_corr_optimizer(measurement, reference, trajectory, *,
                                    plane, bpm_tol, rcond=1e-6, corrector_start=0,
                                    target_mask=None):
    """Build a one-plane optimizer using a shared trajectory action.

    Parameters
    ----------
    measurement : TrajectoryMeasurement
        One- or two-turn acquisition shared by the plane solvers.
    reference : xtrack.TwissTable
        Clean reference optics in the same element order as the tracked line.
    trajectory : xtrack.Table
        Initial result of ``measurement.run()`` at the current corrector values.
        Supplying it avoids tracking during optimizer construction.
    plane : {'x', 'y'}
        Plane to correct, using the corresponding installed orbit trims.
    bpm_tol : float
        Target tolerance and RMS goal over correctable BPMs, in metres, chosen
        by the caller. Every acquired BPM must still be valid and finite.
    rcond : float, optional
        Relative singular-value cutoff. Default is 1e-6, as for orbit correction.
    corrector_start : int, optional
        Inclusive first element index eligible for correction. Earlier trims
        are held fixed. Default is 0, allowing all upstream correctors.
    target_mask : array_like of bool, optional
        Observation rows eligible as targets. Default is all acquired rows.
        Invalid readings outside this mask still fail section validation.

    Returns
    -------
    optimizer : CorrectionOptimizer
        Optimizer with zero BPM-reading targets and the nominal single-pass
        response. ``run_lstsq`` applies a correction without evaluating it;
        pass ``action_results={measurement: trajectory}`` to reuse an acquisition.

    Notes
    -----
    Only installed correctors preceding the last selected BPM are varied.
    BPM rows with exactly zero response to all these correctors are excluded
    from targets and the RMS goal, separately in each plane. No weak-response
    threshold or rank-based BPM selection is applied.
    Rows follow the measurement table; columns follow the installed knob order.
    Both planes may use the same acquisition to compute a combined correction,
    followed by one fresh acquisition to assess it. SVDs are reused by the
    existing solver while the response, weights and active selections stay fixed.
    Iteration, step acceptance and rollback belong to the calling workflow.
    """
    if plane not in ('x', 'y'):
        raise ValueError('Trajectory plane must be x or y')
    if measurement.num_turns not in (1, 2):
        raise ValueError('The trajectory response supports one or two turns only')
    if not np.isfinite(bpm_tol) or bpm_tol <= 0:
        raise ValueError('bpm_tol must be finite and positive')
    monitors = list(measurement.base_table.name)
    if not monitors or not np.array_equal(trajectory.name, monitors):
        raise ValueError('Trajectory BPMs must match a nonempty measurement')
    if target_mask is None:
        target_mask = np.ones(len(monitors), dtype=bool)
    target_mask = np.asarray(target_mask, dtype=bool)
    if target_mask.shape != (len(monitors),) or not np.any(target_mask):
        raise ValueError('target_mask must select at least one observation row')
    line = measurement.line
    circuits = line.metadata['correction_knobs']['orbit'][plane]
    turns = measurement.base_table.turn
    unwrapped_indices = reference.rows.indices[monitors] + turns * measurement.n_elements
    last_bpm = max(unwrapped_indices[target_mask])
    indices = reference.rows.indices[circuits['correctors']]
    correctors, vary = [], []
    for index, corrector, knob in zip(indices, circuits['correctors'], circuits['knobs']):
        if corrector_start <= index < last_bpm:
            correctors.append(corrector)
            vary.append(xt.Vary(knob, step=1e-7))
    if not vary:
        raise ValueError('No installed correctors precede the selected BPMs')
    response = trajectory_response(reference, monitors, correctors, plane, turns=turns)
    mask_correctable = target_mask & np.any(response != 0., axis=1)
    if not np.any(mask_correctable):
        raise ValueError(f'No BPM has a nonzero trajectory response in plane {plane}')
    targets = []
    for row in np.flatnonzero(mask_correctable):
        name, turn = monitors[row], int(turns[row])
        at = name if measurement.num_turns == 1 else (name, turn)
        targets.append(measurement.target('b' + plane, value=0., at=at,
                       tol=bpm_tol, weight=1., tag=f'b{plane}@{name}:turn{turn}'))
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference,
        settings=SimpleNamespace(bpm_tol=bpm_tol, rcond=rcond),
        action_results={measurement: trajectory},
        compute_metrics=compute_metrics, goal=goal, print_metrics=print_metrics,
        name=f'trajectory {plane}', vary=vary, targets=targets)
    optimizer.plane = plane
    optimizer.measurement = measurement
    optimizer.mask_correctable = mask_correctable
    optimizer.rcond = rcond
    optimizer.set_response(response[mask_correctable])
    return optimizer


def correct_trajectory_section(measurement, reference, *, bpm_tol=50e-6,
                               max_iterations=5, max_backtracks=4, rcond=1e-6,
                               corrector_start=0, log=print):
    """Correct one readable section and retain its best accepted settings.

    Parameters
    ----------
    measurement : TrajectoryMeasurement
        Single-turn acquisition from injection to the section endpoint.
    reference : xtrack.TwissTable
        Clean reference optics, in the same element order as the tracked line.
    bpm_tol : float, optional
        Required RMS over correctable BPMs in each plane, in metres.
        Default is 50e-6. All acquired BPMs remain subject to validity checks.
    max_iterations : int, optional
        Maximum number of correction directions. Default is 5.
    max_backtracks : int, optional
        Maximum halvings of each direction. Default is 4, trying gains from
        1 through 1/16. Trials always start at the same accepted baseline.
    rcond : float, optional
        Relative SVD cutoff. Default is 1e-6.
    corrector_start : int, optional
        Inclusive first eligible corrector element index. Default is 0.
        This boundary freezes previously corrected sections.
    log : callable, optional
        Progress output function. Default is print.

    Returns
    -------
    result : types.SimpleNamespace
        Initial and retained trajectories, plane optimizers, scalar trial
        history, number of iterations, ``converged`` and ``status``. Status is
        ``converged``, ``iteration_limit`` or ``stalled``. The latter two are
        nonfatal and leave the best accepted corrector settings installed.

    Raises
    ------
    RuntimeError
        If selected BPM readings are missing, invalid or non-finite, including
        during a trial. Trial failures restore the last accepted correctors.

    Notes
    -----
    Accept only a strict decrease of the sum of squared correctable-BPM RMS
    values, using each plane's fixed response-based mask. Both planes use
    one baseline acquisition and are changed before remeasuring. Responses
    and SVDs are reused. Errors and nonlinear strengths are never changed.
    """
    for name, value in [('max_iterations', max_iterations), ('max_backtracks', max_backtracks)]:
        if not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    trajectory = measurement.run()
    rms_all = _section_rms(measurement, trajectory)
    initial = trajectory
    optimizers = [build_trajectory_corr_optimizer(
        measurement, reference, trajectory, plane=plane, bpm_tol=bpm_tol, rcond=rcond,
        corrector_start=corrector_start)
        for plane in 'xy']
    rms = np.array([opt.compute_metrics(trajectory)['bpm_rms'] for opt in optimizers])
    history = []
    iterations = 0
    status = 'iteration_limit'
    log(f'Section ending at element {measurement.stop}: '
        f'initial correctable BPM RMS x/y = {1e6*rms[0]:.3f}/{1e6*rms[1]:.3f} um; '
        f'all BPMs = {1e6*rms_all[0]:.3f}/{1e6*rms_all[1]:.3f} um')
    for opt in optimizers:
        excluded = list(measurement.base_table.name[~opt.mask_correctable])
        suffix = ' ...' if len(excluded) > 6 else ''
        log(f'  Plane {opt.plane}: {len(excluded)} BPMs excluded from targets/goal '
            f'(zero response): {excluded[:6]}{suffix}')
    for iteration in range(1, max_iterations + 1):
        if np.all(rms <= bpm_tol):
            break
        iterations = iteration
        candidate = _try_trajectory_step(
            optimizers, measurement, trajectory, rms, iteration=iteration,
            max_backtracks=max_backtracks, history=history, log=log)
        if candidate is None:
            status = 'stalled'
            break
        trajectory = candidate
        rms_all = _section_rms(measurement, trajectory)
        rms = np.array([opt.compute_metrics(trajectory)['bpm_rms'] for opt in optimizers])
    converged = bool(np.all(rms <= bpm_tol))
    if converged:
        status = 'converged'
    log(f'Section {status}: correctable BPM RMS x/y = {1e6*rms[0]:.3f}/{1e6*rms[1]:.3f} um; '
        f'all BPMs = {1e6*rms_all[0]:.3f}/{1e6*rms_all[1]:.3f} um; '
        f'goal {1e6*bpm_tol:.3f} um per plane; {iterations} iterations')
    return SimpleNamespace(initial_trajectory=initial, trajectory=trajectory,
                           optimizers=optimizers, history=history,
                           iterations=iterations, converged=converged, status=status)


def thread_trajectory(line, reference, *, section_length=2000., bpm_tol=50e-6,
                      max_iterations=5, max_backtracks=4, rcond=1e-6,
                      enable_apertures=False, log=print):
    """Thread one turn in successive sections with fixed upstream corrections.

    Parameters
    ----------
    line : xtrack.Line
        Prepared machine with a CPU tracker, installed BPMs and orbit trims.
    reference : xtrack.TwissTable
        Clean reference in the same element order, starting at injection.
    section_length : float, optional
        Nominal section length in metres. Default is 2000. Endpoints are the
        first element at or beyond each boundary; the last is ring end.
    bpm_tol : float, optional
        Correctable-BPM RMS goal in each plane, in metres. Default is 50e-6.
    max_iterations : int, optional
        Maximum correction iterations per section. Default is 5.
    max_backtracks : int, optional
        Maximum step halvings per iteration. Default is 4.
    rcond : float, optional
        Relative SVD cutoff. Default is 1e-6.
    enable_apertures : bool, optional
        Enable aperture checks during acquisition. Default is False.
    log : callable, optional
        Progress output function. Default is print.

    Returns
    -------
    result : types.SimpleNamespace
        Final full-turn trajectory, scalar section summaries, varied knob
        names, and ``converged`` indicating whether every section met its goal.
        ``status='completed'`` means the pass finished, even with unmet goals.
        ``before_bx`` and ``before_by`` collect each BPM's first reading before
        its local section correction, with upstream corrections already applied.
        ``mask_correctable`` stores the union of local selections per plane.

    Notes
    -----
    Every acquisition starts from the same particle at injection and observes
    all BPMs up to its endpoint. No intermediate launch state is inferred or
    reset. After a section, only correctors strictly after its last BPM remain
    eligible; this retains the unused corrector immediately following that BPM.
    Geometry boundaries with no new BPMs are skipped; ring end is always tracked.
    Unmet goals are nonfatal. Missing or invalid readings propagate as errors.
    Only the current section's optimizers and particle tables are retained.
    """
    if not np.isfinite(section_length) or section_length <= 0:
        raise ValueError('section_length must be finite and positive')
    table = line.get_table()
    n_elements = len(line.element_names)
    circumference = table.s[-1]
    if circumference <= 0:
        raise ValueError('Threading requires a positive line length')
    circuits = line.metadata['correction_knobs']['orbit']
    installed = set(circuits['x']['monitors']) | set(circuits['y']['monitors'])
    bpm_indices = np.array([i for i, name in enumerate(line.element_names) if name in installed])
    if not len(bpm_indices):
        raise ValueError('No installed BPMs in the line')
    boundaries = np.append(np.arange(section_length, circumference, section_length), circumference)
    stops = np.unique(np.append(np.searchsorted(table.s, boundaries[:-1]), n_elements))
    before_bx, before_by = np.full(len(bpm_indices), np.nan), np.full(len(bpm_indices), np.nan)
    mask_correctable = {plane: np.zeros(len(bpm_indices), dtype=bool) for plane in 'xy'}
    sections, varied_knobs = [], []
    previous_count, corrector_start = 0, 0
    for stop in stops:
        count = int(np.searchsorted(bpm_indices, stop))
        if count == previous_count and stop != n_elements:
            continue
        names = list(table.name[bpm_indices[:count]])
        if not names:
            continue
        measurement = TrajectoryMeasurement(line, names, end=int(stop),
                                             enable_apertures=enable_apertures)
        log(f'Threading to s={table.s[stop]:.3f} m / {circumference:.3f} m; '
            f'{count - previous_count} new BPMs, {count} total')
        if count == previous_count:
            # Complete the last drift/element range even if it adds no BPM.
            trajectory = measurement.run()
            _section_rms(measurement, trajectory)
            break
        result = correct_trajectory_section(
            measurement, reference, bpm_tol=bpm_tol, max_iterations=max_iterations,
            max_backtracks=max_backtracks, rcond=rcond, corrector_start=corrector_start, log=log)
        trajectory = result.trajectory
        before_bx[previous_count:count] = result.initial_trajectory.bx[previous_count:count]
        before_by[previous_count:count] = result.initial_trajectory.by[previous_count:count]
        for opt in result.optimizers:
            mask_correctable[opt.plane][previous_count:count] = opt.mask_correctable[previous_count:count]
        knobs = [vary.name for opt in result.optimizers for vary in opt.vary]
        varied_knobs.extend(knobs)
        sections.append(dict(
            stop=int(stop), s=float(table.s[stop]), corrector_start=int(corrector_start),
            new_bpms=count - previous_count, status=result.status, converged=result.converged,
            iterations=result.iterations, history=result.history,
            metrics={opt.plane: opt.compute_metrics(trajectory) for opt in result.optimizers},
            corrector_knobs=knobs))
        previous_count = count
        corrector_start = int(bpm_indices[count - 1]) + 1
        del result  # Do not retain a growing collection of section optimizers.
    converged = all(section['converged'] for section in sections)
    log(f'Threading completed: {len(sections)} sections; '
        f'{sum(section["converged"] for section in sections)} met the RMS goal')
    return SimpleNamespace(trajectory=trajectory, sections=sections,
                           corrector_knobs=varied_knobs, before_bx=before_bx, before_by=before_by,
                           mask_correctable=mask_correctable, status='completed', converged=converged)


def close_trajectory(line, reference, *, window_length=2000., bpm_tol=50e-6,
                     max_iterations=30, max_backtracks=10, rcond=1e-10,
                     enable_apertures=True, log=print):
    """Correct the turn boundary using late-turn and early-next-turn BPMs.

    Parameters
    ----------
    line : xtrack.Line
        Threaded machine with a CPU tracker and installed BPMs/orbit trims.
    reference : xtrack.TwissTable
        Clean periodic reference, cycled to the same injection point.
    window_length : float, optional
        Length in metres of each target window: the end of turn one and the
        start of turn two. Also sets the final corrector window. Default 2000.
    bpm_tol : float, optional
        Correctable-BPM RMS goal per window and plane, in metres. Default 50e-6.
    max_iterations : int, optional
        Maximum correction directions. Default 30.
    max_backtracks : int, optional
        Maximum step halvings, starting at full strength. Default 10 (1/1024).
    rcond : float, optional
        Relative SVD cutoff. Default 1e-10.
    enable_apertures : bool, optional
        Apply aperture checks throughout each acquisition. Default True,
        following the turn-boundary procedure in the prototype specification.
    log : callable, optional
        Progress output function. Default print.

    Returns
    -------
    result : types.SimpleNamespace
        Initial and retained two-turn trajectories, plane optimizers, target
        mask, trial history, iterations, status and convergence flag.
        ``window_rms`` has first/second-turn rows and horizontal/vertical columns.

    Notes
    -----
    Track from the same injection particle through a full turn and the first
    window of turn two without reset. Only the last window's orbit trims vary;
    all earlier corrections, errors and nonlinear strengths stay fixed.
    Equal weight per target reading: acceptance minimizes the sum of squared
    readings over both windows and planes, without normalizing by window size.
    Zero-response rows are excluded as for local correction, but remain measured
    and validated. Missing/invalid readings anywhere in the acquired trajectory
    are fatal, with trial trims restored before raising. Unmet RMS goals return
    the best accepted settings. Periodic Twiss is a separate handoff check.
    """
    table = line.get_table()
    circumference = table.s[-1]
    if not np.isfinite(window_length) or not 0 < window_length < circumference / 2:
        raise ValueError('window_length must be positive and less than half the ring')
    for name, value in [('max_iterations', max_iterations), ('max_backtracks', max_backtracks)]:
        if not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    corrector_start = int(np.searchsorted(table.s, circumference - window_length))
    stop = int(np.searchsorted(table.s, window_length))
    circuits = line.metadata['correction_knobs']['orbit']
    installed = set(circuits['x']['monitors']) | set(circuits['y']['monitors'])
    names = [name for name in line.element_names if name in installed]
    measurement = TrajectoryMeasurement(line, names, end=stop, num_turns=2,
                                         enable_apertures=enable_apertures)
    trajectory = measurement.run()
    _section_rms(measurement, trajectory)
    initial = trajectory
    target_mask = ((trajectory.turn == 0) & (trajectory.s >= circumference - window_length)
                   | (trajectory.turn == 1))
    optimizers = [build_trajectory_corr_optimizer(
        measurement, reference, trajectory, plane=plane, bpm_tol=bpm_tol, rcond=rcond,
        corrector_start=corrector_start, target_mask=target_mask) for plane in 'xy']
    window_rms = _boundary_rms(optimizers, trajectory)
    log(f'Turn boundary: last/first {window_length:g} m; aperture checks {enable_apertures}')
    log(f'  Initial window RMS x/y [um]: turn one {1e6*window_rms[0]}, '
        f'turn two {1e6*window_rms[1]}')
    history, iterations, status = [], 0, 'iteration_limit'
    for iteration in range(1, max_iterations + 1):
        if np.all(window_rms <= bpm_tol):
            break
        iterations = iteration
        rms = np.array([opt.compute_metrics(trajectory)['bpm_rms'] for opt in optimizers])
        candidate = _try_trajectory_step(
            optimizers, measurement, trajectory, rms, iteration=iteration,
            max_backtracks=max_backtracks, history=history, log=log,
            objective_function=_boundary_objective)
        if candidate is None:
            status = 'stalled'
            break
        trajectory = candidate
        window_rms = _boundary_rms(optimizers, trajectory)
        history[-1]['window_rms'] = window_rms.tolist()
        log(f'  Window RMS x/y [um]: turn one {1e6*window_rms[0]}, '
            f'turn two {1e6*window_rms[1]}')
    converged = bool(np.all(window_rms <= bpm_tol))
    if converged:
        status = 'converged'
    log(f'Turn boundary {status} after {iterations} iterations; window RMS x/y [um]: '
        f'turn one {1e6*window_rms[0]}, turn two {1e6*window_rms[1]}')
    return SimpleNamespace(initial_trajectory=initial, trajectory=trajectory,
                           optimizers=optimizers, target_mask=target_mask, history=history,
                           iterations=iterations, converged=converged, status=status,
                           window_rms=window_rms)


def _boundary_rms(optimizers, trajectory):
    """Compute the four correctable-BPM RMS values used for the closure goal.

    Parameters
    ----------
    optimizers : sequence of CorrectionOptimizer
        Horizontal and vertical closure optimizers, in that order.
    trajectory : xtrack.Table
        Validated two-turn acquisition.

    Returns
    -------
    rms : numpy.ndarray
        Shape (2, 2), with first/second-turn rows and x/y columns, in metres.
    """
    rms = np.empty((2, 2))
    for plane, opt in enumerate(optimizers):
        for turn in (0, 1):
            mask = opt.mask_correctable & (trajectory.turn == turn)
            if not np.any(mask):
                raise ValueError(f'No correctable BPMs in turn {turn + 1}, plane {opt.plane}')
            rms[turn, plane] = np.sqrt(np.mean(trajectory['b' + opt.plane][mask]**2))
    return rms


def _boundary_objective(optimizers, trajectory):
    """Sum squared target readings with equal weight per reading.

    Parameters
    ----------
    optimizers : sequence of CorrectionOptimizer
        Plane optimizers carrying the target-row masks.
    trajectory : xtrack.Table
        Acquired trajectory with BPM readings.

    Returns
    -------
    objective : float
        Sum of squared target readings, in square metres.
    """
    return float(sum(np.sum(trajectory['b' + opt.plane][opt.mask_correctable]**2)
                     for opt in optimizers))


def _try_trajectory_step(optimizers, measurement, trajectory, rms, *, iteration,
                         max_backtracks, history, log, objective_function=None):
    """Apply one combined direction with backtracking from a fixed baseline.

    Parameters
    ----------
    optimizers : sequence of CorrectionOptimizer
        Horizontal and vertical optimizers with fixed responses.
    measurement : TrajectoryMeasurement
        Shared acquisition action.
    trajectory : xtrack.Table
        Accepted baseline measurement.
    rms : numpy.ndarray
        Baseline horizontal and vertical correctable-BPM RMS in metres.
    iteration : int
        Iteration number for reporting.
    max_backtracks : int
        Maximum number of halvings after the full-strength trial.
    history : list of dict
        Destination for scalar trial records.
    log : callable
        Progress output function.
    objective_function : callable, optional
        Function of optimizers and trajectory returning the acceptance objective.
        Default is the sum of squared correctable-BPM RMS values.

    Returns
    -------
    trajectory : xtrack.Table or None
        Accepted trial, or None with baseline restored if no trial improves.
    """
    line = measurement.line
    knobs = [vary.name for optimizer in optimizers for vary in optimizer.vary]
    baseline = np.array(line.get(knobs))
    try:
        for optimizer in optimizers:
            optimizer.run_lstsq(action_results={measurement: trajectory})
        direction = np.array(line.get(knobs)) - baseline
    finally:
        line.set(knobs, baseline)
    objective = np.sum(rms**2)
    if objective_function is not None:
        objective = objective_function(optimizers, trajectory)
    for backtrack in range(max_backtracks + 1):
        gain = 2.**(-backtrack)
        try:
            line.set(knobs, baseline + gain * direction)
            candidate = measurement.run()
            candidate_rms_all = _section_rms(measurement, candidate)
            candidate_rms = np.array([opt.compute_metrics(candidate)['bpm_rms']
                                      for opt in optimizers])
        except Exception:
            line.set(knobs, baseline)
            raise
        candidate_objective = np.sum(candidate_rms**2)
        if objective_function is not None:
            candidate_objective = objective_function(optimizers, candidate)
        accepted = bool(candidate_objective < objective)
        history.append(dict(iteration=iteration, gain=gain, accepted=accepted,
                            rms_x=float(candidate_rms[0]), rms_y=float(candidate_rms[1]),
                            rms_all_x=float(candidate_rms_all[0]),
                            rms_all_y=float(candidate_rms_all[1]),
                            objective=float(candidate_objective)))
        log(f'  Iteration {iteration}, gain {gain:g}: '
            f'correctable BPM RMS x/y = {1e6*candidate_rms[0]:.3f}/{1e6*candidate_rms[1]:.3f} um; '
            f'all BPMs = {1e6*candidate_rms_all[0]:.3f}/{1e6*candidate_rms_all[1]:.3f} um; '
            f'{"accepted" if accepted else "rejected"}')
        if accepted:
            return candidate
        line.set(knobs, baseline)
    return None


def _section_rms(measurement, trajectory):
    """Validate all selected BPM readings and compute the two plane RMS values.

    Parameters
    ----------
    measurement : TrajectoryMeasurement
        Action defining the required BPMs and section endpoint.
    trajectory : xtrack.Table
        Acquired trajectory with BPM readings and a validity mask.

    Returns
    -------
    rms : numpy.ndarray
        Horizontal and vertical RMS in metres.

    Raises
    ------
    RuntimeError
        If any required BPM is missing or has an invalid reading.
    """
    section = f'Threading section ending at element {measurement.stop}'
    expected = measurement.base_table.name
    if not np.array_equal(trajectory.name, expected):
        missing = [name for name in expected if name not in trajectory.name]
        raise RuntimeError(f'{section}: missing BPMs {missing} or unexpected BPM order')
    mask_invalid = ~trajectory.valid | ~np.isfinite(trajectory.bx) | ~np.isfinite(trajectory.by)
    if np.any(mask_invalid):
        raise RuntimeError(f'{section}: invalid BPM readings at '
                           f'{list(trajectory.name[mask_invalid])}')
    return np.sqrt([np.mean(trajectory.bx**2), np.mean(trajectory.by**2)])


def compute_metrics(optimizer, trajectory):
    """Return correctable and all-BPM RMS, retaining validity checks on all BPMs.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        Trajectory optimizer defining the plane.
    trajectory : xtrack.Table
        Already acquired trajectory; no tracking is performed here.

    Returns
    -------
    metrics : dict
        ``bpm_rms`` over correctable BPMs, ``bpm_rms_all`` over all acquired
        BPMs, and ``all_valid``. RMS values are in metres and are infinite
        if any acquired reading is invalid, including at excluded BPMs.
    """
    readings = trajectory['b' + optimizer.plane]
    all_valid = bool(np.all(trajectory.valid) and np.all(np.isfinite(trajectory.bx))
                     and np.all(np.isfinite(trajectory.by)))
    if not all_valid:
        return dict(bpm_rms=np.inf, bpm_rms_all=np.inf, all_valid=False)
    rms = float(np.sqrt(np.mean(readings[optimizer.mask_correctable]**2)))
    rms_all = float(np.sqrt(np.mean(readings**2)))
    return dict(bpm_rms=rms, bpm_rms_all=rms_all, all_valid=True)


def goal(optimizer, trajectory):
    """Check the correctable-BPM RMS tolerance with all acquired readings valid.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        Trajectory optimizer containing the BPM tolerance.
    trajectory : xtrack.Table
        Already acquired trajectory.

    Returns
    -------
    passed : bool
        Whether the RMS goal is met.
    """
    return optimizer.compute_metrics(trajectory)['bpm_rms'] <= optimizer.settings.bpm_tol


def print_metrics(optimizer, trajectory, *, log=print):
    """Report BPM RMS and validity without acquiring another trajectory.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        Trajectory optimizer defining the plane and tolerance.
    trajectory : xtrack.Table
        Already acquired trajectory.
    log : callable, optional
        Output function. Default is print.
    """
    metrics = optimizer.compute_metrics(trajectory)
    log(f'Trajectory {optimizer.plane}: correctable BPM RMS {1e6 * metrics["bpm_rms"]:.3f} um '
        f'(goal {1e6 * optimizer.settings.bpm_tol:.3f} um), '
        f'all BPM RMS {1e6 * metrics["bpm_rms_all"]:.3f} um, '
        f'all BPMs valid: {metrics["all_valid"]}')


def _alignment_refs(line, names):
    """Resolve alignment variable references for the requested BPM visits.

    Parameters
    ----------
    line : xtrack.Line
        Machine with BPM alignment variable names in its tuning metadata.
    names : sequence of str
        BPM names in trajectory order, possibly repeated across turns.

    Returns
    -------
    refs : list of list
        Live variable accessors grouped by horizontal offset, vertical offset
        and roll, with each group ordered like ``names``.
    """
    alignment = line.metadata['tuning_errors']['bpm_alignment_variables']
    variables = line.vars
    return [[variables[alignment[name][key]].xdeps for name in names]
            for key in ('shift_x', 'shift_y', 'rot_s_rad')]


def _aligned_positions(trajectory, alignment_refs):
    """Subtract BPM offsets and rotate positions into the BPM frames.

    Parameters
    ----------
    trajectory : xtrack.Table
        Trajectory containing horizontal and vertical positions in metres.
    alignment_refs : list of list
        Live accessors for offsets in metres and rolls in radians, grouped by
        horizontal offset, vertical offset and roll in trajectory order.

    Returns
    -------
    x : numpy.ndarray
        Horizontal BPM readings in metres.
    y : numpy.ndarray
        Vertical BPM readings in metres.
    """
    dx, dy, roll = np.array([[ref.value for ref in row] for row in alignment_refs])
    x, y = trajectory.x - dx, trajectory.y - dy
    return x * np.cos(roll) + y * np.sin(roll), -x * np.sin(roll) + y * np.cos(roll)
