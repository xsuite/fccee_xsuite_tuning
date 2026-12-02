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
                                    plane, bpm_tol, rcond=1e-6):
    """Build a one-plane optimizer using a shared trajectory action.

    Parameters
    ----------
    measurement : TrajectoryMeasurement
        Single-turn acquisition shared by the horizontal and vertical solvers.
    reference : xtrack.TwissTable
        Clean reference optics in the same element order as the tracked line.
    trajectory : xtrack.Table
        Initial result of ``measurement.run()`` at the current corrector values.
        Supplying it avoids tracking during optimizer construction.
    plane : {'x', 'y'}
        Plane to correct, using the corresponding installed orbit trims.
    bpm_tol : float
        BPM target tolerance and RMS goal in metres, chosen by the caller.
        The RMS goal requires every selected BPM to be valid and finite.
    rcond : float, optional
        Relative singular-value cutoff. Default is 1e-6, as for orbit correction.

    Returns
    -------
    optimizer : CorrectionOptimizer
        Optimizer with zero BPM-reading targets and the nominal single-pass
        response. ``run_lstsq`` applies a correction without evaluating it;
        pass ``action_results={measurement: trajectory}`` to reuse an acquisition.

    Notes
    -----
    Only installed correctors preceding the last selected BPM are varied.
    Rows follow the measurement table; columns follow the installed knob order.
    Both planes may use the same acquisition to compute a combined correction,
    followed by one fresh acquisition to assess it. SVDs are reused by the
    existing solver while the response, weights and active selections stay fixed.
    Iteration, step acceptance and rollback belong to the calling workflow.
    """
    if plane not in ('x', 'y'):
        raise ValueError('Trajectory plane must be x or y')
    if measurement.num_turns != 1:
        raise ValueError('The trajectory response supports one turn only')
    if not np.isfinite(bpm_tol) or bpm_tol <= 0:
        raise ValueError('bpm_tol must be finite and positive')
    monitors = list(measurement.base_table.name)
    if not monitors or not np.array_equal(trajectory.name, monitors):
        raise ValueError('Trajectory BPMs must match a nonempty measurement')
    line = measurement.line
    circuits = line.metadata['correction_knobs']['orbit'][plane]
    last_bpm = max(reference.rows.indices[monitors])
    indices = reference.rows.indices[circuits['correctors']]
    correctors, vary = [], []
    for index, corrector, knob in zip(indices, circuits['correctors'], circuits['knobs']):
        if index < last_bpm:
            correctors.append(corrector)
            vary.append(xt.Vary(knob, step=1e-7))
    if not vary:
        raise ValueError('No installed correctors precede the selected BPMs')
    targets = [measurement.target('b' + plane, value=0., at=name,
                                  tol=bpm_tol, weight=1., tag=f'b{plane}@{name}')
               for name in monitors]
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference,
        settings=SimpleNamespace(bpm_tol=bpm_tol, rcond=rcond),
        action_results={measurement: trajectory},
        compute_metrics=compute_metrics, goal=goal, print_metrics=print_metrics,
        name=f'trajectory {plane}', vary=vary, targets=targets)
    optimizer.plane = plane
    optimizer.measurement = measurement
    optimizer.rcond = rcond
    optimizer.set_response(trajectory_response(reference, monitors, correctors, plane))
    return optimizer


def compute_metrics(optimizer, trajectory):
    """Return BPM RMS in metres and whether all readings are valid.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        Trajectory optimizer defining the plane.
    trajectory : xtrack.Table
        Already acquired trajectory; no tracking is performed here.

    Returns
    -------
    metrics : dict
        ``bpm_rms`` and ``all_valid``. RMS is infinite if a reading is invalid.
    """
    readings = trajectory['b' + optimizer.plane]
    all_valid = bool(np.all(trajectory.valid) and np.all(np.isfinite(readings)))
    rms = float(np.sqrt(np.mean(readings**2))) if all_valid else np.inf
    return dict(bpm_rms=rms, all_valid=all_valid)


def goal(optimizer, trajectory):
    """Check the caller's RMS tolerance with all BPM readings valid.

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
    log(f'Trajectory {optimizer.plane}: RMS {1e6 * metrics["bpm_rms"]:.3f} um '
        f'(goal {1e6 * optimizer.settings.bpm_tol:.3f} um), '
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
