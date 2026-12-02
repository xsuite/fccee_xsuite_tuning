"""Reusable single-particle trajectory measurements for commissioning."""

import numpy as np
import xtrack as xt


COORDINATES = ('x', 'px', 'y', 'py', 'zeta', 'delta')


class TrajectoryMeasurement:
    """Acquire trajectories with reusable geometry and launch data.

    Parameters
    ----------
    line : xtrack.Line
        Machine with a built CPU tracker and radiation disabled.
    bpm_names : sequence of str
        BPM element names, in the desired output order within each turn.
    end : int or str or None
        Exclusive element index or name on the last turn. None means ring end.
    num_turns : int
        Number of turns, including the final partial turn.
    enable_apertures : bool
        Whether to apply local and global aperture checks during tracking.

    See Also
    --------
    build_trajectory_measurement : Construct a measurement with default options.

    Notes
    -----
    Geometry and launch data are fixed at construction. Rebuild after changing
    element lengths/order, the reference particle, BPM selection or turn range.
    Corrector strengths, aperture policy and BPM alignment values may change.
    """

    def __init__(self, line, bpm_names, *, end, num_turns, enable_apertures):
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

    def run(self):
        """Track a fresh copy of the zero-coordinate launch particle.

        Returns
        -------
        trajectory : xtrack.Table
            Independent arrays of BPM names, zero-based turn numbers, unwrapped
            longitudinal positions ``s`` in metres, the six particle coordinates
            and a boolean ``valid`` mask. Unreached or non-finite observations
            have ``valid=False`` and NaN coordinates.
        particle : xtrack.Particles
            Single particle at the end of tracking, including its loss state.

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
        return trajectory, particle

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
        reached = int(particle.at_turn[0]) * self.n_elements + int(particle.at_element[0])
        valid = self.unwrapped_indices < reached
        data = {key: values.copy() for key, values in self.base_table.items()}
        for coordinate in COORDINATES:
            data[coordinate] = monitor.get(coordinate, particle_id=0)[self.bpm_enabled].copy()
            valid &= np.isfinite(data[coordinate])
        for coordinate in COORDINATES:
            data[coordinate][~valid] = np.nan
        data['valid'] = valid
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


def build_trajectory_measurement(line, bpm_names, *, end=None, num_turns=1, enable_apertures=False):
    """Prepare repeated measurements from zero at the injection point.

    Parameters
    ----------
    line : xtrack.Line
        Machine with a built CPU tracker and radiation disabled.
    bpm_names : sequence of str
        BPM element names, in the desired output order within each turn.
    end : int or str or None, optional
        Exclusive element index or name on the last turn. None means ring end.
    num_turns : int, optional
        Number of turns, including the final partial turn. Default is 1.
    enable_apertures : bool, optional
        Apply local and global aperture checks. Default is False.

    Returns
    -------
    measurement : TrajectoryMeasurement
        Prepared acquisition whose ``run`` method returns a fresh trajectory
        table and final particle on each call.

    Notes
    -----
    Reuse the measurement while changing correctors or BPM alignment values.
    Rebuild after changes to geometry, reference particle, BPM selection or
    turn range. Tracking disables RF kicks and sets aperture flags persistently.
    """
    return TrajectoryMeasurement(line, bpm_names, end=end, num_turns=num_turns,
                                 enable_apertures=enable_apertures)


def measure_trajectory(line, bpm_names, *, end=None, num_turns=1, enable_apertures=False):
    """Acquire one trajectory from zero at the injection point.

    Parameters
    ----------
    line : xtrack.Line
        Machine with a built CPU tracker and radiation disabled.
    bpm_names : sequence of str
        BPM element names, in the desired output order within each turn.
    end : int or str or None, optional
        Exclusive element index or name on the last turn. None means ring end.
    num_turns : int, optional
        Number of turns, including the final partial turn. Default is 1.
    enable_apertures : bool, optional
        Apply local and global aperture checks. Default is False.

    Returns
    -------
    trajectory : xtrack.Table
        BPM names, turns, unwrapped ``s``, particle coordinates and validity mask.
        Invalid observations have NaN coordinates.
    particle : xtrack.Particles
        Single particle at the end of tracking, including its loss state.

    See Also
    --------
    build_trajectory_measurement : Prepare once for repeated acquisitions.
    TrajectoryMeasurement.run : Tracking behavior and output details.

    Notes
    -----
    This convenience function repeats setup on every call. Use a prepared
    measurement in correction loops. Tracking disables RF kicks and sets
    aperture flags persistently.
    """
    measurement = build_trajectory_measurement(line, bpm_names, end=end,
                                               num_turns=num_turns, enable_apertures=enable_apertures)
    return measurement.run()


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


def bpm_readings(line, trajectory):
    """Convert requested BPM positions to noise-free readings with live alignment.

    Parameters
    ----------
    line : xtrack.Line
        Machine with BPM alignment variable names in its tuning metadata.
    trajectory : xtrack.Table
        Trajectory containing BPM names and horizontal and vertical positions.

    Returns
    -------
    x : numpy.ndarray
        Horizontal BPM readings in metres, without measurement noise.
    y : numpy.ndarray
        Vertical BPM readings in metres, without measurement noise.

    Notes
    -----
    For repeated calls use ``measurement.bpm_readings(trajectory)`` to resolve
    variable references once. Neither path freezes numerical offsets or rolls.
    """
    return _aligned_positions(trajectory, _alignment_refs(line, trajectory.name))
