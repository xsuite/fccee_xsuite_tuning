"""Shared simulation of noise-free BPM offsets and rolls."""

import numpy as np


def alignment_refs(line, names):
    """Resolve alignment variable references for the requested BPM visits.

    Parameters
    ----------
    line : xtrack.Line
        Machine with optional BPM alignment errors.
    names : sequence of str
        BPM names in trajectory order, possibly repeated across turns.

    Returns
    -------
    refs : list of list or None
        Live variable accessors grouped by horizontal offset, vertical offset
        and roll, or None for a nominal machine with ideal BPMs.
    """
    if 'tuning_errors' not in line.metadata:
        return None
    alignment = line.metadata['tuning_errors']['bpm_alignment_variables']
    variables = line.vars
    return [[variables[alignment[name][key]].xdeps for name in names]
            for key in ('shift_x', 'shift_y', 'rot_s_rad')]


def aligned_positions(trajectory, alignment_refs):
    """Subtract BPM offsets and rotate positions into the BPM frames.

    Parameters
    ----------
    trajectory : xtrack.Table
        Trajectory containing horizontal and vertical positions in metres.
    alignment_refs : list of list or None
        Live accessors for offsets in metres and rolls in radians, grouped by
        horizontal offset, vertical offset and roll in trajectory order.

    Returns
    -------
    x : numpy.ndarray
        Horizontal BPM readings in metres.
    y : numpy.ndarray
        Vertical BPM readings in metres.
    """
    if alignment_refs is None:
        return trajectory.x, trajectory.y
    dx, dy, roll = np.array([[ref.value for ref in row] for row in alignment_refs])
    x, y = trajectory.x - dx, trajectory.y - dy
    return x * np.cos(roll) + y * np.sin(roll), -x * np.sin(roll) + y * np.cos(roll)
