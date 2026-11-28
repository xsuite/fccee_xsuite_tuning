"""Optics-program controls and target updates for a corrected beta squeeze."""

import numpy as np


class OpticsProgram:
    """Add a separate optics offset to each family, preserving trim expressions.

    Input offsets are relative to nominal. The input machine is at point zero,
    so the added control is offset(position) - offset(0), not offset(position).
    Fractional indices interpolate adjacent strength files to allow backtracking.
    """

    def __init__(self, line, offsets, *, installed_position=None):
        if len(offsets) < 2:
            raise ValueError('Need at least two finite optics points')
        self.line = line
        self.knobs = list(offsets[0])
        if any(set(point) != set(self.knobs) for point in offsets):
            raise ValueError('All optics points must contain the same knobs')
        self.offsets = np.array([[point[name] for name in self.knobs] for point in offsets])
        if len(offsets) < 2 or not np.all(np.isfinite(self.offsets)):
            raise ValueError('Need at least two finite optics points')
        self.controls = [f'beta_squeeze_{name}' for name in self.knobs]
        if installed_position is not None:
            expected = self.strengths_at(installed_position) - self.offsets[0]
            actual = np.array([float(line[name]) for name in self.controls])
            if not np.allclose(actual, expected, rtol=1e-12, atol=1e-16):
                raise ValueError('Saved squeeze controls do not match the optics path')
            self.position = float(installed_position)
            return
        if any(name in line.vars for name in self.controls):
            raise ValueError('Squeeze controls are already installed')
        for name, control in zip(self.knobs, self.controls):
            line[control] = 0.
            line.ref[name] += line.ref[control]
        self.position = 0.

    def strengths_at(self, position):
        if not np.isfinite(position) or not 0 <= position <= len(self.offsets) - 1:
            raise ValueError('Optics position outside the saved path')
        low = int(np.floor(position))
        high = min(low + 1, len(self.offsets) - 1)
        fraction = position - low
        return (1 - fraction) * self.offsets[low] + fraction * self.offsets[high]

    def apply(self, position):
        delta = self.strengths_at(position) - self.offsets[0]
        self.line.set(dict(zip(self.controls, delta)))
        self.position = float(position)


def retarget_correction(correction, reference):
    """Update desired observables without modifying response weights or SVDs.

    Responses and weights remain anchored at their last construction optics.
    Metrics/goals compare against the new reference; rebuild responses separately
    when their linearization ceases to converge. BPM targets remain live refs.
    """
    if not np.array_equal(reference.name, correction.reference.name):
        raise ValueError('Reference element ordering changed')
    for name, optimizer in vars(correction.optimizers).items():
        if not hasattr(optimizer, 'response_reference'):
            optimizer.response_reference = optimizer.reference
        if name not in ('orbit_x', 'orbit_y'):
            values = [target.eval({target.action: reference}) for target in optimizer.targets]
            for target, value in zip(optimizer.targets, values):
                target.value = float(value)
        optimizer.reference = reference
    correction.reference = reference
    correction.optimizers.chromaticity.ideal_chromaticities = np.array([reference.dqx, reference.dqy])
    correction.optimizers.second_order_chrom.ideal_second_order_chrom = np.array(
        [reference.ddqx, reference.ddqy]) / 2


def trial_squeeze_step(correction, program, position, reference, correct):
    """Transactional trial: restore optics, trims, targets and orbit on rejection.

    `correct(correction)` must return a boolean; fresh Twiss is computed after
    moving the optics and before correction. Includes rollback on interruption.
    """
    old_position = program.position
    old_reference = correction.reference
    snapshot = correction.snapshot()
    accepted = False
    try:
        program.apply(position)
        retarget_correction(correction, reference)
        correction.last_accepted_twiss = correction.twiss(
            co_guess=snapshot.last_accepted_twiss.particle_on_co)
        success = bool(correct(correction))
        if success and not correction.goals_met(correction.last_accepted_twiss, chrom=True):
            raise RuntimeError('Correction reported success without satisfying all goals')
        accepted = success
        return accepted
    finally:
        if not accepted:
            program.apply(old_position)
            correction.restore(snapshot)
            retarget_correction(correction, old_reference)
