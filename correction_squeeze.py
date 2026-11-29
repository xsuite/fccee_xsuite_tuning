"""Optics-program controls and target updates for a corrected beta squeeze."""

import numpy as np


class BetaSqueezeSteps:
    """Adapt logarithmic changes in the scheduled beta factor, not file indices."""

    def __init__(self, factors, *, initial_reduction=.50, max_reduction=.50,
                 min_reduction=.01, log_step=None):
        factors = np.asarray(factors, dtype=float)
        if (factors.ndim != 1 or len(factors) < 2
                or not np.all(np.isfinite(factors)) or np.any(factors <= 0)
                or np.any(np.diff(factors) >= 0)):
            raise ValueError('Beta factors must be finite, positive and strictly decreasing')
        if not 0 < min_reduction <= initial_reduction <= max_reduction < 1:
            raise ValueError('Require 0 < min-reduction <= initial-reduction <= max-reduction < 1')
        self.log_factors = np.log(factors)
        self.positions = np.arange(len(factors), dtype=float)
        self.min_log_step = -np.log1p(-min_reduction)
        self.max_log_step = -np.log1p(-max_reduction)
        self.log_step = -np.log1p(-initial_reduction) if log_step is None else float(log_step)
        if not np.isfinite(self.log_step) or not self.min_log_step <= self.log_step <= self.max_log_step:
            raise ValueError('Saved logarithmic step is outside the configured bounds')

    def log_factor_at(self, position):
        if not np.isfinite(position) or not 0 <= position <= self.positions[-1]:
            raise ValueError('Optics position outside the beta-factor schedule')
        return float(np.interp(position, self.positions, self.log_factors))

    def factor_at(self, position):
        return float(np.exp(self.log_factor_at(position)))

    def target(self, position, stop_position):
        current = self.log_factor_at(position)
        stop = self.log_factor_at(stop_position)
        if stop_position < position:
            raise ValueError('Stop position precedes the accepted optics')
        target = max(current - self.log_step, stop)
        return float(np.interp(-target, -self.log_factors, self.positions))

    def attempted_log_step(self, position, target):
        distance = self.log_factor_at(position) - self.log_factor_at(target)
        if distance <= 0:
            raise ValueError('Squeeze trial must advance towards smaller beta')
        return distance

    def accept(self, iterations):
        if iterations <= 4:
            self.log_step = min(1.5*self.log_step, self.max_log_step)

    def reject(self, position, target):
        # Halve the distance actually attempted, including endpoint clipping.
        reduced = self.attempted_log_step(position, target) / 2
        if reduced < self.min_log_step:
            return False
        self.log_step = reduced
        return True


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
        if hasattr(optimizer, 'phase_measurements'):
            optimizer.phase_measurements.reference = reference
        if not hasattr(optimizer, 'response_reference'):
            optimizer.response_reference = optimizer.reference
        if name not in ('orbit_x', 'orbit_y'):
            values = [target.eval({target.action: reference}) for target in optimizer.targets]
            for target, value in zip(optimizer.targets, values):
                target.value = float(value)
        optimizer.reference = reference
    correction.reference = reference
    correction.optimizers.chromaticity.ideal_chromaticities = np.array([reference.dqx, reference.dqy])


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


def polish_final_optics(correction, orbit_corrections, *, max_iterations=40, log=print):
    """Tighten only coupling, retaining the best state meeting squeeze readiness.

    Candidates are the input and the ends of outer correction iterations.
    Chromatic Twiss is evaluated when needed to check full candidate readiness;
    the resulting measurement is reused by the continuing correction loop.
    No responses/SVDs are rebuilt and measurement noise is never rewound.
    """
    from dataclasses import replace
    from correction_from_threading import correct_from_threading

    if max_iterations < 1:
        raise ValueError('Polishing needs a positive iteration budget')
    readiness = correction.commissioning_readiness
    polishing = replace(readiness, c_minus=3e-4)
    tw = correction.last_accepted_twiss
    if 'dqx' not in tw or 'dqy' not in tw:
        tw = correction.twiss(co_guess=tw.particle_on_co, chrom=True)
    if not all(readiness.goals(correction, tw).values()):
        raise ValueError('Polishing input does not meet squeeze readiness')
    correction.last_accepted_twiss = tw
    best = correction.snapshot()
    before_c_minus = best_c_minus = abs(float(tw.c_minus))
    selected_iteration = 0
    candidates = []

    def consider(candidate):
        nonlocal best, best_c_minus, selected_iteration
        iteration = correction.fixed_strength_iterations
        event = dict(iteration=iteration, usable=False)
        if all(readiness.goals(correction, candidate, chrom=False).values()):
            if 'dqx' not in candidate or 'dqy' not in candidate:
                try:
                    candidate = correction.twiss(co_guess=candidate.particle_on_co, chrom=True)
                except correction.correction_errors as err:
                    event['reason'] = f'{type(err).__name__}: {err}'
                    candidates.append(event)
                    return candidate
            event['goals'] = readiness.goals(correction, candidate)
            event['usable'] = all(event['goals'].values())
        event['c_minus'] = abs(float(candidate.c_minus))
        if event['usable'] and event['c_minus'] < best_c_minus:
            correction.last_accepted_twiss = candidate
            best = correction.snapshot()
            best_c_minus = event['c_minus']
            selected_iteration = iteration
        candidates.append(event)
        return candidate

    interrupted = True
    reason = None
    correction.commissioning_readiness = polishing
    correction.fixed_strength_iterations = 0
    try:
        if all(polishing.goals(correction, tw).values()):
            reason = 'target_met_on_entry'
        else:
            success = correct_from_threading(correction, max_iterations=max_iterations,
                orbit_corrections=orbit_corrections, startup_iterations=0, on_iteration=consider)
            reason = 'target_met' if success else correction.failure_reason
        interrupted = False
    finally:
        correction.restore(best)
        correction.commissioning_readiness = readiness
        target_met = best_c_minus < polishing.c_minus
        correction.polishing_report = dict(
            status='interrupted' if interrupted else 'complete' if target_met else 'incomplete',
            target_met=target_met, c_minus_target=polishing.c_minus,
            before_c_minus=before_c_minus, after_c_minus=best_c_minus,
            retained_readiness=readiness.goals(correction, correction.last_accepted_twiss),
            selected_iteration=selected_iteration, iterations=correction.fixed_strength_iterations,
            max_iterations=max_iterations, stop_reason='interrupted' if interrupted else reason,
            candidates=candidates)
        log('Final polishing:', correction.polishing_report['status'],
            f'|C-| {before_c_minus:.6g} -> {best_c_minus:.6g}; '
            f'retained iteration {selected_iteration}')
    return target_met
