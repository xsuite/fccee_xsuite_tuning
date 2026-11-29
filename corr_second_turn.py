"""Correct first-/second-turn BPM readings with final-section dipole trims.

The measured particle is launched once at the ring entrance and propagated
continuously. No endpoint position or momentum enters the objective or goal.
Responses use the periodic clean model and nominal BPM geometry only.
"""
import numpy as np
import xtrack as xt

from response_builders import single_pass_orbit_response, second_turn_orbit_response


class SecondTurnOrbitCorrection:
    def __init__(self, line, reference, *, correction_start, second_turn_end,
                 launch, orbit_tol=50e-6, rcond=1e-10):
        self.line, self.launch = line, dict(launch)
        self.orbit_tol = orbit_tol
        # Twiss disambiguates repeated elements (e.g. drift::3); bare line
        # element names do not. Use the reference's physical row ordering.
        start, stop = reference.rows.indices[[correction_start, second_turn_end]]
        if not 0 <= stop < start < len(line.element_names):
            raise ValueError('Second-turn observation window must precede correction section')
        self.stop = stop
        indices = {name: i for i, name in enumerate(reference.name)}
        self.monitors, self.indices, self.knobs, self.response, self.svds = {}, {}, {}, {}, {}
        for plane in 'xy':
            circuit = line.metadata['correction_knobs']['orbit'][plane]
            first = [name for name in circuit['monitors'] if indices[name] >= start]
            second = [name for name in circuit['monitors'] if indices[name] <= stop]
            pairs = [(name, knob) for name, knob in zip(circuit['correctors'], circuit['knobs'])
                     if indices[name] >= start]
            if not first or not second or not pairs:
                raise ValueError('Both observation windows need BPMs; final section needs correctors')
            correctors, knobs = map(list, zip(*pairs))
            self.monitors[plane] = [first, second]
            self.indices[plane] = [[indices[name] for name in group] for group in [first, second]]
            self.knobs[plane] = knobs
            matrix = np.vstack([
                single_pass_orbit_response(reference, first, correctors, plane),
                second_turn_orbit_response(reference, second, correctors, plane)])
            self.response[plane] = matrix
            u, s, vh = np.linalg.svd(matrix, full_matrices=False)
            keep = s > rcond*s[0]
            self.svds[plane] = (u[:, keep], s[keep], vh[keep])
        self.svd_count = 2

    def _read(self, record, plane, turn):
        indices = self.indices[plane][turn]
        if np.any(np.asarray(record.state)[0, indices] <= 0):
            raise ValueError('Beam did not reach all selected BPMs')
        alignment = self.line.metadata['tuning_errors']['bpm_alignment_variables']
        variables = [alignment[name] for name in self.monitors[plane][turn]]
        dx, dy, roll = [np.array([float(self.line[v[field]]) for v in variables])
                        for field in ['shift_x', 'shift_y', 'rot_s_rad']]
        x = np.asarray(record.x)[0, indices] - dx
        y = np.asarray(record.y)[0, indices] - dy
        return x*np.cos(roll)+y*np.sin(roll) if plane == 'x' else -x*np.sin(roll)+y*np.cos(roll)

    def measure(self):
        particle = self.line.build_particles(**self.launch)
        readings = {p: [] for p in 'xy'}
        # Same RF convention as Twiss(method='4d'); zeta can evolve.
        with xt.line._preserve_track_flags(self.line):
            self.line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = True
            for turn, count in enumerate([len(self.line.element_names), self.stop+1]):
                self.line.track(particle, ele_start=0, num_elements=count,
                                turn_by_turn_monitor='ONE_TURN_EBE')
                if np.any(np.asarray(particle.state) <= 0):
                    raise ValueError('Beam lost during first-/second-turn measurement')
                for plane in 'xy':
                    readings[plane].append(self._read(self.line.record_last_track, plane, turn))
        if not all(np.all(np.isfinite(row)) for rows in readings.values() for row in rows):
            raise ValueError('Non-finite BPM measurement')
        return readings

    def metrics(self, readings):
        return {p: [float(np.sqrt(np.mean(row**2))) for row in readings[p]] for p in 'xy'}

    def goal(self, readings):
        return all(rms <= self.orbit_tol for values in self.metrics(readings).values() for rms in values)

    @staticmethod
    def objective(readings):
        # Equal weight per BPM in both windows and planes.
        return sum(float(row @ row) for rows in readings.values() for row in rows)

    def correct(self, *, max_iterations=30, min_step=1/1024, log=print):
        readings = self.measure()
        history = [dict(iteration=0, bpm_rms=self.metrics(readings))]
        knobs = [name for p in 'xy' for name in self.knobs[p]]
        reason = 'iteration_limit'
        for iteration in range(1, max_iterations+1):
            if self.goal(readings):
                reason = 'goals_met'
                break
            baseline = {name: float(self.line[name]) for name in knobs}
            direction = {}
            for plane in 'xy':
                u, s, vh = self.svds[plane]
                delta = -vh.T @ ((u.T @ np.concatenate(readings[plane]))/s)
                direction.update(zip(self.knobs[plane], delta))
            before = self.objective(readings)
            step, accepted = 1., False
            try:
                while step >= min_step:
                    self.line.set({name: baseline[name]+step*direction[name] for name in knobs})
                    try:
                        trial = self.measure()
                        if self.objective(trial) < before:
                            readings, accepted = trial, True
                            break
                    except (ValueError, RuntimeError):
                        pass
                    step /= 2
            finally:
                if not accepted:
                    self.line.set(baseline)
            if not accepted:
                reason = 'no_improving_step'
                break
            history.append(dict(iteration=iteration, scale=step, bpm_rms=self.metrics(readings)))
            log('First-/second-turn BPM RMS [um]:',
                {p: np.array(v)*1e6 for p, v in self.metrics(readings).items()})
        success = self.goal(readings)
        return dict(goals_met=success, reason='goals_met' if success else reason,
                    history=history, bpm_rms=self.metrics(readings), svd_count=self.svd_count,
                    first_turn_monitors={p: self.monitors[p][0] for p in 'xy'},
                    second_turn_monitors={p: self.monitors[p][1] for p in 'xy'},
                    knobs=self.knobs, orbit_tol=self.orbit_tol,
                    objective='equal weight per BPM; first-turn final section and second-turn entrance window')
