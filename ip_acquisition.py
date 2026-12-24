"""IP optics at a fixed set of trims, after orbit and tune feedback."""

import numpy as np

from correction import Correction
from measurement import MultiMomentumAcquisition


def check_inner_feedback(iterations):
    """Check the tight orbit and tune tolerances used by waist and nominal skew probes."""
    final = iterations[-1]
    orbit_error = max(final['orbit']['after'].values())
    tune_error = max(abs(v) for v in final['tune_error'])
    if orbit_error > 1e-9 or tune_error > 1e-7:
        raise RuntimeError(f'Inner correction failed: orbit RMS={orbit_error:g}, tune error={tune_error:g}')
    return final


class IPCorrectionBase(Correction):
    """Keep trial measurements separate from the retained state and the live line."""

    measured = None
    knob_regularization_weight = .03
    default_gains = (1., .5, .25, .125, .0625)

    def _run_iterations(self, initial_objective, report):
        """Track the retained objective and report one row per attempted direction."""
        self.history = []
        self.result = None
        cost = initial_objective
        self.retained_metrics = self.optimizer.compute_metrics(self.measured)

        def prepare_scan(dk):
            return dict(current_cost=cost, **self._scan_options(dk))

        def finish_step(index, accepted, trials, solver):
            nonlocal cost
            previous = cost
            if accepted:
                cost = trials[-1]['objective']
                self.retained_metrics = self.optimizer.compute_metrics(self.measured)
            row = dict(iteration=index, accepted=accepted, accepted_steps=self.accepted_steps,
                       objective=cost, metrics=self.retained_metrics)
            reason = self._finish_step(row, trials, solver, previous)
            self.history.append(row)
            if report is not None:
                report(row)
            return reason

        stop = super().correct(max_iterations=self.optimizer.settings.max_iterations,
                               prepare_scan=prepare_scan, on_step=finish_step)
        self.result = dict(initial_objective=initial_objective, objective=cost,
                           attempts=self.iterations_attempted, accepted_steps=self.accepted_steps,
                           stop_reason=stop)
        return self.result

    def _scan_options(self, dk):
        return {}

    def trim_report(self):
        """Record the physical settings at stage entry and on the line being saved."""
        before = self.entrance.acquisition.knob_values
        after = self.line.get(self.knobs)
        return {name: dict(before=float(start), after=float(end))
                for name, start, end in zip(self.knobs, before, after, strict=True)}

    def objective(self, measured, *, return_residual=False):
        """Score the saved settings relative to the entrance of this stage."""
        return self.optimizer.objective(measured,
            knob_values=measured.acquisition.knob_values,
            knob_regularization_weight=self.knob_regularization_weight,
            knob_regularization_target=self.entrance.acquisition.knob_values,
            return_residual=return_residual)

    def set(self, values):
        self.line.set(self.knobs, values)

    def capture_settings(self, acquisition, *, iterations=()):
        """Record the physical settings that produced the Twiss data."""
        acquisition.knob_values = np.array(self.line.get(self.knobs), dtype=float)
        acquisition.feedback_values = np.array(self.line.get(self.feedback.names), dtype=float)
        acquisition.iterations = iterations
        return acquisition

    def measure(self, *, ideal=False):
        """Read one trial without replacing the accepted reading."""
        return self.measurement.from_acquisition(self.acquire(ideal=ideal))

    def retain_entrance(self, acquisition):
        """Project the entrance acquisition once the fit rows have been declared."""
        self.entrance = self.measurement.from_acquisition(acquisition)
        self.retain(self.entrance)

    def retain(self, measured):
        """Keep a reading for inspection and the next step, without touching the line."""
        if measured is not self.measured:
            self.retained_metrics = None
        self.measured = measured
        self.last_twiss = measured.twiss

    def restore(self, acquisition=None):
        """Reinstall the exact trims without a feedback reset, solve or new reading."""
        if acquisition is None:
            acquisition = self.measured.acquisition
        self.line.set(self.knobs, acquisition.knob_values)
        self.line.set(self.feedback.names, acquisition.feedback_values)

    @property
    def retained_knobs(self):
        return self.measured.acquisition.knob_values


class ChromaticOpticsReading(dict):
    """Tables by momentum, with the same data in the nominal response row order."""

    def __init__(self, tables, acquisition, vector, scales):
        super().__init__(tables)
        self.acquisition = acquisition
        self.twiss = acquisition[0.].twiss
        self.feedback = acquisition.iterations
        self.vector = vector
        self.value = vector * scales
        self.metrics = None

    def __getitem__(self, key):
        # Keep the synchronous table at 0. distinct from response row zero.
        if isinstance(key, tuple) and key[0] == 'value':
            return self.value[key[1]]
        return super().__getitem__(key)


class MultiMomentumCorrection(IPCorrectionBase):
    """Acquire the full scan with feedback applied only on momentum."""

    def metrics(self, measured=None):
        """Share diagnostics across guards and reports for this stage's reading."""
        measured = self.measured if measured is None else measured
        if measured.metrics is None:
            measured.metrics = self._compute_metrics(measured)
        return measured.metrics

    def off(self, sync, line=None, offsets=None):
        offsets = self.settings.momentum_offsets if offsets is None else offsets
        line = self.line if line is None else line
        kw = self.model.kw
        return {d: line.twiss(method='5d', delta0=kw['delta0'] + d,
                    co_guess=sync.particle_on_co, radiation_method=kw['radiation_method'],
                    chrom=False, coupling_edw_teng=True, steps_R_matrix=kw['steps_R_matrix'])
                for d in offsets}

    def scan(self, sync, *, off=None, iterations=(), ideal=False):
        if off is None:
            off = self.off(sync)
        acquisition = MultiMomentumAcquisition({0.: sync, **off}, ideal=ideal)
        return self.capture_settings(acquisition, iterations=iterations)

    def acquire(self, *, ideal=False):
        sync, iterations = self.feedback.correct()
        return self.scan(sync, iterations=iterations, ideal=ideal)

    def set(self, values):
        self.feedback.reset()
        super().set(values)

    def retain(self, measured):
        super().retain(measured)
        self.last_off = {d: state.twiss for d, state in measured.acquisition.items() if d != 0.}
        self.last_vector = measured.vector
        self.last_feedback = measured.feedback
