"""IP optics at a fixed set of trims, after orbit and tune feedback."""

import numpy as np

from measurement import MultiMomentumAcquisition


class IPOpticsAcquisition(MultiMomentumAcquisition):
    """Retain the settings that produced this synchronous and off-momentum scan."""

    def __init__(self, sync, off, *, line, knobs, feedback, iterations=(), ideal=False):
        super().__init__({0.: sync, **off}, ideal=ideal)
        self.knob_values = np.array(line.get(knobs), dtype=float)
        self.feedback_values = np.array(line.get(feedback.names), dtype=float)
        self.iterations = iterations


class ChromaticOpticsReading(dict):
    """Tables by momentum, with the same data in the nominal response row order."""

    def __init__(self, tables, acquisition, vector, scales):
        super().__init__(tables)
        self.acquisition = acquisition
        self.vector = vector
        self.value = vector * scales

    def __getitem__(self, key):
        # Keep the synchronous table at 0. distinct from response row zero.
        if isinstance(key, tuple) and key[0] == 'value':
            return self.value[key[1]]
        return super().__getitem__(key)


class MultiMomentumCorrection:
    """Acquire the full scan with feedback applied only on momentum."""

    def off(self, sync, line=None, offsets=None):
        offsets = self.settings.momentum_offsets if offsets is None else offsets
        line = self.line if line is None else line
        kw = self.model.kw
        return {d: line.twiss(method='5d', delta0=kw['delta0'] + d,
                    co_guess=sync.particle_on_co, radiation_method=kw['radiation_method'],
                    chrom=False, coupling_edw_teng=True, steps_R_matrix=kw['steps_R_matrix'])
                for d in offsets}

    def scan(self, sync, *, iterations=(), ideal=False):
        return IPOpticsAcquisition(sync, self.off(sync), line=self.line,
            knobs=self.knobs, feedback=self.feedback, iterations=iterations, ideal=ideal)

    def acquire(self, *, ideal=False):
        sync, iterations = self.feedback.both()
        return self.scan(sync, iterations=iterations, ideal=ideal)

    def measure(self, *, ideal=False):
        return self.measurement.from_acquisition(self.acquire(ideal=ideal))

    def set(self, values):
        self.feedback.reset()
        self.line.set(self.knobs, values)

    def restore(self, acquisition):
        """Undo a rejected trial, including the exact inner feedback trims."""
        self.line.set(self.knobs, acquisition.knob_values)
        self.line.set(self.feedback.names, acquisition.feedback_values)
