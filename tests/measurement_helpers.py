"""Small synthetic observables for correction-loop tests."""

from types import SimpleNamespace

import numpy as np
import xtrack as xt

from fccee_tuning.corrections.measurement import Acquisition, Measurement


def patch_fit(monkeypatch, module, edit):
    """Change a stage's declared rows and columns before the optimizer uses them."""
    optimizer = module.CorrectionOptimizer

    def build(*, targets, vary, **kwargs):
        targets, vary = edit(targets, vary)
        return optimizer(targets=targets, vary=vary, **kwargs)

    monkeypatch.setattr(module, 'CorrectionOptimizer', build)


class SyntheticMeasurement(Measurement):
    def __init__(self, line, readout=None):
        super().__init__(line)
        self.readout = readout

    def _data(self, twiss):
        data = {key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in vars(twiss).items()}
        data['name'] = np.array([], dtype=str)
        return data

    def _extract(self, acquisition):
        data = self._data(acquisition.twiss)
        if self.readout is not None:
            data.update(self.readout(acquisition.twiss))
        return xt.Table(data, col_names=['name'])

    def snapshot(self, twiss, **readings):
        """Supply the already-acquired initial readings without a fresh draw."""
        acquisition = Acquisition(twiss)
        acquisition._readings[self] = xt.Table(dict(self._data(twiss), **readings), col_names=['name'])
        return self.read(acquisition)


class SyntheticOrbitCorrection(SimpleNamespace):
    retained_reading = None

    def snapshot(self):
        return self.retained_reading

    def restore_snapshot(self, state):
        self.retained_reading = state


class SyntheticIPFeedback(SimpleNamespace):
    retained_reading = None

    @property
    def knob_names(self):
        return self.names

    def snapshot(self):
        return self.retained_reading

    def restore(self, state):
        self.retained_reading = state
