"""Nominal strengths along the saved beta scan."""

import json
from pathlib import Path

import numpy as np


class OpticsScan:
    """Linearly interpolate absolute nominal strengths in the scheduled beta factor."""

    def __init__(self, directory):
        directory = Path(directory)
        summary = json.loads((directory / 'scan_summary.json').read_text())
        self.files = sorted(summary, key=lambda name: summary[name]['beta_factor'])
        self.factors = np.array([summary[name]['beta_factor'] for name in self.files])
        points = [json.loads((directory / name).read_text()) for name in self.files]
        self.knob_names = list(points[0])
        self.values = np.array([[point[name] for name in self.knob_names] for point in points])

    def strengths(self, factor):
        if not self.factors[0] <= factor <= self.factors[-1]:
            raise ValueError('Requested beta factor lies outside the saved optics scan')
        return {name: float(np.interp(factor, self.factors, self.values[:, j]))
                for j, name in enumerate(self.knob_names)}

