"""Optics observables with shared acquisitions and independent readout hooks."""

import numpy as np

from measurement import Measurement


class TuneMeasurement(Measurement):
    def _extract(self, acquisition):
        twiss = acquisition.twiss
        return dict(name=np.array([], dtype=str), qx=float(twiss.qx), qy=float(twiss.qy),
                    uncertainty=dict(qx=0., qy=0.)), ['name']


class DispersionMeasurement(Measurement):
    def _extract(self, acquisition):
        twiss = acquisition.twiss
        return dict(name=twiss.name.copy(), dx=twiss.dx.copy(), dy=twiss.dy.copy()), ['name', 'dx', 'dy']


class CouplingMeasurement(Measurement):
    """RDT readout; c_minus is currently the exact simulated observable.

    A future measured c_minus estimator belongs here, alongside the RDT errors.
    Dispersion and tunes are shared with the other correction stages.
    """

    def __init__(self, line, *, dispersion_measurement=None, tune_measurement=None, rng=None):
        super().__init__(line, rng=rng)
        self.dispersion_measurement = dispersion_measurement or DispersionMeasurement(line)
        self.tune_measurement = tune_measurement or TuneMeasurement(line)

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        dispersion = acquisition.get(self.dispersion_measurement)
        tunes = acquisition.get(self.tune_measurement)
        data = dict(name=twiss.name.copy(), f1001=twiss.f1001.copy(), f1010=twiss.f1010.copy(),
            c_minus=float(twiss.c_minus), dy=dispersion.dy.copy(), qx=tunes.qx, qy=tunes.qy,
            uncertainty=dict(f1001=0., f1010=0., c_minus=0., dy=dispersion.uncertainty['dy'],
                             qx=tunes.uncertainty['qx'], qy=tunes.uncertainty['qy']))
        return data, ['name', 'f1001', 'f1010', 'dy']


class PhaseMeasurement(Measurement):
    """Adjacent-BPM phase advances, with the existing independent pair noise."""

    def __init__(self, line, reference, *, observation_names, noise_std, rng):
        super().__init__(line, rng=rng)
        self.indices = np.sort(reference.rows.indices[list(observation_names)])
        self.bpm_names = list(reference.name[self.indices])
        self.noise_std = noise_std

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        advances = []
        for plane in 'xy':
            mu = twiss['mu' + plane][self.indices]
            advances.append(np.diff(np.r_[mu, mu[0] + twiss['q' + plane]]))
        return dict(name=np.array(self.bpm_names), dmux=advances[0], dmuy=advances[1],
                    noise_std=0.), ['name', 'dmux', 'dmuy']

    def _apply_noise(self, data):
        # Preserve the existing draw shape/order, including the closing BPM pair.
        sigma = self.noise_std
        if sigma:
            noise = self.rng.normal(scale=sigma, size=(2, len(self.bpm_names)))
            data['dmux'] += noise[0]
            data['dmuy'] += noise[1]
        data['noise_std'] = sigma
        data['uncertainty'] = dict(dmux=sigma, dmuy=sigma)


class PhaseOpticsMeasurement(Measurement):
    """Compose phase advances, horizontal dispersion and shared tune readings."""

    def __init__(self, line, reference, *, observation_names, noise_std, rng,
                 dispersion_measurement=None, tune_measurement=None):
        super().__init__(line, rng=rng)
        self.phase_measurement = PhaseMeasurement(line, reference,
            observation_names=observation_names, noise_std=noise_std, rng=rng)
        self.dispersion_measurement = dispersion_measurement or DispersionMeasurement(line)
        self.tune_measurement = tune_measurement or TuneMeasurement(line)
        self.indices = self.phase_measurement.indices
        self.bpm_names = self.phase_measurement.bpm_names

    @property
    def noise_std(self):
        return self.phase_measurement.noise_std

    @noise_std.setter
    def noise_std(self, value):
        self.phase_measurement.noise_std = value

    def _extract(self, acquisition):
        phases = acquisition.get(self.phase_measurement)
        dispersion = acquisition.get(self.dispersion_measurement)
        tunes = acquisition.get(self.tune_measurement)
        data = dict(name=phases.name.copy(), dmux=phases.dmux.copy(), dmuy=phases.dmuy.copy(),
            dx=dispersion.dx[self.indices].copy(), qx=tunes.qx, qy=tunes.qy, noise_std=phases.noise_std,
            uncertainty=dict(phases.uncertainty, dx=dispersion.uncertainty['dx'],
                             qx=tunes.uncertainty['qx'], qy=tunes.uncertainty['qy']))
        return data, ['name', 'dmux', 'dmuy', 'dx']
