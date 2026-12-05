"""Optics observables with shared acquisitions and independent readout hooks."""

import numpy as np

from measurement import Measurement


class TuneMeasurement(Measurement):
    def _extract(self, acquisition):
        twiss = acquisition.twiss
        return dict(name=np.array([], dtype=str), qx=float(twiss.qx), qy=float(twiss.qy),
                    uncertainty=dict(qx=0., qy=0.)), ['name']


class ChromaticityMeasurement(Measurement):
    """Noise-free Q' readout, cached within the current machine acquisition.

    A supplied on-momentum Twiss seeds a chromatic Twiss on first access.
    Trials already computed with chrom=True reuse their chromaticities directly.
    """

    def __init__(self, line, *, delta_chrom=2e-4):
        super().__init__(line, delta_chrom=delta_chrom)
        self.twiss_kwargs['chrom'] = True

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        if 'dqx' not in twiss or 'dqy' not in twiss:
            twiss = self.line.twiss4d(co_guess=twiss.particle_on_co, **self.twiss_kwargs)
        return dict(name=np.array([], dtype=str), dqx=float(twiss.dqx), dqy=float(twiss.dqy),
                    uncertainty=dict(dqx=0., dqy=0.)), ['name']

    def _validate(self, data):
        if not np.isfinite([data['dqx'], data['dqy']]).all():
            raise ValueError('Non-finite chromaticity measurement')


class DispersionMeasurement(Measurement):
    def _extract(self, acquisition):
        twiss = acquisition.twiss
        return dict(name=twiss.name.copy(), dx=twiss.dx.copy(), dy=twiss.dy.copy()), ['name', 'dx', 'dy']


class CouplingMeasurement(Measurement):
    """RDT readout; c_minus is currently the exact simulated observable.

    rdt_noise_std is the RMS magnitude of each complex RDT error; independent
    real and imaginary components each have standard deviation rdt_noise_std / sqrt(2).
    A future measured c_minus estimator belongs here, alongside the RDT errors.
    Dispersion and tunes are shared with the other correction stages.
    """

    def __init__(self, line, *, dispersion_measurement=None, tune_measurement=None,
                 rdt_noise_std=0., rng=None):
        super().__init__(line, rng=rng)
        self.rdt_noise_std = rdt_noise_std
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

    def _apply_noise(self, data):
        for name in ('f1001', 'f1010'):
            if self.rdt_noise_std:
                noise = self.rng.normal(scale=self.rdt_noise_std / np.sqrt(2),
                                        size=(2, len(data[name])))
                data[name] += noise[0] + 1j * noise[1]
            data['uncertainty'][name] = self.rdt_noise_std


class ChromaticCouplingMeasurement(Measurement):
    """Momentum slopes of the complex RDTs at one observation point.

    Both periodic off-momentum Twiss calculations use the supplied on-momentum
    closed orbit as their search seed. Read this while the line still matches
    the acquisition. The usual readout hooks apply; no noise is added by default.
    """

    def __init__(self, line, *, observation_name, delta_step, **twiss_kwargs):
        super().__init__(line, **twiss_kwargs)
        self.observation_name = observation_name
        self.delta_step = delta_step

    def _extract(self, acquisition):
        h = self.delta_step
        co_guess = acquisition.twiss.particle_on_co
        plus = self.line.twiss4d(delta0=h, co_guess=co_guess, **self.twiss_kwargs)
        minus = self.line.twiss4d(delta0=-h, co_guess=co_guess, **self.twiss_kwargs)
        g_minus = complex((plus['f1001', self.observation_name]
                           - minus['f1001', self.observation_name]) / (2*h))
        g_plus = complex((plus['f1010', self.observation_name]
                          - minus['f1010', self.observation_name]) / (2*h))
        return dict(name=np.array([], dtype=str), g_minus=g_minus, g_plus=g_plus,
                    uncertainty=dict(g_minus=0., g_plus=0.)), ['name']

    def _validate(self, data):
        if not np.isfinite([data['g_minus'], data['g_plus']]).all():
            raise ValueError('Non-finite chromatic coupling measurement')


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
