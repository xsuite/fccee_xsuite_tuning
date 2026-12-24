"""Optics observables with shared acquisitions and independent readout hooks."""

import numpy as np

from measurement import Measurement
from commissioning_radiation import correction_twiss
from corr_orbit import OrbitMeasurement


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
        if not hasattr(twiss, 'dqx') or not hasattr(twiss, 'dqy'):
            twiss = correction_twiss(self.line, reference=self.reference_twiss,
                                     co_guess=twiss.particle_on_co, **self.twiss_kwargs)
        return dict(name=np.array([], dtype=str), dqx=float(twiss.dqx), dqy=float(twiss.dqy),
                    uncertainty=dict(dqx=0., dqy=0.)), ['name']

    def _validate(self, data):
        if not np.isfinite([data['dqx'], data['dqy']]).all():
            raise ValueError('Non-finite chromaticity measurement')


class BetaMeasurement(Measurement):
    """Twiss beta and alpha in both planes at the lattice observation points."""

    def _extract(self, acquisition):
        columns = ['name', 'betx', 'bety', 'alfx', 'alfy']
        return {key: acquisition.twiss[key].copy() for key in columns}, columns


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

    @staticmethod
    def add_rdt_views(data):
        """Expose NumPy views so Table need not evaluate a complex expression per BPM."""
        columns = []
        for key in ('f1001', 'f1010'):
            data[key + '.real'] = data[key].real
            data[key + '.imag'] = data[key].imag
            columns.extend([key + '.real', key + '.imag'])
        return columns

    def _read(self, acquisition):
        data, columns = super()._read(acquisition)
        # Use the final arrays after readout effects, including any replacements.
        return data, columns + self.add_rdt_views(data)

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


def phase_advances(tw, indices, plane):
    """Adjacent phase advances, including the pair across the ring boundary."""
    mu = tw['mu' + plane][indices]
    return np.diff(mu, append=mu[0] + tw['q' + plane])


class PhaseMeasurement(Measurement):
    """Adjacent-BPM phase advances, with the existing independent pair noise."""

    def __init__(self, line, reference, *, observation_names, noise_std, rng):
        super().__init__(line, reference=reference, rng=rng)
        self.indices = np.sort(reference.rows.indices[list(observation_names)])
        self.bpm_names = list(reference.name[self.indices])
        self.noise_std = noise_std

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        advances = [phase_advances(twiss, self.indices, plane) for plane in 'xy']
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
        super().__init__(line, reference=reference, rng=rng)
        self.phase_measurement = PhaseMeasurement(line, reference,
            observation_names=observation_names, noise_std=noise_std, rng=rng)
        self.dispersion_measurement = dispersion_measurement or DispersionMeasurement(line, reference=reference)
        self.tune_measurement = tune_measurement or TuneMeasurement(line, reference=reference)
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


class IPOpticsMeasurement(Measurement):
    """Compose retained IP and BPM readings in lattice order for one momentum.

    Phase advances start at a BPM and end at the next BPM, including the wrap.
    They are undefined at other elements. Local orbit readout uses the lattice
    frame, consistent with the IP feedback and the nominal response.
    """

    def __init__(self, line, reference, *, observation_names):
        super().__init__(line, reference=reference)
        self.tune_measurement = TuneMeasurement(line)
        self.dispersion_measurement = DispersionMeasurement(line)
        self.beta_measurement = BetaMeasurement(line)
        self.phase_measurement = PhaseMeasurement(line, reference,
            observation_names=observation_names, noise_std=0., rng=None)
        self.orbit_measurement = OrbitMeasurement(line,
            observation_names=self.phase_measurement.bpm_names, apply_alignment=False)
        self.coupling_measurement = CouplingMeasurement(line,
            tune_measurement=self.tune_measurement, dispersion_measurement=self.dispersion_measurement)

    def _extract(self, acquisition):
        tw = acquisition.twiss
        if not np.array_equal(tw.name, self.reference_twiss.name):
            raise ValueError('IP observation ordering differs from the reference')
        bpm = self.phase_measurement.indices
        orbit = acquisition.get(self.orbit_measurement)
        phase = acquisition.get(self.phase_measurement)
        tunes = acquisition.get(self.tune_measurement)
        beta = acquisition.get(self.beta_measurement)
        dispersion = acquisition.get(self.dispersion_measurement)
        data = dict(name=tw.name.copy(), qx=tunes.qx, qy=tunes.qy)
        uncertainty = {**tunes.uncertainty, **beta.uncertainty, **dispersion.uncertainty}
        columns = ['name']

        def bpm_uncertainty(sigma):
            # Per-monitor uncertainties use the same lattice indices as the readings.
            if np.ndim(sigma) == 0:
                return sigma
            result = np.zeros(len(tw.name))
            result[bpm] = sigma
            return result

        for plane in 'xy':
            data[plane] = tw[plane].copy()
            data[plane][bpm] = orbit['b'+plane]
            uncertainty[plane] = bpm_uncertainty(orbit.uncertainty['b'+plane])
            key = 'dmu'+plane
            data[key] = np.full(len(tw.name), np.nan)
            data[key][bpm] = phase[key]
            uncertainty[key] = bpm_uncertainty(phase.uncertainty[key])
            columns.extend([plane, key])
        for key in ('betx', 'bety', 'alfx', 'alfy'):
            data[key] = beta[key].copy()
            columns.append(key)
        for key in ('dx', 'dy'):
            data[key] = dispersion[key].copy()
            columns.append(key)
        if 'f1001' in tw:
            coupling = acquisition.get(self.coupling_measurement)
            for key in ('f1001', 'f1010'):
                data[key] = coupling[key].copy()
                columns.append(key)
            data['c_minus'] = coupling.c_minus
            uncertainty.update(coupling.uncertainty)
        # These quantities are currently exact in the IP model.
        for key in ('px', 'py', 'dpx', 'dpy', 'mux', 'muy'):
            if key in tw:
                data[key] = tw[key].copy()
                columns.append(key)
        for key in ('qs', 'c_minus_re_0', 'c_minus_im_0'):
            if key in tw:
                data[key] = float(tw[key])
                uncertainty[key] = 0.
        data['uncertainty'] = {key: uncertainty.get(key, 0.) for key in data if key != 'name'}
        return data, columns
