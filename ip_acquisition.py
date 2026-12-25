"""IP optics at a fixed set of trims, after orbit and tune feedback."""

import numpy as np
import xtrack as xt

from correction import Correction
from correction_optimizer import CorrectionOptimizer
from constraints import response_targets
from corr_coupling import CouplingMeasurement
from corr_optics import PhaseMeasurement
from corr_orbit import OrbitMeasurement
from corr_tune import TuneMeasurement
from measurement import BetaMeasurement, DispersionMeasurement, Measurement, MultiMomentumAcquisition


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def check_inner_feedback(iterations):
    """Check the tight orbit and tune tolerances used by waist and nominal skew probes."""
    final = iterations[-1]
    orbit_error = max(final['orbit']['after'].values())
    tune_error = max(abs(v) for v in final['tune_error'])
    if orbit_error > 1e-9 or tune_error > 1e-7:
        raise RuntimeError(f'Inner correction failed: orbit RMS={orbit_error:g}, tune error={tune_error:g}')
    return final


IP_GAINS = (1., .5, .25, .125, .0625)
IP_KNOB_REGULARIZATION_WEIGHT = .03


class ChromaticOpticsReading(dict):
    """Tables by momentum, with the same data in the nominal response row order."""

    def __init__(self, tables, acquisition, values):
        super().__init__(tables)
        self.acquisition = acquisition
        self.twiss = acquisition[0.].twiss
        self.feedback = acquisition.iterations
        self.value = values
        self.metrics = None

    def __getitem__(self, key):
        # Keep the synchronous table at 0. distinct from response row zero.
        if isinstance(key, tuple) and key[0] == 'value':
            return self.value[key[1]]
        return super().__getitem__(key)


class MultiMomentumCorrection(Correction):
    """Acquire the full scan with feedback applied only on momentum."""

    default_gains = IP_GAINS
    knob_regularization_weight = IP_KNOB_REGULARIZATION_WEIGHT
    trial_errors = (ValueError, RuntimeError)
    retry_set_errors = False
    error_format = staticmethod(repr)

    def _scan_options(self, dk, current_cost):
        return {} if current_cost is None else dict(current_cost=current_cost)

    def _goal(self, measured):
        # The chromatic fits check the physical limits only after minimization.
        return False

    def build_optimizer(self, response, *, name, reference_twiss, settings, goal):
        """Bind the declared rows and nominal response to the retained reading."""
        measurement = self.measurement
        if response['matrix'].shape != (len(measurement.readings), len(measurement.vary)):
            raise ValueError(f'Incompatible {name} response shape')
        optimizer = CorrectionOptimizer(
            line=self.line, name=name, reference_twiss=reference_twiss, settings=settings,
            vary=measurement.vary, targets=measurement.objectives, constraints=measurement.constraints,
            action_results={measurement: self.measured}, goal=goal,
            compute_metrics=lambda opt, measured: opt.correction.metrics(measured))
        optimizer.measurement = measurement
        optimizer.correction = self
        measurement.bind_response(optimizer, response)
        self.optimizer = optimizer
        return optimizer

    def evaluate(self, *, ideal=False):
        """Return normalized rows for a finite-difference response probe."""
        self.retain(self.measure(ideal=ideal))
        return self.measured.value / self.measurement.scales

    def metrics(self, measured=None):
        """Share diagnostics across guards and reports for this stage's reading."""
        measured = self.measured if measured is None else measured
        if measured.metrics is None:
            measured.metrics = self._compute_metrics(measured)
        return measured.metrics

    def off(self, sync, *, offsets=None):
        offsets = self.settings.momentum_offsets if offsets is None else offsets
        kw = self.reference.twiss_kwargs
        return {d: self.line.twiss(method='5d', delta0=kw['delta0'] + d,
                    co_guess=sync.particle_on_co, radiation_method=kw['radiation_method'],
                    chrom=False, coupling_edw_teng=True, steps_R_matrix=kw['steps_R_matrix'])
                for d in offsets}

    def scan(self, sync, *, off=None, iterations=(), ideal=False):
        if off is None:
            off = self.off(sync)
        acquisition = MultiMomentumAcquisition({0.: sync, **off}, ideal=ideal)
        return self.capture_settings(acquisition, iterations=iterations)

    def measure(self, *, ideal=False):
        return self.measurement.from_acquisition(self.acquire(ideal=ideal))

    def acquire(self, *, ideal=False):
        sync, iterations = self.feedback.correct()
        return self.scan(sync, iterations=iterations, ideal=ideal)

    def set(self, values):
        self.feedback.reset()
        self.line.set(self.knobs, values)

    def retain(self, measured):
        super().retain(measured)
        self.last_off = {d: state.twiss for d, state in measured.acquisition.items() if d != 0.}
        self.last_feedback = measured.feedback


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
        return xt.Table(data, col_names=columns)


class MultiMomentumMeasurement(Measurement):
    """Declare each physical reading once for probes, objectives and constraints."""

    def __init__(self, evaluation, optics, entrance):
        super().__init__(evaluation.line, reference=evaluation.reference.twiss)
        self.evaluation, self.optics, self.entrance = evaluation, optics, entrance
        self.groups = {}

    def rows(self, name, read=None, *, scale=None):
        """Register a vector of readings or reuse the targets for an existing vector."""
        if name in self.groups:
            rows, _, defined_scale = self.groups[name]
            if scale is not None and scale != defined_scale:
                raise ValueError(f'Conflicting scales for {name}')
            return rows
        if read is None:
            raise KeyError(f'Undefined chromatic reading {name}')
        scale = 1. if scale is None else scale
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f'Invalid scale for {name}')
        values = np.atleast_1d(read(self.entrance))
        rows = [self.target(name, value=v, weight=1./scale, tag=f'{name}@{i}')
                for i, v in enumerate(values)]
        self.groups[name] = rows, read, scale
        return rows

    def targets(self, name, read, *, scale, value=None):
        """Target the incoming reading unless an explicit value is supplied."""
        rows = self.rows(name, read, scale=scale)
        if value is not None:
            for row, goal in zip(rows, np.broadcast_to(value, len(rows)), strict=True):
                row.value = goal
        return rows

    def declare_fit(self, vary):
        """Keep response rows in declaration order within each momentum group."""
        self.vary, self.objectives, self.readings = vary, [], []
        self.readers, self.layout = [], []
        self.constraints, scales = [], []
        for targets, constraints in self.declarations():
            self.objectives.extend(targets)
            self.constraints.extend(constraints)
            for name in dict.fromkeys(t.tar for t in response_targets(targets, constraints)):
                rows, read, scale = self.groups[name]
                self.readings.extend(rows)
                self.readers.append(read)
                scales.extend([scale] * len(rows))
                self.layout.append(dict(name=name, length=len(rows), scale=float(scale)))
        if not self.objectives or not vary:
            raise ValueError('Chromatic correction needs objectives and varying knobs')
        self.scales = np.asarray(scales, float)
        for i, row in enumerate(self.readings):
            row.tar = ('value', i)

    def bind_response(self, optimizer, response):
        """Restore physical derivatives in optimizer order before Xdeps applies weights."""
        order = [target.tar[1] for target in optimizer.targets]
        matrix = response['matrix'][order]
        matrix *= self.scales[order, None]
        matrix /= [v.weight for v in self.vary]
        optimizer.set_response(matrix)

    def from_acquisition(self, acquisition):
        tables = self.optics.from_acquisition(acquisition)
        values = np.concatenate([np.atleast_1d(read(tables)) for read in self.readers])
        return ChromaticOpticsReading(tables, acquisition, values)

    def run(self, allow_failure=False):
        return self.evaluation.measure(ideal=self._probe_kwargs is not None)

    def coupling_targets(self, delta, ip_scale, bpm_scale, value=None):
        ref = self.evaluation.reference
        prefix = f'off_{delta:+.4f}_' if delta else ''
        for key in ('f1001', 'f1010'):
            for part in ('real', 'imag'):
                for at, indices, scale in [('ip', ref.ip_indices, ip_scale), ('bpm', ref.bpm_indices, bpm_scale)]:
                    def read(t, key=key, part=part, indices=indices):
                        return getattr(t[delta][key], part)[indices]
                    yield from self.targets(f'{prefix}{at}_{key}_{part}', read, value=value, scale=scale)

    def on_momentum_targets(self, *, match_ip):
        """Preserve the incoming optics or match the IP waist and coupling to design."""
        ref = self.evaluation.reference
        ip, bpm, norm = ref.ip_indices, ref.bpm_indices, ref.bpm_norm
        target = self.targets
        zero = 0. if match_ip else None
        return [
            *target('tunes', lambda t: [t[0.].qx, t[0.].qy], scale=1e-4),
            *target('bpm_x', lambda t: t[0.].x[bpm], scale=2e-6*norm),
            *target('bpm_y', lambda t: t[0.].y[bpm], scale=2e-6*norm),
            *target('bpm_log_betx', lambda t: np.log(t[0.].betx[bpm]), scale=.01*norm),
            *target('bpm_log_bety', lambda t: np.log(t[0.].bety[bpm]), scale=.01*norm),
            *target('bpm_mux', lambda t: t[0.].mux[bpm], scale=1e-3*norm),
            *target('bpm_muy', lambda t: t[0.].muy[bpm], scale=1e-3*norm),
            *target('ip_alfx', lambda t: t[0.].alfx[ip], value=zero, scale=.01),
            *target('ip_alfy', lambda t: t[0.].alfy[ip], value=zero, scale=.01),
            *target('ip_log_betx', lambda t: np.log(t[0.].betx[ip]), scale=.005,
                    value=np.log(ref.twiss.betx[ip]) if match_ip else None),
            *target('ip_log_bety', lambda t: np.log(t[0.].bety[ip]), scale=.005,
                    value=np.log(ref.twiss.bety[ip]) if match_ip else None),
            *self.coupling_targets(0., 3e-4, 2e-3*norm, value=zero),
            *target('ip_dy', lambda t: t[0.].dy[ip], value=zero, scale=1e-6),
            *target('ip_dpy', lambda t: t[0.].dpy[ip], value=zero, scale=1e-4),
            *target('bpm_dy', lambda t: t[0.].dy[bpm], scale=1e-4*norm),
        ]
