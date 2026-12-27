"""Acquisitions, BPM readout and shared measurements at one or more momenta."""

from contextlib import contextmanager

import numpy as np
import xtrack as xt
from optics import correction_twiss, ip_twiss


class Acquisition:
    """Hold one simulated machine state and its cached readings.

    Readings are lazy: requesting tunes or orbit does not draw phase noise.
    Cached data exclude the acquisition reference to avoid retaining cycles of
    large Twiss tables. Returned tables share the retained values; treat them
    as read-only snapshots. Request readings that use live instrument settings
    while the line still corresponds to this Twiss state.
    """

    def __init__(self, twiss, *, ideal=False):
        self.twiss = twiss
        self.ideal = ideal
        self._readings = {}

    def capture_settings(self, line, knobs, feedback, iterations, *, live=True):
        """Record the stage and feedback trims together for replay and rollback."""
        names = list(dict.fromkeys([*knobs, *feedback.knob_names]))
        values = np.array(line.get(names), dtype=float)
        self._correction_settings = {tuple(names): (values, feedback.snapshot() if live else None)}
        self.knob_values, self.feedback_values = values[:len(knobs)], values[len(knobs):]
        self.iterations = iterations


class Measurement(xt.Action):
    """Extract observables, apply readout effects, then retain the result.

    Subclasses implement _extract(acquisition), returning an xt.Table.
    _apply_systematics and _apply_noise modify only that acquisition's data.
    The uncertainty entry gives standard deviations in each observable's units,
    independently of correction weights. Ideal reference readings bypass both
    perturbation hooks.
    """

    def __init__(self, line, *, reference=None, rng=None, **twiss_kwargs):
        self.line = line
        self.reference_twiss = reference
        self.rng = rng
        self.twiss_kwargs = dict(twiss_kwargs, chrom=False)
        self._probe_kwargs = None

    @contextmanager
    def ideal_probes(self, **twiss_kwargs):
        """Use the reference orbit and bypass readout errors for numerical responses."""
        options = dict(self.twiss_kwargs, **twiss_kwargs)
        if hasattr(self.reference_twiss, 'particle_on_co'):
            options.setdefault('co_guess', self.reference_twiss.particle_on_co)
        options.setdefault('radiation_integrals', False)
        if getattr(self.line, '_radiation_model', None) != 'mean':
            options.setdefault('delta0', 0.)
        previous = self._probe_kwargs
        self._probe_kwargs = options
        try:
            yield
        finally:
            self._probe_kwargs = previous

    def run(self, allow_failure=False, *, co_guess=None):
        ideal = self._probe_kwargs is not None
        kwargs = (self._probe_kwargs if ideal else self.twiss_kwargs).copy()
        if co_guess is not None:
            kwargs['co_guess'] = co_guess
        twiss = correction_twiss(self.line, reference=self.reference_twiss, **kwargs)
        return self.from_twiss(twiss, ideal=ideal)

    def from_twiss(self, twiss, *, ideal=False):
        """Start a new acquisition from an existing Twiss table."""
        return self.read(Acquisition(twiss, ideal=ideal))

    def read(self, acquisition):
        """Sample once per acquisition, independently at each momentum offset."""
        if self not in acquisition._readings:
            acquisition._readings[self] = self._sample(acquisition)
        # Share the arrays, but keep the back-reference off the cached table.
        reading = acquisition._readings[self]._copy()
        reading._data.update(twiss=acquisition.twiss, acquisition=acquisition)
        return reading

    def _sample(self, acquisition):
        measured = self._extract(acquisition)
        if 'uncertainty' not in measured:
            # Metadata can have the same length as a column. Skip column inference.
            measured._data['uncertainty'] = {
                name: 0. for name in measured.cols.names if name != 'name'}
        if not acquisition.ideal:
            self._apply_systematics(measured, acquisition.twiss)
            self._apply_noise(measured)
        self._validate(measured)
        return measured

    def _extract(self, acquisition) -> xt.Table:
        """Return the observables with independent arrays for any mutable columns."""
        raise NotImplementedError

    def _apply_systematics(self, measured, twiss):
        """Override to apply instrument offsets, rolls, calibration, etc."""

    def _apply_noise(self, measured):
        """Override to add random measurement errors using the owned RNG."""

    def _validate(self, measured):
        """Override for observable-specific acquisition validity checks."""


class BetaMeasurement(Measurement):
    """Twiss beta and alpha in both planes at the lattice observation points."""

    def _extract(self, acquisition):
        columns = ['name', 'betx', 'bety', 'alfx', 'alfy']
        return xt.Table({key: acquisition.twiss[key].copy() for key in columns})


class DispersionMeasurement(Measurement):
    def _extract(self, acquisition):
        twiss = acquisition.twiss
        return xt.Table(dict(name=twiss.name.copy(), dx=twiss.dx.copy(), dy=twiss.dy.copy()))


def alignment_refs(line, names):
    """Resolve alignment variable references for the requested BPM visits.

    Parameters
    ----------
    line : xtrack.Line
        Machine with optional BPM alignment errors.
    names : sequence of str
        BPM names in trajectory order, possibly repeated across turns.

    Returns
    -------
    refs : list of list or None
        Live variable accessors grouped by horizontal offset, vertical offset
        and roll, or None for a nominal machine with ideal BPMs.
    """
    if 'tuning_errors' not in line.metadata:
        return None
    alignment = line.metadata['tuning_errors']['bpm_alignment_variables']
    variables = line.vars
    return [[variables[alignment[name][key]].xdeps for name in names]
            for key in ('shift_x', 'shift_y', 'rot_s_rad')]


def aligned_positions(trajectory, alignment_refs):
    """Subtract BPM offsets and rotate positions into the BPM frames.

    Parameters
    ----------
    trajectory : xtrack.Table
        Trajectory containing horizontal and vertical positions in metres.
    alignment_refs : list of list or None
        Live accessors for offsets in metres and rolls in radians, grouped by
        horizontal offset, vertical offset and roll in trajectory order.

    Returns
    -------
    x : numpy.ndarray
        Horizontal BPM readings in metres.
    y : numpy.ndarray
        Vertical BPM readings in metres.
    """
    if alignment_refs is None:
        return trajectory.x, trajectory.y
    dx, dy, roll = np.array([[ref.value for ref in row] for row in alignment_refs])
    x, y = trajectory.x - dx, trajectory.y - dy
    return x * np.cos(roll) + y * np.sin(roll), -x * np.sin(roll) + y * np.cos(roll)


class IPOpticsMeasurement(Measurement):
    """Compose retained IP and BPM readings in lattice order for one momentum.

    Phase advances start at a BPM and end at the next BPM, including the wrap.
    They are undefined at other elements. Local orbit readout uses the lattice
    frame, consistent with the IP feedback and the nominal response.
    """

    def __init__(self, line, reference, *, observation_names):
        super().__init__(line, reference=reference)
        # Each instrument is defined alongside the correction that uses it.
        from corr_coupling import CouplingMeasurement
        from corr_optics import PhaseMeasurement
        from corr_orbit import OrbitMeasurement
        from corr_tune import TuneMeasurement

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
        orbit = self.orbit_measurement.read(acquisition)
        phase = self.phase_measurement.read(acquisition)
        tunes = self.tune_measurement.read(acquisition)
        beta = self.beta_measurement.read(acquisition)
        dispersion = self.dispersion_measurement.read(acquisition)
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
            coupling = self.coupling_measurement.read(acquisition)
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


class ChromaticOpticsReading(dict):
    """Measured tables keyed by momentum, with one snapshot for the entire scan."""

    def __init__(self, acquisition, optics):
        super().__init__({0.: optics.read(acquisition)})
        self.update((d, optics.read(state)) for d, state in acquisition.offsets.items())
        self.acquisition = acquisition
        self.twiss = acquisition.twiss
        self.metrics = None

    @property
    def off_momentum(self):
        return {d: state.twiss for d, state in self.acquisition.offsets.items()}


class MultiMomentumMeasurement(Measurement):
    """Run feedback once and read the optics at each momentum with the same trims."""

    def __init__(self, line, reference, feedback, *, offsets, knobs, nominal=False,
                 initial_off=None, check_feedback=None):
        super().__init__(line, reference=reference.twiss)
        self.reference, self.feedback, self.knobs = reference, feedback, knobs
        self.momentum_offsets = tuple(offsets)
        self.check_feedback = check_feedback
        self.optics = IPOpticsMeasurement(line, reference.twiss,
            observation_names=reference.twiss.name[reference.bpm_indices])

        # The incoming scan sets the preservation targets. Only nominal probes
        # use that same scan as the error-free reference.
        if initial_off is not None and tuple(initial_off) != self.momentum_offsets:
            raise ValueError('Incoming off-momentum offsets differ')
        self.initial = self.read(self.scan(feedback.base, off=initial_off, ideal=nominal))
        if nominal:
            reference.off_momentum = self.initial.off_momentum
            self.reference_optics = self.initial
        else:
            if tuple(reference.off_momentum) != self.momentum_offsets:
                raise ValueError('Nominal off-momentum reference offsets differ')
            self.reference_optics = {d: self.optics.from_twiss(tw, ideal=True)
                                     for d, tw in {0.: reference.twiss, **reference.off_momentum}.items()}

    def off_momentum_twiss(self, sync, *, offsets=None, line=None):
        """Solve 5D optics at offsets relative to the reference synchronous momentum."""
        line = self.line if line is None else line
        offsets = self.momentum_offsets if offsets is None else offsets
        kw = self.reference.twiss_kwargs
        return {d: line.twiss(method='5d', delta0=kw['delta0'] + d,
                    co_guess=sync.particle_on_co, radiation_method=kw['radiation_method'],
                    chrom=False, coupling_edw_teng=True, steps_R_matrix=kw['steps_R_matrix'])
                for d in offsets}

    def scan(self, sync, *, off=None, iterations=(), ideal=False, line=None):
        line = self.line if line is None else line
        scan = Acquisition(sync, ideal=ideal)
        scan.line = line
        if off is None:
            off = self.off_momentum_twiss(sync, line=line)
        scan.offsets = {d: Acquisition(tw, ideal=ideal) for d, tw in off.items()}
        scan.capture_settings(line, self.knobs, self.feedback, iterations, live=line is self.line)
        return scan

    def read(self, acquisition):
        """Keep one instrument cache per offset, even when replaying a scan."""
        return ChromaticOpticsReading(acquisition, self.optics)

    def measure(self, *, ideal=False):
        sync, iterations = self.feedback.correct()
        if self.check_feedback is not None:
            self.check_feedback(iterations)
        return self.read(self.scan(sync, iterations=iterations, ideal=ideal))

    def validation_twiss(self, measured, offset):
        """Start an extra momentum point from the nearest measured closed orbit."""
        scan = measured.acquisition
        if offset in measured:
            return measured[offset].twiss
        nearest = min(measured, key=lambda d: abs(d - offset))
        return self.off_momentum_twiss(measured[nearest].twiss, offsets=(offset,), line=scan.line)[offset]

    def measure_checkpoint(self, candidate):
        """Read the saved machine without feedback, noise or changes to the live fit."""
        from machine_preparation import load_correction_line

        ref = self.reference
        line = load_correction_line(candidate, ref.reference_dir, start=ref.twiss.name[0])
        acquisition = self.scan(ip_twiss(line, ref), line=line, ideal=True)
        return self.read(acquisition)

    def run(self, allow_failure=False):
        return self.measure(ideal=self._probe_kwargs is not None)
