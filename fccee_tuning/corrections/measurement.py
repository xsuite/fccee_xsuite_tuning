"""Acquire Twiss tables and read instruments at one or more momenta.

A measurement is the instrument. An acquisition holds raw Twiss data and
caches the samples for that machine state. A reading contains the observables
used by the correction, including any instrument errors.
"""

from contextlib import contextmanager

import numpy as np
import xtrack as xt
from fccee_tuning.machine.optics import correction_twiss, ip_twiss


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

    def capture_settings(self, line, knobs, feedback, feedback_history, *, live=True):
        """Record the stage and feedback trims together for replay and rollback."""
        names = list(dict.fromkeys([*knobs, *feedback.knob_names]))
        values = np.array(line.get(names), dtype=float)
        self._correction_settings = {tuple(names): (values, feedback.snapshot() if live else None)}
        self.knob_values, self.feedback_values = values[:len(knobs)], values[len(knobs):]
        self.feedback_history = feedback_history


class Measurement(xt.Action):
    """Extract observables, apply readout effects, then retain the result.

    Subclasses implement _extract(acquisition), returning an xt.Table.
    _apply_systematics and _apply_noise modify only that acquisition's data.
    The uncertainty entry gives standard deviations in each observable's units,
    independently of correction weights. Ideal reference readings bypass both
    perturbation hooks.
    """

    def __init__(self, line, *, reference_twiss=None, rng=None, **twiss_kwargs):
        self.line = line
        self.reference_twiss = reference_twiss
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
        twiss = correction_twiss(line=self.line, reference_twiss=self.reference_twiss, **kwargs)
        return self.from_twiss(twiss=twiss, ideal=ideal)

    def from_twiss(self, twiss, *, ideal=False):
        """Start a new acquisition from an existing Twiss table."""
        acquisition = Acquisition(twiss=twiss, ideal=ideal)
        return self.read(acquisition=acquisition)

    def read(self, acquisition):
        """Sample once per acquisition, independently at each momentum offset."""
        if self not in acquisition._readings:
            acquisition._readings[self] = self._sample(acquisition)
        # Share the arrays, but keep the back-reference off the cached table.
        reading = acquisition._readings[self]._copy()
        reading._data.update(twiss=acquisition.twiss, acquisition=acquisition)
        return reading

    def _sample(self, acquisition):
        reading = self._extract(acquisition)
        if 'uncertainty' not in reading:
            # Metadata can have the same length as a column. Skip column inference.
            reading._data['uncertainty'] = {
                name: 0. for name in reading.cols.names if name != 'name'}
        if not acquisition.ideal:
            self._apply_systematics(reading, acquisition.twiss)
            self._apply_noise(reading)
        self._validate(reading)
        return reading

    def _extract(self, acquisition) -> xt.Table:
        """Return the observables with independent arrays for any mutable columns."""
        raise NotImplementedError

    def _apply_systematics(self, reading, twiss):
        """Override to apply instrument offsets, rolls, calibration, etc."""

    def _apply_noise(self, reading):
        """Override to add random measurement errors using the owned RNG."""

    def _validate(self, reading):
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

    def __init__(self, line, reference_twiss, *, observation_names):
        super().__init__(line=line, reference_twiss=reference_twiss)
        # Each instrument is defined alongside the correction that uses it.
        from fccee_tuning.corrections.corr_coupling import CouplingMeasurement
        from fccee_tuning.corrections.corr_optics import PhaseMeasurement
        from fccee_tuning.corrections.corr_orbit import OrbitMeasurement
        from fccee_tuning.corrections.corr_tune import TuneMeasurement

        self.tune_measurement = TuneMeasurement(line=line)
        self.dispersion_measurement = DispersionMeasurement(line=line)
        self.beta_measurement = BetaMeasurement(line=line)
        self.phase_measurement = PhaseMeasurement(line=line, reference_twiss=reference_twiss,
            observation_names=observation_names, noise_std=0., rng=None)
        self.orbit_measurement = OrbitMeasurement(line=line,
            observation_names=self.phase_measurement.bpm_names, apply_alignment=False)
        self.coupling_measurement = CouplingMeasurement(line=line,
            tune_measurement=self.tune_measurement, dispersion_measurement=self.dispersion_measurement)

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        if not np.array_equal(twiss.name, self.reference_twiss.name):
            raise ValueError('IP observation ordering differs from the reference')
        bpm = self.phase_measurement.indices
        orbit_reading = self.orbit_measurement.read(acquisition=acquisition)
        phase_reading = self.phase_measurement.read(acquisition=acquisition)
        tune_reading = self.tune_measurement.read(acquisition=acquisition)
        beta_reading = self.beta_measurement.read(acquisition=acquisition)
        dispersion_reading = self.dispersion_measurement.read(acquisition=acquisition)
        data = dict(name=twiss.name.copy(), qx=tune_reading.qx, qy=tune_reading.qy)
        uncertainty = {**tune_reading.uncertainty, **beta_reading.uncertainty, **dispersion_reading.uncertainty}
        columns = ['name']

        def bpm_uncertainty(sigma):
            # Per-monitor uncertainties use the same lattice indices as the readings.
            if np.ndim(sigma) == 0:
                return sigma
            result = np.zeros(len(twiss.name))
            result[bpm] = sigma
            return result

        for plane in 'xy':
            data[plane] = twiss[plane].copy()
            data[plane][bpm] = orbit_reading['b'+plane]
            uncertainty[plane] = bpm_uncertainty(orbit_reading.uncertainty['b'+plane])
            key = 'dmu'+plane
            data[key] = np.full(len(twiss.name), np.nan)
            data[key][bpm] = phase_reading[key]
            uncertainty[key] = bpm_uncertainty(phase_reading.uncertainty[key])
            columns.extend([plane, key])
        for key in ('betx', 'bety', 'alfx', 'alfy'):
            data[key] = beta_reading[key].copy()
            columns.append(key)
        for key in ('dx', 'dy'):
            data[key] = dispersion_reading[key].copy()
            columns.append(key)
        if 'f1001' in twiss:
            coupling_reading = self.coupling_measurement.read(acquisition=acquisition)
            for key in ('f1001', 'f1010'):
                data[key] = coupling_reading[key].copy()
                columns.append(key)
            data['c_minus'] = coupling_reading.c_minus
            uncertainty.update(coupling_reading.uncertainty)
        # These quantities are currently exact in the IP model.
        for key in ('px', 'py', 'dpx', 'dpy', 'mux', 'muy'):
            if key in twiss:
                data[key] = twiss[key].copy()
                columns.append(key)
        for key in ('qs', 'c_minus_re_0', 'c_minus_im_0'):
            if key in twiss:
                data[key] = float(twiss[key])
                uncertainty[key] = 0.
        data['uncertainty'] = {key: uncertainty.get(key, 0.) for key in data if key != 'name'}
        return xt.Table(data, col_names=columns)


class ChromaticOpticsReading(dict):
    """Readings keyed by momentum offset. The shared acquisition holds the raw scan."""

    def __init__(self, acquisition, optics_measurement):
        super().__init__({0.: optics_measurement.read(acquisition=acquisition)})
        for delta, offset_acquisition in acquisition.off_momentum_acquisitions.items():
            self[delta] = optics_measurement.read(acquisition=offset_acquisition)
        self.acquisition = acquisition
        self.twiss = acquisition.twiss
        self.metrics = None

    @property
    def off_momentum_twiss(self):
        return {delta: acquisition.twiss
                for delta, acquisition in self.acquisition.off_momentum_acquisitions.items()}


class MultiMomentumMeasurement(Measurement):
    """Run orbit/tune feedback once per scan and use the same trims at every momentum."""

    def __init__(self, line, reference, feedback, *, offsets, knobs, check_feedback=None):
        super().__init__(line=line, reference_twiss=reference.twiss)
        self.reference, self.feedback, self.knobs = reference, feedback, knobs
        self.momentum_offsets = tuple(offsets)
        self.check_feedback = check_feedback
        self.optics_measurement = IPOpticsMeasurement(line=line, reference_twiss=reference.twiss,
            observation_names=reference.twiss.name[reference.bpm_indices])

    def off_momentum_twiss(self, starting_twiss, *, offsets=None, line=None):
        """Solve 5D optics at offsets relative to the reference synchronous momentum."""
        line = self.line if line is None else line
        offsets = self.momentum_offsets if offsets is None else offsets
        twiss_kwargs = self.reference.twiss_kwargs
        return {d: line.twiss(method='5d', delta0=twiss_kwargs['delta0'] + d,
                    co_guess=starting_twiss.particle_on_co, radiation_method=twiss_kwargs['radiation_method'],
                    chrom=False, coupling_edw_teng=True, steps_R_matrix=twiss_kwargs['steps_R_matrix'])
                for d in offsets}

    def scan(self, *, on_momentum_twiss: xt.TwissTable, off_momentum_twiss=None, feedback_history=(),
             ideal=False, line=None) -> Acquisition:
        """Capture the supplied synchronous optics and reuse any supplied offset tables."""
        line = self.line if line is None else line
        acquisition = Acquisition(twiss=on_momentum_twiss, ideal=ideal)
        acquisition.line = line
        if off_momentum_twiss is None:
            off_momentum_twiss = self.off_momentum_twiss(starting_twiss=on_momentum_twiss, line=line)
        elif tuple(off_momentum_twiss) != self.momentum_offsets:
            raise ValueError('Incoming off-momentum offsets differ')
        acquisition.off_momentum_acquisitions = {
            delta: Acquisition(twiss=twiss, ideal=ideal) for delta, twiss in off_momentum_twiss.items()}
        acquisition.capture_settings(
            line=line, knobs=self.knobs, feedback=self.feedback,
            feedback_history=feedback_history, live=line is self.line)
        return acquisition

    def read(self, acquisition: Acquisition) -> ChromaticOpticsReading:
        """Keep one instrument cache per offset, even when replaying a scan."""
        return ChromaticOpticsReading(acquisition=acquisition, optics_measurement=self.optics_measurement)

    def read_reference(self) -> dict[float, xt.Table]:
        """Read the saved nominal tables without feedback, Twiss or instrument errors."""
        reference = self.reference
        if reference.off_momentum_twiss is None or tuple(reference.off_momentum_twiss) != self.momentum_offsets:
            raise ValueError('Nominal off-momentum reference offsets differ')
        tables = {0.: reference.twiss, **reference.off_momentum_twiss}
        return {d: self.optics_measurement.from_twiss(twiss=twiss, ideal=True) for d, twiss in tables.items()}

    def measure(self, *, ideal=False) -> ChromaticOpticsReading:
        on_momentum_twiss, feedback_history = self.feedback.correct()
        if self.check_feedback is not None:
            self.check_feedback(feedback_history)
        acquisition = self.scan(
            on_momentum_twiss=on_momentum_twiss, feedback_history=feedback_history, ideal=ideal)
        return self.read(acquisition=acquisition)

    def validation_twiss(self, reading, offset) -> xt.TwissTable:
        """Start an extra momentum point from the nearest measured closed orbit."""
        if offset in reading:
            return reading[offset].twiss
        nearest = min(reading, key=lambda d: abs(d - offset))
        starting_twiss = reading[nearest].twiss
        return self.off_momentum_twiss(
            starting_twiss=starting_twiss, offsets=(offset,), line=reading.acquisition.line)[offset]

    def measure_checkpoint(self, checkpoint_path) -> ChromaticOpticsReading:
        """Read the saved machine without feedback, noise or changes to the live fit."""
        from fccee_tuning.machine.machine_preparation import load_correction_line

        reference = self.reference
        line = load_correction_line(
            path=checkpoint_path, reference_dir=reference.reference_dir, start=reference.twiss.name[0])
        reloaded_twiss = ip_twiss(line=line, reference=reference)
        acquisition = self.scan(on_momentum_twiss=reloaded_twiss, line=line, ideal=True)
        return self.read(acquisition=acquisition)

    def run(self, allow_failure=False):
        return self.measure(ideal=self._probe_kwargs is not None)
