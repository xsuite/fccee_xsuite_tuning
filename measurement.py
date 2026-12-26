"""Acquisitions, BPM readout and shared measurements at one or more momenta."""

from collections.abc import Mapping
from contextlib import contextmanager

import numpy as np
import xtrack as xt
from optics import correction_twiss
from constraints import Constraint, response_targets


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


class MultiMomentumAcquisition(Mapping):
    """One independent acquisition per local momentum offset, including zero."""

    def __init__(self, twiss, *, ideal=False, line=None):
        self.line = line
        if 0. not in twiss:
            raise ValueError('Missing synchronous Twiss at delta=0')
        self._states = {delta: Acquisition(tw, ideal=ideal) for delta, tw in twiss.items()}

    def __getitem__(self, delta):
        return self._states[delta]

    def __iter__(self):
        return iter(self._states)

    def __len__(self):
        return len(self._states)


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
        if isinstance(acquisition, MultiMomentumAcquisition):
            return {delta: self.read(state) for delta, state in acquisition.items()}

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


class ChromaticOpticsReading(dict):
    """Tables by momentum, with the same data in the nominal response row order."""

    def __init__(self, tables, acquisition):
        super().__init__(tables)
        self.acquisition = acquisition
        self.twiss = acquisition[0.].twiss
        self.feedback = acquisition.iterations
        self.value = None
        self.metrics = None

    def __getitem__(self, key):
        # Keep the synchronous table at 0. distinct from response row zero.
        if isinstance(key, tuple) and key[0] == 'value':
            return self.value[key[1]]
        return super().__getitem__(key)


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


class MultiMomentumMeasurement(Measurement):
    """Declare each physical reading once for probes, objectives and constraints."""

    def __init__(self, evaluation, optics):
        super().__init__(evaluation.line, reference=evaluation.reference.twiss)
        self.evaluation, self.optics = evaluation, optics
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
        values = np.atleast_1d(read(self.evaluation.initial))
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

    def read_optics(self, acquisition):
        return ChromaticOpticsReading(self.optics.read(acquisition), acquisition)

    def project(self, measured):
        """Fill the optimizer rows from the same physical readings used to declare them."""
        measured.value = np.concatenate([np.atleast_1d(read(measured)) for read in self.readers])
        return measured

    def read(self, acquisition):
        return self.project(self.read_optics(acquisition))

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

    def ip_constraints(self, ip, *, optics=None):
        """Common IP bounds. The normal fit also preserves BPM beta and global coupling."""
        ev, rows = self.evaluation, self.rows
        limits = ip.limits()
        alpha = limits['max_ip_alpha']
        bounds = [Constraint.bounds(rows(name), lower=-alpha, upper=alpha, tag=name)
                  for name in ('ip_alfx', 'ip_alfy')]
        tol = limits['max_ip_beta_relative_error']
        for key in ('betx', 'bety'):
            name = 'ip_log_'+key
            beta = ev.reference.twiss[key][ev.reference.ip_indices]
            # A large incoming waist error can leave no positive lower bound.
            lower = np.log(beta) + np.log1p(-tol) if tol < 1 else np.log(np.finfo(float).tiny)
            upper = np.log(beta) + np.log1p(tol)
            bounds.append(Constraint.bounds(rows(name), lower=lower, upper=upper, tag=name))
            if optics is not None:
                name = 'bpm_log_'+key
                bounds.append(Constraint.rms(rows(name), center=np.log(ev.initial[0.][key][ev.reference.bpm_indices]),
                                             limit=optics.on_beta_change_rms, tag=name))

        dy = limits['max_ip_dy_m']
        bounds.append(Constraint.bounds(rows('ip_dy'), lower=-dy, upper=dy, tag='ip_dy'))
        if optics is not None:
            bounds.append(Constraint.norm(rows('global_cminus'), limit=limits['c_minus'], tag='global_cminus'))
        for key in ('f1001', 'f1010'):
            for real, imag in zip(rows('ip_'+key+'_real'), rows('ip_'+key+'_imag'), strict=True):
                bounds.append(Constraint.norm([real, imag], limit=limits['max_ip_'+key], tag=key))
        return bounds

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
