"""One acquisition, retained observable readings, and common readout hooks."""

from collections.abc import Mapping
from contextlib import contextmanager

import xtrack as xt
from commissioning_radiation import correction_twiss


class Acquisition:
    """Sample each measurement once from a fixed simulated machine state.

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

    def get(self, measurement):
        if measurement not in self._readings:
            self._readings[measurement] = measurement._read(self)
        # Share the arrays, but keep the back-reference off the cached table.
        measured = self._readings[measurement]._copy()
        measured._data.update(twiss=self.twiss, acquisition=self)
        return measured


class MultiMomentumAcquisition(Mapping):
    """One independent acquisition per local momentum offset, including zero."""

    def __init__(self, twiss, *, ideal=False):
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
        """Start a new acquisition; use its get() method to share other readings."""
        return self.from_acquisition(Acquisition(twiss, ideal=ideal))

    def from_acquisition(self, acquisition):
        """Read one retained state or a table per momentum, without running Twiss."""
        if isinstance(acquisition, MultiMomentumAcquisition):
            return {delta: state.get(self) for delta, state in acquisition.items()}
        return acquisition.get(self)

    def _read(self, acquisition):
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
