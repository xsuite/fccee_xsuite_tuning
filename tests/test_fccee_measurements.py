"""Shared readouts, perturbation hooks and acquisition lifetime."""

from copy import deepcopy
from types import SimpleNamespace
import weakref

import numpy as np
import xtrack as xt

from fccee_tuning.commissioning.commissioning_correction import CommissioningCorrection
from fccee_tuning.corrections.corr_coupling import CouplingMeasurement
from fccee_tuning.corrections.corr_optics import PhaseOpticsMeasurement
from fccee_tuning.corrections.corr_tune import TuneMeasurement
from fccee_tuning.corrections.measurement import (
    Acquisition, DispersionMeasurement, MultiMomentumMeasurement)


def test_multi_momentum_ip_readings_are_shared_per_offset(monkeypatch):
    def state(dx):
        data = dict(name=np.array(['a', 'ip', 'b']), qx=2.5, qy=3.5,
                    mux=np.array([0., .5, 1.]), muy=np.array([0., .6, 1.5]),
                    dx=np.full(3, dx), dy=np.zeros(3), betx=np.ones(3), bety=np.ones(3),
                    alfx=np.zeros(3), alfy=np.zeros(3), x=np.zeros(3), y=np.zeros(3),
                    f1001=np.zeros(3, complex), f1010=np.zeros(3, complex), c_minus=.001)
        return xt.Table(data, col_names=[key for key, value in data.items() if np.ndim(value)])

    tables = {0.: state(1.), .003: state(2.)}
    reference = SimpleNamespace(twiss=tables[0.], bpm_indices=[0, 2], off_momentum_twiss={.003: tables[.003]})
    feedback = SimpleNamespace(knob_names=[], snapshot=lambda: None)
    measurement = MultiMomentumMeasurement(
        line=xt.Line(), reference=reference, feedback=feedback, offsets=(.003,), knobs=[])
    optics = measurement.optics_measurement
    calls = []

    def offset(data):
        calls.append(data['dx'][0])
        data['dx'] += .05
        data['dy'] += len(calls)*.001
        data['uncertainty']['dy'] = .001

    monkeypatch.setattr(optics.dispersion_measurement, '_apply_noise', offset)
    acquisition = measurement.scan(
        on_momentum_twiss=tables[0.], off_momentum_twiss=reference.off_momentum_twiss)
    assert acquisition.twiss is tables[0.]
    assert acquisition.off_momentum_acquisitions[.003].twiss is tables[.003]
    coupling = optics.coupling_measurement.read(acquisition.off_momentum_acquisitions[.003])
    assert calls == [2.]
    measured = measurement.read(acquisition)
    assert measured[.003]['dx', 'b'] == 2.05
    assert measured[.003]['dmux', 'b'] == 1.5
    assert measured[0.]['dy', 'ip'] == .002
    assert measured[.003].uncertainty['dy'] == .001
    np.testing.assert_array_equal(measured[.003].dy, coupling.dy)
    np.testing.assert_array_equal(measurement.read(acquisition)[0.].dy, .002)
    assert calls == [2., 1.]
    clean = measurement.scan(
        on_momentum_twiss=tables[0.], off_momentum_twiss=reference.off_momentum_twiss, ideal=True)
    ideal = measurement.read(clean)
    assert calls == [2., 1.]
    assert ideal[.003].uncertainty['dy'] == 0.
    np.testing.assert_array_equal(ideal[.003].dy, 0.)
    saved = measurement.read_reference()
    np.testing.assert_array_equal(saved[.003].dy, 0.)
    assert calls == [2., 1.]
    assert not hasattr(measurement, 'initial_reading')
    assert not hasattr(measurement, 'reference_reading')
    np.testing.assert_array_equal(tables[.003].dx, 2.)
    tables[.003].dx[:] = 42.
    np.testing.assert_array_equal(measured[.003].dx, 2.05)


def test_measurement_hooks_receive_a_table_and_metadata_stays_off_the_columns():
    # Both the source Twiss and the uncertainty dict have as many entries as rows.
    twiss = xt.Table(dict(name=np.array(['a', 'b']), dx=np.zeros(2), dy=np.zeros(2)))
    acquisition = Acquisition(twiss)

    class Instrument(DispersionMeasurement):
        def _apply_systematics(self, measured, twiss):
            measured.dx += .002

        def _apply_noise(self, measured):
            measured.dy += .003
            measured.uncertainty['dy'] = .001

        def _validate(self, measured):
            assert measured['dx', 'b'] == .002
            assert measured['dy', 'b'] == .003

    instrument = Instrument(None)
    assert isinstance(instrument._extract(acquisition), xt.Table)
    first = instrument.read(acquisition)
    second = instrument.read(acquisition)
    assert first.cols.names == ['name', 'dx', 'dy']
    assert first.uncertainty == dict(dx=0., dy=.001)
    assert first.twiss is twiss and first.acquisition is acquisition
    assert first is not second and first.dy is second.dy
    np.testing.assert_array_equal(twiss.dy, 0.)


def test_shared_readouts_are_lazy_and_sampled_once():
    twiss = xt.Table(dict(name=np.array(['a', 'b']), mux=np.array([0., .1]),
        muy=np.array([0., .2]), dx=np.zeros(2), dy=np.zeros(2),
        f1001=np.zeros(2, dtype=complex), f1010=np.zeros(2, dtype=complex),
        qx=.31, qy=.32, c_minus=.001),
        col_names=['name', 'mux', 'muy', 'dx', 'dy', 'f1001', 'f1010'])
    calls = []

    class OffsetTunes(TuneMeasurement):
        def _apply_systematics(self, data, twiss):
            data['qx'] += .01

        def _apply_noise(self, data):
            calls.append('tunes')
            data['qy'] += self.rng.normal(scale=.001)
            data['uncertainty']['qy'] = .001

    class OffsetDispersion(DispersionMeasurement):
        def _apply_systematics(self, data, twiss):
            calls.append('dispersion')
            data['dx'] += .002
            data['dy'] += .003

    class OffsetCoupling(CouplingMeasurement):
        def _apply_systematics(self, data, twiss):
            data['f1001'] += .01j
            data['c_minus'] += .002

    phase_rng = np.random.default_rng(12346)
    tunes = OffsetTunes(None, rng=np.random.default_rng(1))
    dispersion = OffsetDispersion(None)
    shared = dict(dispersion_measurement=dispersion, tune_measurement=tunes)
    coupling = OffsetCoupling(None, **shared)
    optics = PhaseOpticsMeasurement(None, twiss, observation_names=['a', 'b'],
        noise_std=1e-4, rng=phase_rng, **shared)
    phase_state = deepcopy(phase_rng.bit_generator.state)
    acquisition = Acquisition(twiss)
    measured_coupling = coupling.read(acquisition)
    assert phase_rng.bit_generator.state == phase_state
    assert calls == ['dispersion', 'tunes']
    measured_optics = optics.read(acquisition)
    assert measured_coupling.qx == measured_optics.qx == .32
    assert measured_coupling.qy == measured_optics.qy
    assert measured_optics.uncertainty['qy'] == .001
    np.testing.assert_array_equal(measured_optics.dx, [.002, .002])
    np.testing.assert_array_equal(measured_coupling.dy, [.003, .003])
    np.testing.assert_array_equal(measured_coupling.f1001, [.01j, .01j])
    assert measured_coupling.c_minus == .003

    phase_state = deepcopy(phase_rng.bit_generator.state)
    tune_state = deepcopy(tunes.rng.bit_generator.state)
    for _ in range(3):
        np.testing.assert_array_equal(optics.read(acquisition).dmux, measured_optics.dmux)
        assert coupling.read(acquisition).qy == measured_coupling.qy
    assert phase_rng.bit_generator.state == phase_state
    assert tunes.rng.bit_generator.state == tune_state
    assert calls == ['dispersion', 'tunes']

    ideal = Acquisition(twiss, ideal=True)
    ideal_optics, ideal_coupling = optics.read(ideal), coupling.read(ideal)
    assert ideal_optics.qx == twiss.qx and ideal_optics.qy == twiss.qy
    assert ideal_optics.noise_std == 0.
    assert ideal_coupling.c_minus == twiss.c_minus
    np.testing.assert_array_equal(ideal_coupling.f1001, twiss.f1001)
    np.testing.assert_array_equal(twiss.dx, [0., 0.])
    np.testing.assert_array_equal(twiss.dy, [0., 0.])
    assert phase_rng.bit_generator.state == phase_state
    assert tunes.rng.bit_generator.state == tune_state
    assert calls == ['dispersion', 'tunes']

    # A subsequent machine state cannot overwrite already retained arrays.
    twiss.dy[:] = 99.
    np.testing.assert_array_equal(coupling.read(acquisition).dy, [.003, .003])
    # Cached data must not keep a cycle containing the large source Twiss.
    acquisition_ref = weakref.ref(acquisition)
    del acquisition, measured_optics, measured_coupling
    assert acquisition_ref() is None


def test_goal_checks_use_retained_readings_instead_of_truth():
    from measurement_helpers import SyntheticMeasurement

    truth = SimpleNamespace(c_minus=0., tune_error=0., bx=np.zeros(2), by=np.zeros(2), kick=2e-6)
    calls = []
    def readout(twiss):
        calls.append('readout')
        return dict(c_minus=.004, tune_error=.01, bx=np.full(2, .001))
    measurement = SyntheticMeasurement(None, readout=readout)
    measured = measurement.from_twiss(truth)
    correction = CommissioningCorrection.__new__(CommissioningCorrection)
    correction.enabled = SimpleNamespace(coupling=True, optics=True, chromaticity=False)
    correction.coupling_correction = SimpleNamespace(measurement=measurement)
    correction.coupling_optimizer = SimpleNamespace(
        settings=SimpleNamespace(c_minus_tol=.003, dispersion_rms_tol=.003),
        goal=lambda m, *, metrics=None: abs(m.c_minus) < .003,
        compute_metrics=lambda m: dict(c_minus=m.c_minus, dy_rms=0., coupling_rms=np.zeros(2)))
    correction.optics_optimizer = SimpleNamespace(compute_metrics=lambda m: {}, goal=lambda m, *, metrics=None: True)
    correction.tune_correction = SimpleNamespace(measurement=measurement)
    correction.tune_optimizer = SimpleNamespace(goal=lambda m: abs(m.tune_error) < 1e-5)
    correction.orbit_correction = SimpleNamespace(measurement=measurement,
        optimizers=[SimpleNamespace(plane=p, monitor_indices=np.arange(2), knob_names=['kick']) for p in 'xy'],
        settings=SimpleNamespace(max_bpm_rms=100e-6, max_bpm_abs=.002))
    for _ in range(3):
        report = correction.check_goals(measured)
        assert not report['coupling_target_met']
        assert not report['tune_target_met']
        assert not report['orbit_ready']
        assert report['orbit']['x']['bpm_rms'] == .001
        assert report['orbit']['y']['kick_rms'] == 2e-6
        assert not report['on_momentum_ready']
    assert calls == ['readout']


def test_complex_rdt_noise_rms_cache_and_ideal_reference():
    size = 50000
    sigma = 1.25e-3
    twiss = xt.Table(dict(name=np.arange(size).astype(str), dx=np.zeros(size), dy=np.zeros(size),
        f1001=np.zeros(size, dtype=complex), f1010=np.zeros(size, dtype=complex),
        qx=.31, qy=.32, c_minus=.001), col_names=['name', 'dx', 'dy', 'f1001', 'f1010'])
    rng = np.random.default_rng(42)
    measurement = CouplingMeasurement(None, rdt_noise_std=sigma, rng=rng)
    initial_state = deepcopy(rng.bit_generator.state)
    ideal = measurement.from_twiss(twiss, ideal=True)
    assert rng.bit_generator.state == initial_state
    assert ideal.uncertainty['f1001'] == 0.
    acquisition = Acquisition(twiss)
    measured = measurement.read(acquisition)
    for name in ('f1001', 'f1010'):
        for part in ('real', 'imag'):
            view = measured[name + '.' + part]
            assert np.shares_memory(view, measured[name])
            np.testing.assert_array_equal(view, getattr(measured[name], part))
        error = measured[name] - twiss[name]
        np.testing.assert_allclose(np.sqrt(np.mean(abs(error)**2)), sigma, rtol=.01)
        np.testing.assert_allclose([error.real.std(), error.imag.std()], sigma/np.sqrt(2), rtol=.01)
        assert measured.uncertainty[name] == sigma
        np.testing.assert_array_equal(twiss[name], 0.)
    assert abs(np.corrcoef(measured.f1001.real, measured.f1010.real)[0, 1]) < .02
    assert measured.c_minus == twiss.c_minus
    np.testing.assert_array_equal(measured.dy, twiss.dy)
    state = deepcopy(rng.bit_generator.state)
    np.testing.assert_array_equal(measurement.read(acquisition).f1001, measured.f1001)
    assert rng.bit_generator.state == state
    next_measurement = measurement.from_twiss(twiss)
    assert not np.array_equal(next_measurement.f1001, measured.f1001)
