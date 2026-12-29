from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt

from fccee_tuning.machine.machine_preparation import (
    apply_fixed_taper, configure_radiating_line, load_correction_line, nominal_reference,
    prepare_fixed_taper)
from fccee_tuning.machine.optics import correction_twiss
from fccee_tuning.responses.response_cache import GLOBAL_RESPONSES


def test_taper_transfers_by_name_and_survives_reload(tmp_path, monkeypatch):
    grid = tmp_path/GLOBAL_RESPONSES
    grid.mkdir()
    line = xt.Line(elements={'q1': xt.Quadrupole(length=1.), 'q2': xt.Quadrupole(length=2.),
                             'rf': xt.Cavity(frequency=400e6, voltage=1e6)})
    line.particle_ref = xt.Particles(p0c=1e9)
    other = line.copy()
    other.cycle(name_first_element='q2', inplace=True)
    calls = []
    def compensate(machine):
        calls.append(machine)
        machine['q1'].delta_taper = .002
        machine['q2'].delta_taper = -.001
        machine['rf'].phase_taper = .123
    monkeypatch.setattr(xt.Line, 'compensate_radiation_energy_loss', compensate)
    prepare_fixed_taper(line, grid, 'lattice')
    with pytest.raises(ValueError, match='incompatible'):
        apply_fixed_taper(other, grid, 'wrong')
    apply_fixed_taper(other, grid, 'lattice')
    path = tmp_path/'global.json'
    other.to_json(path)
    with pytest.raises(ValueError, match='Checkpoint starts at q2, expected rf'):
        load_correction_line(path, tmp_path, start='rf')
    restored = load_correction_line(path, tmp_path, start='q2')
    assert restored.element_names == other.element_names
    configure_radiating_line(restored, start='q1')
    assert calls == [line]
    assert restored._radiation_model == 'mean'
    assert not restored.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK
    np.testing.assert_allclose([restored['q1'].delta_taper, restored['q2'].delta_taper,
                                restored['rf'].phase_taper], [.002, -.001, .123])
    (grid/'taper.json').write_text('{}')
    with pytest.raises(ValueError, match='same fixed taper'):
        load_correction_line(path, tmp_path, start='rf')


def test_nominal_reference_uses_one_synchronous_twiss_for_all_stages():
    class Line(dict):
        _radiation_model = 'mean'
        metadata = dict(correction_knobs=dict(switches=dict(errors='errors', nonlinear='nonlinear')))
        set = dict.update

        def twiss(self, **kwargs):
            assert self == dict(errors=0., nonlinear=1.)
            calls.append(kwargs)
            return reference

    line = Line(errors=.75, nonlinear=1.)
    calls, reference = [], object()
    with nominal_reference(line, delta_chrom=3e-4) as twiss:
        assert twiss is reference
        assert line['errors'] == 0.
    assert line['errors'] == .75
    options, = calls
    assert options['method'] == '6d' and options['radiation_method'] == 'kick_as_co'
    assert options['chrom'] and options['delta_chrom'] == 3e-4


def test_periodic_orbit_and_optics_share_nominal_local_momentum():
    line = SimpleNamespace(_radiation_model='mean', twiss=lambda **kw: kw)
    ref = SimpleNamespace(delta=[.0017])
    guess = object()
    for only_orbit in (True, False):
        result = correction_twiss(line, reference_twiss=ref, chrom=False, only_orbit=only_orbit,
                                  co_guess=guess)
        assert result['method'] == '5d'
        assert result['radiation_method'] == 'kick_as_co'
        assert result['delta0'] == .0017
        assert result['co_guess'] is guess
        assert 'zeta0' not in result
        assert not result.get('coupling_edw_teng')
