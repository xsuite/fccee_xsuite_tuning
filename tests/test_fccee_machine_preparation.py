"""Compare the nominal and commissioning paths on a small split magnet."""

import numpy as np
import pytest
import xtrack as xt

from fccee_tuning.corrections import corr_orbit
from fccee_tuning.machine import error_recipe
from fccee_tuning.machine import machine_preparation as preparation


@pytest.fixture
def lattice(tmp_path, monkeypatch):
    env = xt.Environment()
    for family in ['kqf2.p', 'kqd1.p', 'ksf1.p', 'ksf2.p', 'ksd1.p', 'ksd2.p']:
        env[family] = .5
    env.new('hcor_q', xt.Multipole, knl=[0.])
    env.new('vcor_q', xt.Multipole, ksl=[0.])
    env.new('q', xt.Quadrupole, length=.5, k1='kqf2.p')
    env.new('bpm_q', xt.Marker)
    env.new('sf.0', xt.Sextupole, length=.2, k2='ksf1.p')
    env.new('oc.0', xt.Multipole, knl=[0., 0., 0., 0.])
    env.new('sf.1', xt.Sextupole, length=.3, k2='ksf1.p')
    env.new('septum.p', xt.Marker)
    env.new_line(name='z_p', components=[
        'hcor_q', 'vcor_q', 'q', 'bpm_q', 'sf.0', 'oc.0', 'sf.1', 'septum.p'])
    path = tmp_path / 'lattice.json'
    env.to_json(path)

    # This short line has no FCC-ee arc boundary markers.
    def classify(table, groups):
        for group in groups:
            group.update(category='straight_other', arc_index=0)
    monkeypatch.setattr(error_recipe, '_classify', classify)
    return path


def test_nominal_preparation_never_installs_errors(lattice, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('A nominal machine must never install an error realization')
    monkeypatch.setattr(preparation, 'install_errors', forbidden)
    line = preparation.prepare_nominal_machine(lattice)
    assert line.element_names[0] == 'septum.p'
    assert 'tuning_errors' not in line.metadata
    assert 'on_errors' not in line.vars
    assert 'errors' not in line.metadata['correction_knobs']['switches']
    assert line['oc.0'].main_order == 3
    assert line.metadata['correction_knobs']['coupling']['magnet_groups'] == [['sf.0', 'sf.1']]
    measurement = corr_orbit.OrbitMeasurement(line)
    assert measurement.bpm_names == ['bpm_q']
    tw = xt.Table(dict(name=np.array(['bpm_q']), x=np.array([.001]), y=np.array([-.002])))
    reading = measurement.from_twiss(tw)
    np.testing.assert_array_equal(reading.bx, tw.x)
    np.testing.assert_array_equal(reading.by, tw.y)


def test_seeded_and_nominal_circuits_match(lattice):
    nominal = preparation.prepare_nominal_machine(lattice)
    seeded = preparation.prepare_machine(lattice, seed=132504)
    assert seeded.metadata['tuning_errors']['seed'] == 132504
    assert seeded['on_errors'] == 1.
    assert seeded.metadata['correction_knobs']['switches']['errors'] == 'on_errors'
    assert list(seeded.element_names) == list(nominal.element_names)
    for family in ['orbit', 'optics', 'coupling', 'tunes', 'chromaticity']:
        assert seeded.metadata['correction_knobs'][family] == nominal.metadata['correction_knobs'][family]
    for line in [nominal, seeded]:
        line['dk1sl_coupling_sf.0'] = .01
        assert line['sf.0'].ksl[1] == pytest.approx(.004)
        assert line['sf.1'].ksl[1] == pytest.approx(.006)


def test_nominal_preparation_rejects_installed_errors(lattice, tmp_path):
    line = preparation.load_machine(lattice)
    error_recipe.install_errors(line, seed=123)
    line['on_errors'] = 0.
    path = tmp_path / 'errors_off.json'
    line.env.to_json(path)
    with pytest.raises(ValueError, match='without installed errors'):
        preparation.prepare_nominal_machine(path)
