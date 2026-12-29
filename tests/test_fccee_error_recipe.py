"""Physical magnet grouping must not create opposing trims inside a sextupole."""

from pathlib import Path
import importlib

import numpy as np
import pytest
import xtrack as xt


@pytest.fixture
def recipe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module('fccee_tuning.machine.error_recipe')


def split_sextupole():
    elements = {
        'sfx1r.0': xt.Sextupole(length=.15, k2=.4),
        'sfx1r.1': xt.Sextupole(length=.15, k2=.4),
        'ocx.0': xt.Multipole(knl=[0, 0, 0, .02]),
        'decx.0': xt.Multipole(knl=[0, 0, 0, 0, .03]),
        'marker': xt.Marker(),
        'sfx1r.2': xt.Sextupole(length=.15, k2=.4),
        'sfx1r.3': xt.Sextupole(length=.15, k2=.4),
    }
    return xt.Line(elements=elements, element_names=list(elements))


def test_sextupole_halves_share_errors_across_thin_inserts(recipe, monkeypatch):
    line = split_sextupole()
    _, groups = recipe._inventory(line)
    assert [g['names'] for g in groups] == [
        ['sfx1r.0', 'sfx1r.1', 'sfx1r.2', 'sfx1r.3'], ['ocx.0'], ['decx.0']]
    assert groups[0]['end'] - groups[0]['s'] == pytest.approx(.6)
    assert groups[0]['centre'] == pytest.approx(.3)

    # This small line has no FCC-ee straight/arc boundary markers.
    def classify(tt, groups):
        for group in groups:
            group.update(category='straight_other', arc_index=0)
    monkeypatch.setattr(recipe, '_classify', classify)
    metadata = recipe.install_errors(line)
    assert metadata is line.metadata['tuning_errors']
    assert 'tuning_errors' not in line.env.metadata
    with pytest.raises(ValueError, match='Errors already installed'):
        recipe.install_errors(line)
    assert metadata['magnets']['sfx1r.0']['names'] == groups[0]['names']
    assert 'sfx1r.2' not in metadata['magnets']
    for key in recipe.AXES.values():
        values = [getattr(line[n], key) for n in groups[0]['names']]
        np.testing.assert_array_equal(values, np.repeat(values[0], 4))
    errors = [line[n].knl_rel[2] for n in groups[0]['names']]
    np.testing.assert_array_equal(errors, np.repeat(errors[0], 4))
    assert errors[0] != 0.
    assert line['ocx.0'].main_order == 3
    assert line['decx.0'].main_order == 4
    line['on_errors'] = 0.
    for name in groups[0]['names']:
        assert line[name].shift_y == 0.
        assert line[name].knl_rel[2] == 0.


def test_bpm_alignment_uses_line_metadata_after_reload(recipe, tmp_path):
    env = xt.Environment()
    env.new('bpm_q', xt.Marker)
    env.new_line(name='ring', components=['bpm_q'])
    line = env.ring
    line['bpm_dx'] = 1e-5
    line.metadata['tuning_errors'] = dict(
        bpm_alignment_variables={'bpm_q': {'shift_x': 'bpm_dx'}})
    env.to_json(tmp_path / 'environment.json')
    loaded = xt.load(tmp_path / 'environment.json').ring
    assert 'tuning_errors' not in loaded.env.metadata
    variable = loaded.metadata['tuning_errors']['bpm_alignment_variables']['bpm_q']['shift_x']
    assert loaded[variable] == 1e-5
    loaded['bpm_dx'] = 2e-5
    assert loaded[variable] == 2e-5


@pytest.mark.parametrize('suffix', ['.p', '.e'])
def test_beam_suffix_preserves_split_magnet_grouping(recipe, suffix):
    original = split_sextupole()
    elements = {name + suffix: original[name].copy() for name in original.element_names}
    line = xt.Line(elements=elements, element_names=list(elements))
    _, groups = recipe._inventory(line)
    assert groups[0]['names'] == [f'sfx1r.{i}{suffix}' for i in range(4)]
    assert groups[0]['end'] - groups[0]['s'] == pytest.approx(.6)


def test_thick_octupoles_receive_alignment_and_relative_field_errors(recipe, monkeypatch):
    line = xt.Line(elements={'oc1mr.0.p': xt.Octupole(length=.39, k3=2.)})
    def classify(tt, groups):
        for group in groups:
            group.update(category='arc_other', arc_index=0)
    monkeypatch.setattr(recipe, '_classify', classify)
    metadata = recipe.install_errors(line)
    assert metadata['magnets']['oc1mr.0.p']['names'] == ['oc1mr.0.p']
    assert line['oc1mr.0.p'].shift_x != 0.
    assert line['oc1mr.0.p'].knl_rel[3] != 0.
    line['on_errors'] = 0.
    assert line['oc1mr.0.p'].shift_x == 0.
    assert line['oc1mr.0.p'].knl_rel[3] == 0.


@pytest.mark.parametrize('suffix', ['', '.p', '.e'])
def test_beam_suffixed_boundaries_classify_experimental_straight(recipe, suffix):
    from types import SimpleNamespace

    positions = {'ipa': 100.}
    for i, ip in enumerate(('ipa', 'ipb', 'ipd', 'ipf', 'ipg', 'iph', 'ipj', 'ipl')):
        positions[f'end_ds_start_straight_{ip}{suffix}'] = 1000. * i
        positions[f'end_straight_start_ds_{ip}{suffix}'] = 1000. * i + 200.
    positions['_end_point'] = 8000.
    table = SimpleNamespace(name=list(positions), s=list(positions.values()))
    groups = [dict(names=[name + suffix], order=order, s=s-1., end=s+1., centre=s)
              for name, order, s in [('qd0.0', 1, 90.), ('qf2.0', 1, 70.),
                                     ('scrabl.0', 2, 50.), ('qf9.0', 1, 30.),
                                     ('qf2a.0', 1, 300.), ('ssxt.0', 2, 400.)]]
    recipe._classify(table, groups)
    assert [g['category'] for g in groups] == [
        'ip_to_fd', 'fd_to_cs', 'fd_to_cs', 'straight_other', 'arc_quad', 'arc_other']


@pytest.mark.parametrize('barrier', ['gap', 'magnet', 'family', 'strength'])
def test_distinct_magnets_are_not_merged(recipe, barrier):
    elements = {'sd.0': xt.Sextupole(length=.3, k2=-.4),
                'oc.0': xt.Multipole(knl=[0, 0, 0, 1.])}
    if barrier == 'gap':
        elements['gap'] = xt.Drift(length=.01)
    elif barrier == 'magnet':
        elements['q.0'] = xt.Quadrupole(length=.1, k1=.2)
    name = 'other.0' if barrier == 'family' else 'sd.1'
    elements[name] = xt.Sextupole(length=.3, k2=-.5 if barrier == 'strength' else -.4)
    line = xt.Line(elements=elements, element_names=list(elements))
    _, groups = recipe._inventory(line)
    sextupoles = [g['names'] for g in groups if g['kind'] == 'Sextupole']
    assert sextupoles == [['sd.0'], [name]]


def test_aperture_parity_and_b4_switches(recipe, monkeypatch, tmp_path):
    # Exercise the real eight-arc classifier and the installed field expressions.
    def ring():
        elements = {}
        for i, ip in enumerate(('ipa', 'ipb', 'ipd', 'ipf', 'ipg', 'iph', 'ipj', 'ipl')):
            elements[f'end_ds_start_straight_{ip}'] = xt.Marker()
            elements[f'straight{i}'] = xt.Drift(length=1.)
            elements[f'end_straight_start_ds_{ip}'] = xt.Marker()
            elements[f'bend{i}'] = xt.Bend(length=1., k0=.01, angle=.01)
            elements[f'quad{i}'] = xt.Quadrupole(length=1., k1=.2)
        return xt.Line(elements=elements, element_names=list(elements))

    # Probe normally zero/absent systematic terms as well as the real b4 recipe.
    monkeypatch.setattr(recipe, 'ARC_DIPOLE', {
        **recipe.ARC_DIPOLE, 'b2': dict(systematic=.3, random_sigma=5)})
    monkeypatch.setattr(recipe, 'ARC_QUAD', {
        'b2': dict(systematic=.2, random_sigma=10),
        'a2': dict(systematic=.3, random_sigma=12),
        'b3': dict(systematic=.4, random_sigma=1),
        'a3': dict(systematic=.5, random_sigma=1),
        'b4': dict(systematic=.6, random_sigma=1),
        'a4': dict(systematic=.7, random_sigma=1),
    })
    line = ring()
    metadata = recipe.install_errors(line)
    assert line['on_error_field_k3'] == 1.
    line['on_error_random'] = 0.
    for i in range(8):
        for prefix, table, flipped, order in (
                ('bend', recipe.ARC_DIPOLE, {'b2', 'a3', 'b4'}, 0),
                ('quad', recipe.ARC_QUAD, {'a2', 'b3', 'a4'}, 1)):
            name = f'{prefix}{i}'
            record = metadata['magnets'][name]
            assert record['arc_index'] == i
            for harmonic, settings in table.items():
                mean = settings['systematic'] * ((-1)**i if harmonic in flipped else 1)
                assert record['field_units'][harmonic][0] == mean
                n = int(harmonic[1:]) - 1
                values = line[name].ksl_rel if harmonic[0] == 'a' else line[name].knl_rel
                assert values[n] == pytest.approx(recipe.relative_coefficient(mean, n, order))
        assert np.sign(line[f'bend{i}'].knl_rel[3]) == (-1)**i

    # Removing the aperture alternation must not alter any random draw.
    classify = recipe._classify
    def same_aperture(tt, groups):
        classify(tt, groups)
        for group in groups:
            group['arc_index'] = 0
    monkeypatch.setattr(recipe, '_classify', same_aperture)
    reference = ring()
    reference_metadata = recipe.install_errors(reference)
    for name, record in metadata['magnets'].items():
        for harmonic, (_, sample) in record['field_units'].items():
            assert sample == reference_metadata['magnets'][name]['field_units'][harmonic][1]

    # The saved machine retains b4, its provenance, and reversible error switches.
    path = tmp_path / 'errors.json'
    line.to_json(path)
    loaded = xt.load(path)
    assert loaded.metadata['tuning_errors']['systematic_sign_convention'] == 'aperture_parity_v1'
    assert loaded['on_error_field_k3'] == 1.
    assert loaded['bend0'].knl_rel[3] != 0.
    a4 = loaded['bend0'].ksl_rel[3]
    loaded['on_error_field_k3'] = 0.
    assert loaded['bend0'].knl_rel[3] == loaded['bend1'].knl_rel[3] == 0.
    assert loaded['bend0'].ksl_rel[3] == a4
    loaded['on_error_field_k3'] = 1.
    assert loaded['bend0'].knl_rel[3] == -loaded['bend1'].knl_rel[3]
