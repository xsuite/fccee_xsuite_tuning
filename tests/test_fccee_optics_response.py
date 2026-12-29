"""Optics-knob installation and the small ring used by phase-response tests."""
from pathlib import Path
import importlib

import numpy as np
import pytest
import xtrack as xt


@pytest.fixture
def optics_installer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module('fccee_tuning.corrections.corr_optics').install_optics_knobs


def test_install_optics_knobs_preserves_families_and_groups_repeated_elements(optics_installer):
    line = xt.Line(elements=dict(qf=xt.Quadrupole(length=.4),
                                 qd=xt.Quadrupole(length=.4, k1=-.5)),
                   element_names=['qf', 'qd', 'qf'])
    line['family'] = .5
    line.ref['qf'].k1 = line.ref['family']
    line['on_corr_optics'] = 0.
    knobs = optics_installer(line)
    assert knobs == ['dk1_corr_optimics_qf', 'dk1_corr_optimics_qd']
    assert line.metadata['correction_knobs']['optics']['quadrupoles'] == ['qf', 'qd']
    assert line['on_corr_optics'] == 1.
    assert all(line[knob] == 0. for knob in knobs)
    line[knobs[0]] = .03
    before = str(line.ref['qf'].k1.xdeps.expr)
    with pytest.raises(AssertionError, match='knobs already exist'):
        optics_installer(line)
    assert str(line.ref['qf'].k1.xdeps.expr) == before
    assert line[knobs[0]] == .03
    assert line.get('qf').k1 == pytest.approx(.53)
    line['family'] = .6
    assert line.get('qf').k1 == pytest.approx(.63)


@pytest.mark.parametrize('round_trip', [False, True])
def test_install_optics_knobs_rejects_reinstallation(optics_installer, tmp_path,
                                                         round_trip):
    line = xt.Line(elements=[xt.Quadrupole(length=.4, k1=.5)], element_names=['q'])
    optics_installer(line)
    line['on_corr_optics'] = 0.
    line['dk1_corr_optimics_q'] = .02
    if round_trip:
        path = tmp_path / 'line.json'
        line.to_json(path)
        line = xt.Line.from_json(path)
    before = str(line.ref['q'].k1.xdeps.expr)
    with pytest.raises(AssertionError, match='knobs already exist'):
        optics_installer(line)
    assert str(line.ref['q'].k1.xdeps.expr) == before
    assert line['on_corr_optics'] == 0.
    assert line['dk1_corr_optimics_q'] == .02
    line['on_corr_optics'] = .5
    assert line.get('q').k1 == pytest.approx(.51)


def test_install_optics_knobs_rejects_existing_knob_before_changes(optics_installer):
    line = xt.Line(elements=[xt.Quadrupole(length=.4, k1=.5),
                             xt.Quadrupole(length=.4, k1=-.5)],
                   element_names=['qf', 'qd'])
    line['family'] = -.5
    line['dk1_corr_optimics_qd'] = 2 * line.ref['family']
    with pytest.raises(AssertionError, match='knobs already exist'):
        optics_installer(line)
    assert 'dk1_corr_optimics_qf' not in line.vars
    assert 'on_corr_optics' not in line.vars
    assert 'correction_knobs' not in line.metadata
    line['family'] = -.6
    assert line['dk1_corr_optimics_qd'] == pytest.approx(-1.2)
    assert line['qf'].k1 == .5
    assert line['qd'].k1 == -.5


@pytest.fixture
def optics_problem(monkeypatch, temp_context_default_func):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('fccee_tuning.corrections.corr_optics')
    env = xt.Environment(particle_ref=xt.Particles(p0c=10e9))
    env['family'] = 0.001
    env['trim'] = 0.0
    env['unused'] = 0.0
    env['intermediate'] = 2 * env.ref['family']
    names = []
    for i in range(8):
        # Resolve the distributed knl perturbation assumed by the analytic model.
        env.new(f'qf{i}', xt.Quadrupole, length=0.4, num_multipole_kicks=32,
                k1='0.5 + intermediate + 0.1*trim', knl=[0., '0.3*trim'],
                knl_rel=[0., '0.2*trim'])
        env.new(f'qd{i}', xt.Quadrupole, length=0.4, num_multipole_kicks=32,
                k1='-0.5 - family', knl=[0., '-0.2*trim'])
        for kind in ('f', 'd'):
            env.new(f'drift{kind}{i}', xt.Drift, length=1.)
            env.new(f'bend{kind}{i}', xt.Bend, length=1., angle=0.02)
            names.extend([f'q{kind}{i}', f'drift{kind}{i}', f'bend{kind}{i}'])
    line = env.new_line(components=names)
    reference = line.twiss4d()

    return module, line, reference


def test_named_quadrupole_derivatives_match_existing_blocks(optics_problem):
    module, line, reference = optics_problem
    magnets = ['qf0', 'qd2']
    matrix, scales = module.normal_quadrupole_response(
        line, reference, magnets, ['qf1'], ['qd4'], ['qf3'])
    targets = [xt.Target('qy'), xt.Target('alfx', at='qd4'),
               xt.Target('dx', at='qf3'), xt.Target('bety', at='qf1')]
    selected, selected_scales = module.normal_quadrupole_response(
        line, reference, magnets, targets=targets)
    np.testing.assert_array_equal(selected, matrix[[6, 2, 4, 1]])
    np.testing.assert_array_equal(selected_scales, scales)
    with pytest.raises(ValueError, match='No analytical quadrupole response'):
        module.normal_quadrupole_response(line, reference, magnets, targets=[xt.Target('qs')])
