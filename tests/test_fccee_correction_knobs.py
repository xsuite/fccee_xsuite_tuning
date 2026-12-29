"""Nominal optics loading must preserve family trims and their dependants."""

import importlib
import json
from pathlib import Path

import pytest
import numpy as np
import xtrack as xt


@pytest.mark.parametrize('has_expression', [False, True])
def test_family_knob_survives_optics_load_and_reload(monkeypatch, tmp_path, has_expression):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    install = importlib.import_module('fccee_tuning.machine.correction_knobs').install_correction_knob
    env = xt.Environment()
    env['base'] = .5
    env['kq.p'] = env.ref['base'] if has_expression else .5
    env['derived'] = 2 * env.ref['kq.p'] + .1
    env.new('q', xt.Quadrupole, length=.4, k1='kq.p')
    env.new('q_derived', xt.Quadrupole, length=.4, k1='derived')
    env.new_line(name='ring', components=['q', 'q_derived'])
    env['on_corr'] = 1.
    env['dkq'] = 0.

    install(env, 'kq.p', env.ref['on_corr'] * env.ref['dkq'])
    assert env['dkq'] == 0.
    assert env['q'].k1 == .5
    env['dkq'] = .03
    env['base'] = .6
    nominal = .6 if has_expression else .5
    assert env['kq.p'] == nominal
    assert env['q'].k1 == pytest.approx(nominal + .03)
    assert env['q_derived'].k1 == pytest.approx(2 * (nominal + .03) + .1)

    # Another correction shares the total and leaves the first trim intact.
    env['on_second'] = 1.
    env['dkq_second'] = -.01
    install(env, 'kq.p', env.ref['on_second'] * env.ref['dkq_second'])
    assert env['dkq'] == .03
    assert env['dkq_second'] == -.01

    optics_file = tmp_path / 'strengths.json'
    for nominal in (.7, .4, .7):
        optics_file.write_text(json.dumps({'kq.p': nominal}))
        env.vars.load(optics_file)
        assert env['kq.p'] == nominal
        assert env['dkq'] == .03
        assert env['dkq_second'] == -.01
        assert env['q'].k1 == pytest.approx(nominal + .02)
        assert env['q_derived'].k1 == pytest.approx(2 * (nominal + .02) + .1)

    env.to_json(tmp_path / 'machine.json')
    env = xt.load(tmp_path / 'machine.json')
    env.vars.load(optics_file)
    env['dkq'] = .05
    assert env['q'].k1 == pytest.approx(.74)
    assert env['q_derived'].k1 == pytest.approx(1.58)
    env['on_corr'] = env['on_second'] = 0.
    assert env['q'].k1 == .7
    assert env['q_derived'].k1 == pytest.approx(1.5)

    install(env, 'kq.p', .01)
    assert env['q'].k1 == pytest.approx(.71)
    assert env['q_derived'].k1 == pytest.approx(1.52)
@pytest.mark.parametrize('fraction', [0., .35, 1.])
def test_nonlinear_switch_scales_main_fields_and_relative_errors_once(fraction):
    from fccee_tuning.machine.correction_knobs import install_nonlinear_switch

    line = xt.Line(elements=dict(
        q=xt.Quadrupole(length=.4, k1=.2, knl=[0., 0., .01], knl_rel=[0.]*4, ksl_rel=[0.]*4),
        s=xt.Sextupole(length=.3, k2=.4, knl_rel=[0.]*4, ksl_rel=[0.]*4),
        o=xt.Octupole(length=.2, k3=.5, knl_rel=[0.]*4, ksl_rel=[0.]*4)))
    line['relative_error'] = .03
    for name in line.element_names:
        line.ref[name].knl_rel[3] = line.ref['relative_error']
        line.ref[name].ksl_rel[3] = 2 * line.ref['relative_error']
    original = {name: np.array(line[name].get_total_knl_ksl()) for name in line.element_names}
    install_nonlinear_switch(line)
    line['on_nonlinear'] = fraction
    for name in line.element_names:
        fields = np.array(line[name].get_total_knl_ksl())
        np.testing.assert_allclose(fields[:, :2], original[name][:, :2])
        np.testing.assert_allclose(fields[:, 2:], fraction * original[name][:, 2:])
    assert line.metadata['correction_knobs']['switches']['nonlinear'] == 'on_nonlinear'
