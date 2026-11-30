"""Feed-down normalization/roll against tracking, knob closure and rollback."""
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt
import xdeps as xd

import corr_chromatic_coupling as module


def test_direct_momentum_derivative_complex_components_and_step_convergence():
    calls = []
    slope = np.array([[2.+3j], [-1.+4j]])
    cubic = np.array([[5.-2j], [3.+1j]])
    class Line:
        def twiss(self, **kwargs):
            calls.append(kwargs)
            delta = kwargs['delta0']
            values = 7. + slope*delta + 9.*delta**2 + cubic*delta**3
            return {(f, 'septum'): values[i, 0]
                    for i, f in enumerate(('f1001', 'f1010'))}
    tw = SimpleNamespace(particle_on_co=object())
    for h in (.01, .005):
        result = module.momentum_derivative_rdts(Line(), tw, ['septum'], delta_step=h)
        np.testing.assert_allclose(result, slope + cubic*h**2, atol=1e-12)
    assert all(c['chrom'] is False and c['method'] == '4d'
               and c['co_guess'] is tw.particle_on_co for c in calls)


def test_direct_response_recovers_four_targets_and_restores_controls(monkeypatch):
    class Line(dict):
        def set(self, values):
            self.update(values)
    names = [f'k{i}' for i in range(8)]
    line = Line({k: .01*i for i, k in enumerate(names)})
    line.metadata = dict(correction_knobs=dict(chromatic_coupling=dict(
        kind='eight_arc_circuits', knobs=names, magnet_groups=[[k] for k in names])))
    baseline = dict(line)
    response = np.random.default_rng(19).normal(size=(4, 8))
    def measure(line, *args, **kwargs):
        v = response @ np.array([line[k] for k in names])
        return np.array([[v[0]+1j*v[1]], [v[2]+1j*v[3]]])
    monkeypatch.setattr(module, 'momentum_derivative_rdts', measure)
    knobs = module.DirectArcChromaticCouplingKnobs(line, None, targets='both',
                                                 log=lambda *a: None)
    np.testing.assert_allclose(knobs.response, response, atol=1e-11)
    np.testing.assert_allclose(knobs.response @ knobs.matrix, np.eye(4), atol=1e-12)
    assert line == baseline
    single = module.DirectArcChromaticCouplingKnobs(line, None, log=lambda *a: None)
    np.testing.assert_allclose(response[:2] @ single.matrix[:, :2], np.eye(2), atol=1e-12)
    np.testing.assert_array_equal(single.matrix[:, 2:], 0.)
    np.testing.assert_allclose(single.matrix[:, :2], np.linalg.pinv(response[:2]), atol=1e-12)
    assert line == baseline
    def failed(*args, **kwargs):
        raise ValueError('off-momentum failure')
    knobs.measure = failed
    with pytest.raises(ValueError, match='off-momentum failure'):
        knobs.build_response(line, None, 1e-4, lambda *a: None)
    assert line == baseline


def test_arc_circuits_preserve_layout_and_solve_global_targets(tmp_path):
    elements = {'septum': xt.Marker(), 'drift': xt.Drift(length=20.)}
    names, records = ['septum'], {}
    for j in range(16):
        name = f'qf3a.{j}'
        elements[name] = xt.Quadrupole(length=1., k1=.1)
        names.extend(['drift', name])
        records[name] = dict(names=[name], arc_index=j//2)
    line = xt.Line(elements=elements, element_names=names)
    line.metadata.update(correction_knobs={}, tuning_errors=dict(magnets=records))
    old = line.get_table()
    circuits = module.install_arc_skew_sextupoles(line)
    table = line.get_table()
    assert table.s[-1] == old.s[-1]
    for name in records:
        assert table['s', name] == old['s', name]
        assert table['s', 'cs_'+name] == old['s', name]
        assert line[name].k1 == .1
    assert [len(g) for g in circuits['magnet_groups']] == [2]*8
    line[circuits['knobs'][3]] = .2
    assert all(line[n].ksl[2] == (.2 if arc == 3 else 0.)
               for arc, group in enumerate(circuits['magnet_groups']) for n in group)
    line.to_json(tmp_path/'line.json')
    line = xt.load(tmp_path/'line.json')
    assert module.install_arc_skew_sextupoles(line) == circuits
    line.set(dict.fromkeys(circuits['knobs'], 0.))
    n = len(table.name)
    data = dict(name=table.name, s=table.s, betx=np.full(n, 8.), bety=np.full(n, 12.),
                mux=3.21*table.s/table.s[-1], muy=2.32*table.s/table.s[-1],
                x=np.zeros(n), y=np.zeros(n), dx=np.full(n, .2), dy=np.zeros(n))
    tw = xd.Table(dict(data, qx=3.21, qy=2.32), col_names=list(data), sep_count='::::')
    knobs = module.ArcChromaticCouplingKnobs(line, tw)
    requested = np.array([.02, .01, .03, -.02])
    line.set(dict(zip(knobs.knobs, knobs.matrix @ requested)))
    actual = module.chromatic_rdts(line, tw, ['septum'])
    np.testing.assert_allclose(module.real_vector(actual), requested, atol=1e-12)


def test_arc_installer_refuses_local_ir_input():
    line = xt.Line(elements={'septum': xt.Marker()})
    line.metadata['correction_knobs'] = {'chromatic_coupling': {'knobs': ['local']}}
    with pytest.raises(ValueError, match='original polished machine'):
        module.install_arc_skew_sextupoles(line)


@pytest.mark.parametrize('theta', [0., .17])
def test_dispersive_source_matches_tracked_skew_gradient(theta):
    knl = np.array([0., 0., 2., -5., 3., 0.])
    ksl = np.array([0., 0., .4, 1.2, -.8, 0.])
    z = .02 + .01j
    dispersion = .3 + .07j
    element = xt.Multipole(knl=knl, ksl=ksl, rot_s_rad=theta,
                           shift_x=.003, shift_y=-.004)
    # Vary the dispersive position with a dummy momentum parameter, retaining
    # actual delta=0: isolate precisely the source term, without rigidity.
    eps, probe = 1e-5, 1e-5
    values = []
    for delta in [-eps, eps]:
        position = z + dispersion * delta
        p = xt.Particles(p0c=1e9, x=position.real + .003 + np.array([-probe, probe]),
                         y=position.imag - .004)
        element.track(p)
        values.append((p.py[1] - p.py[0]) / (2 * probe))
    measured = (values[1] - values[0]) / (2 * eps)
    expected = module.feeddown_source(knl[:, None], ksl[:, None], theta,
                                     np.array([z]), np.array([dispersion]))[0]
    assert measured == pytest.approx(expected, rel=2e-6, abs=1e-9)


def test_closed_knob_spans_targets_and_closes_downstream():
    rng = np.random.default_rng(11)
    target, lock = rng.normal(size=(2, 4, 20))
    knob = module.closed_knob(target, lock)
    np.testing.assert_allclose(target @ knob, np.eye(4), atol=1e-13)
    np.testing.assert_allclose(lock @ knob, 0., atol=1e-13)
    with pytest.raises(ValueError, match='cannot span'):
        module.closed_knob(lock, lock)


def test_install_preserves_existing_fields_and_roundtrip(tmp_path):
    line = xt.Line(elements={'s0': xt.Sextupole(length=1.), 's1': xt.Sextupole(length=3.)})
    line.metadata['correction_knobs'] = {}
    line['old'] = .7
    line.ref['s0'].ksl[2] = line.ref['old']
    knobs = module.ChromaticCouplingKnobs.__new__(module.ChromaticCouplingKnobs)
    knobs.groups, knobs.knobs = [['s0', 's1']], ['trim']
    knobs.ip_names, knobs.window, knobs.layout = ['ip'], 2000., []
    knobs.install(line)
    line['trim'] = .4
    assert line['s0'].ksl[2] == pytest.approx(.8)
    assert line['s1'].ksl[2] == pytest.approx(.3)
    path = tmp_path / 'line.json'
    line.to_json(path)
    line = xt.load(path)
    knobs.install(line)  # Idempotent; does not add the expression again.
    line['old'] = .9
    assert line['s0'].ksl[2] == pytest.approx(1.)


def test_local_knob_closes_across_ring_seam_and_matches_source_calculation():
    elements = {'ip': xt.Marker(), 'drift': xt.Drift(length=24.)}
    names, groups = ['ip'], []
    for j in range(80):
        name = f's{j}'
        elements[name] = xt.Sextupole(length=1., k2=.2)
        names.extend(['drift', name])
        groups.append([name])
    line = xt.Line(elements=elements, element_names=names)
    line.metadata['correction_knobs'] = {'coupling': {'magnet_groups': groups}}
    table = line.get_table()
    n = len(table.name)
    data = dict(name=table.name, s=table.s, betx=np.full(n, 8.), bety=np.full(n, 12.),
                mux=3.21*table.s/table.s[-1], muy=2.32*table.s/table.s[-1],
                x=np.zeros(n), y=np.zeros(n), dx=np.full(n, .2), dy=np.zeros(n))
    tw = xd.Table(dict(data, qx=3.21, qy=2.32), col_names=list(data), sep_count='::::')
    knobs = module.ChromaticCouplingKnobs(line, tw, ['ip'], window=500.)
    assert knobs.layout[0]['magnets'] == 40
    # The downstream closure follows s19, not the last table-index actuator s79.
    assert knobs.layout[0]['lock'] == table.name[41]
    knobs.install(line)
    requested = np.array([.02, .01, .03, -.02])
    line.set(dict(zip(knobs.knobs, knobs.matrix @ requested)))
    observed = module.chromatic_rdts(line, tw, ['ip', knobs.layout[0]['lock']])
    np.testing.assert_allclose(module.real_vector(observed[:, :1]), requested, atol=1e-12)
    np.testing.assert_allclose(observed[:, 1], 0., atol=1e-12)


@pytest.fixture
def machine(monkeypatch):
    class Line(dict):
        def set(self, values):
            self.update(values)
        def get(self, names):
            return [self[n] for n in names]
    line = Line(skew=0., orbit=0., quad=0.)
    c = SimpleNamespace(line=line, control_names=['orbit', 'quad'],
        correction_knobs=['orbit', 'quad'], correction_errors=(ValueError,),
        last_accepted_twiss=SimpleNamespace(c_minus=1e-4, particle_on_co=None, ready=True))
    c.commissioning_readiness = SimpleNamespace(goals=lambda c, t: {'ready': t.ready})
    c.snapshot = lambda: SimpleNamespace(knob_values=dict(line), last_accepted_twiss=c.last_accepted_twiss)
    def restore(s):
        line.set(s.knob_values)
        c.last_accepted_twiss = s.last_accepted_twiss
    c.restore = restore
    c.twiss = lambda **kwargs: SimpleNamespace(c_minus=1e-4, particle_on_co=None, ready=True)
    knobs = SimpleNamespace(knobs=['skew'], ip_names=['ip'], matrix=np.array([[1., 0., 0., 0.]]), layout=[])
    monkeypatch.setattr(module, 'chromatic_rdts',
                        lambda line, tw, ips: np.array([[1. + line['skew'] + line['orbit']], [0.]]))
    return c, knobs


def test_refined_objective_not_raw_and_rollback_between_trials(machine):
    c, knobs = machine
    def refine(c, event):
        assert c.line['orbit'] == c.line['quad'] == 0.
        c.line['quad'] = 4.
        c.line['orbit'] = 2. if c.line['skew'] == -1. else .1
        return True
    assert not module.correct_chromatic_coupling(c, knobs, refine, max_iterations=1, log=lambda *a: None)
    assert c.line['skew'] == -.5
    assert c.line['orbit'] == .1
    assert c.chromatic_coupling_report['after_peak'] == pytest.approx(.6)


def test_default_goal_is_point_zero_five_on_each_complex_magnitude(machine, monkeypatch):
    c, knobs = machine
    monkeypatch.setattr(module, 'chromatic_rdts',
                        lambda *args: np.array([[.04j], [.04]]))
    def unexpected(*args):
        pytest.fail('Each complex magnitude already passes the 0.05 target')
    assert module.correct_chromatic_coupling(c, knobs, unexpected, log=lambda *a: None)
    assert c.chromatic_coupling_report['tolerance'] == .05
    assert c.chromatic_coupling_report['trials'] == []


def test_direct_observable_is_used_after_refinement(machine):
    c, knobs = machine
    knobs.observable = 'off_momentum_twiss_derivative'
    knobs.measure = lambda line, tw: np.array([[2.+line['skew']], [0.]])
    assert module.correct_chromatic_coupling(c, knobs, lambda *args: True,
                                             log=lambda *args: None)
    assert c.line['skew'] == -2.
    assert c.chromatic_coupling_report['observable'] == knobs.observable
    assert c.chromatic_coupling_report['after_peak'] == 0.


def test_single_target_ignores_sum_derivative_but_reports_it(machine):
    c, knobs = machine
    knobs.target_indices, knobs.target_names = [0], ['f1001']
    knobs.measure = lambda line, tw: np.array([[2.+line['skew']], [100.+3j]])
    assert module.correct_chromatic_coupling(c, knobs, lambda *args: True,
                                             log=lambda *args: None)
    report = c.chromatic_coupling_report
    assert report['targets'] == ['f1001']
    assert report['after_peak'] == 0.
    assert report['after_real'] == [[0.], [100.]]
    assert report['trials'][0]['trials'][0]['refined_magnitudes'][1][0] > 100.


@pytest.mark.parametrize('mode', ['readiness', 'coupling', 'exception', 'interrupt'])
def test_rejected_trials_restore_input(machine, mode):
    c, knobs = machine
    initial = c.last_accepted_twiss
    def refine(c, event):
        c.line['quad'] = 5.
        if mode == 'exception':
            raise ValueError('unstable')
        if mode == 'interrupt':
            raise KeyboardInterrupt()
        c.last_accepted_twiss.ready = mode != 'readiness'
        c.last_accepted_twiss.c_minus = .001 if mode == 'coupling' else 1e-4
        return True
    if mode == 'interrupt':
        with pytest.raises(KeyboardInterrupt):
            module.correct_chromatic_coupling(c, knobs, refine, min_step=1., log=lambda *a: None)
    else:
        module.correct_chromatic_coupling(c, knobs, refine, min_step=1., log=lambda *a: None)
    assert c.line == dict(skew=0., orbit=0., quad=0.)
    assert c.last_accepted_twiss is initial
