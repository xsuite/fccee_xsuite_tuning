"""Retired responses must release their arrays without losing accepted state."""
import gc
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import xdeps as xd
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction_workflow import FCCeeCorrection
from corr_orbit import RegularizedOrbitCorrection


def make_optimizer():
    line = xt.Line(elements={'bpm': xt.Marker()})
    line['trim'] = .2
    tw = xd.Table(dict(name=np.array(['bpm']), x=np.array([.2]),
                       particle_on_co=object(), completed_init='periodic', periodic=True),
                  col_names=['name', 'x'])
    line.twiss = lambda **kwargs: tw
    opt = CorrectionOptimizer(line, tw, settings=SimpleNamespace(tol=.1),
        compute_metrics=lambda o,t: dict(x=float(t.x[0])),
        goal=lambda o,t: abs(t.x[0]) < o.settings.tol,
        vary=[xt.Vary('trim', step=1e-6)],
        targets=[xt.Target('x', at='bpm', value=0., tol=1e-10)])
    opt.set_response(np.array([[2.]]))
    return opt, tw


def response_refs(opt):
    r = opt.response
    svd = r.svd
    return [weakref.ref(a) for a in (r.matrix, r._scaled_matrix, svd.U, svd.s, svd.Vh)]


def test_callback_dispatch_and_solve_are_unchanged():
    opt, tw = make_optimizer()
    assert opt.compute_metrics(tw) == dict(x=.2)
    assert not opt.goal(tw)
    output = []
    opt.print_metrics(tw, log=lambda *args: output.append(args))
    assert output[0][1] == dict(x=.2)
    opt.run_lstsq(action_results=[tw])
    assert opt.line['trim'] == pytest.approx(.1)


def test_deleting_optimizer_releases_arrays_without_cyclic_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        opt, tw = make_optimizer()
        refs = response_refs(opt)
        owner = weakref.ref(opt)
        del opt
        assert owner() is None
        assert all(r() is None for r in refs)
    finally:
        if enabled:
            gc.enable()


def test_release_clears_solver_aliases_but_preserves_diagnostics_and_controls():
    opt, tw = make_optimizer()
    opt.run_lstsq(action_results=[tw])  # Populate the solver's aliases too.
    refs = response_refs(opt)
    trim = opt.line['trim']
    opt.release_response()
    assert all(r() is None for r in refs)
    assert opt.compute_metrics(tw) == dict(x=.2)
    assert opt.line['trim'] == trim
    with pytest.raises(RuntimeError, match='released'):
        opt.run_lstsq()
    with pytest.raises(RuntimeError, match='released'):
        opt.step()
    opt.set_response(np.array([[2.]]))
    opt.run_lstsq(action_results=[tw])
    assert opt.line['trim'] == pytest.approx(0.)


def test_retired_workflow_keeps_accepted_snapshot_for_failed_rebuild():
    opt, tw = make_optimizer()
    c = FCCeeCorrection.__new__(FCCeeCorrection)
    c.line = opt.line
    c.line['on_errors'] = c.line['on_nonlinear'] = 1.
    c.control_names = ['trim', 'on_errors', 'on_nonlinear']
    c.last_accepted_twiss = tw
    c.optimizers = SimpleNamespace(optics=opt)
    orbit = RegularizedOrbitCorrection.__new__(RegularizedOrbitCorrection)
    orbit.response = np.ones((2, 2))
    orbit.u = np.eye(2)
    orbit.singular_values = np.ones(2)
    orbit.vh = np.eye(2)
    c.regularized_orbit = [orbit]
    refs = response_refs(opt) + [weakref.ref(orbit.u), weakref.ref(orbit.response)]
    before = c.snapshot()
    c.release_responses([orbit])
    after = c.snapshot()
    assert all(r() is None for r in refs)
    assert after.knob_values == before.knob_values
    assert after.last_accepted_twiss is before.last_accepted_twiss
    assert opt.compute_metrics(tw) == dict(x=.2)
    with pytest.raises(RuntimeError, match='released'):
        orbit.correction(tw, penalty=1.)
