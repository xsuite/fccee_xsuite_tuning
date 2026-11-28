"""Phase-only fitting, including thick responses and the ring-closing pair."""
from copy import deepcopy
import importlib
import numpy as np
import pytest
from test_fccee_optics_response import optics_problem


@pytest.fixture
def phase_problem(optics_problem):
    _, line, reference, _, _ = optics_problem
    module = importlib.import_module('corr_phase')
    names = [n for n in line.element_names if n.startswith(('qf','qd'))]
    optimizer = module.build_phase_corr_optimizer(line, reference, knobs=['trim','family','unused'],
        observation_names=names[::-1], interaction_points=['bendf3'], ip_names=['bendf3'])
    return module, line, reference, optimizer


def test_phase_response_matches_tracking_and_ring_sum(phase_problem):
    module, line, reference, opt = phase_problem
    matrix = opt.response.matrix
    n = len(opt.monitor_names)
    for j, vary in enumerate(opt.vary[:2]):
        value = line[vary.name]
        try:
            line[vary.name] = value+1e-6
            plus = line.twiss(method='4d')
            line[vary.name] = value-1e-6
            minus = line.twiss(method='4d')
        finally:
            line[vary.name] = value
        measured = np.array([(t.eval({t.action:plus})-t.eval({t.action:minus}))/2e-6 for t in opt.targets])
        np.testing.assert_allclose(matrix[:,j], measured, rtol=3e-3, atol=1e-5)
    for i in range(2):
        np.testing.assert_allclose(matrix[i*n:(i+1)*n].sum(axis=0), matrix[3*n+i], atol=1e-12)
    np.testing.assert_array_equal(matrix[:,-1],0.)
    assert all(t.tar[0]=='dx' for t in opt.targets[2*n:3*n])
    assert all(isinstance(t.tar, module.PhaseAdvance) for t in opt.targets[:2*n])


def test_phase_goal_and_objective_do_not_use_beta_alpha_or_ip_dx(phase_problem):
    module, line, reference, opt = phase_problem
    tw = deepcopy(reference)
    tw.betx[:] *= 3
    tw.bety[:] *= .5
    tw.alfx[:] += 20
    tw.alfy[:] -= 30
    tw.dx[reference.rows.indices['bendf3']] += 1.
    tw.mux[:] += 3.2
    tw.muy[:] -= 1.3
    assert opt.goal(tw)
    status = opt.target_status(ret=True, action_results=[tw])
    np.testing.assert_allclose(status.residue,0.,atol=1e-14)
    tw.mux[opt.monitor_indices[2]] += .01
    assert not opt.goal(tw)


def test_phase_retarget_reuses_svd_and_changes_pair_targets(phase_problem):
    module, line, reference, opt = phase_problem
    svd = opt.response.svd
    tw = deepcopy(reference)
    tw.mux[opt.monitor_indices[2]] += .01
    before = np.array([t.value for t in opt.targets])
    for target in opt.targets:
        target.value = float(target.eval({target.action:tw}))
    assert opt.response.svd is svd
    changed = np.array([t.value for t in opt.targets])-before
    np.testing.assert_allclose(changed[1:3], [.01,-.01],atol=1e-14)
