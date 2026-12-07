"""Momentum continuation retains C-minus and leaves failed branches as gaps."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xtrack as xt


@pytest.mark.parametrize('fail_positive_branch', [False, True])
def test_c_minus_scan_and_failed_branch(fail_positive_branch):
    path = Path(__file__).resolve().parents[1] / '110_analyze_after_squeeze.py'
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    namespace = dict(np=np, xt=xt, MAX_CONTINUATION_STEP=5e-4,
                     MIN_CONTINUATION_STEP=1e-6, MAX_TUNE_STEP=.25)
    exec(compile(tree, str(path), 'exec'), namespace)
    def twiss(delta):
        return xt.Table(dict(name=np.array(['bpm']), delta=np.array([delta]),
            particle_on_co=object(), qx=.1+delta, qy=.2+2*delta,
            c_minus=2e-4+delta**2, x=np.array([delta]), y=np.array([0.]),
            betx=np.array([1.]), bety=np.array([2.])), col_names=['name'])
    calls = []
    def twiss4d(*, delta0, co_guess, chrom):
        assert not chrom
        calls.append(delta0)
        if fail_positive_branch and delta0 >= .0006:
            raise ValueError('Unstable optics')
        return twiss(delta0)
    line = SimpleNamespace(twiss4d=twiss4d)
    deltas = np.linspace(-.002, .002, 5)
    data, tunes, c_minus, errors, reached = namespace['scan_momentum'](
        line, twiss(0.), deltas, np.array([0]), dict(chrom=False), 'Synthetic')
    np.testing.assert_allclose(c_minus[:3], 2e-4+deltas[:3]**2)
    np.testing.assert_allclose(reached[:3], deltas[:3])
    if fail_positive_branch:
        assert np.isnan(c_minus[3:]).all() and np.isnan(tunes[3:]).all()
        assert np.isnan(data['betx'][3:]).all()
        assert errors[3] and errors[4].startswith('Not reached')
        assert np.all((reached[3:] >= .0005) & (reached[3:] < .0006))
        assert max(calls) <= .001  # Never jump across the failed branch.
    else:
        np.testing.assert_allclose(c_minus, 2e-4+deltas**2)
        assert not any(errors)
