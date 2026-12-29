"""Error-ramp progression, shared correction goals and rollback."""

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def problem(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('fccee_tuning.commissioning.error_ramp_workflow')
    knobs = ['orbit_x', 'orbit_y', 'skew', 'quad', 'tune', 'chrom']
    p = SimpleNamespace(builds=[], calls=[], cleanups=[], mode='success', selected_weight=None,
                        polishing_status='converged', rng=np.random.default_rng(42))

    class Line:
        def __init__(self):
            self.values = dict.fromkeys(knobs, 0.)
            self.values.update(on_errors=1., on_nonlinear=1., nominal=7.)
            self.metadata = dict(correction_knobs=dict(
                switches=dict(errors='on_errors', nonlinear='on_nonlinear'),
                orbit=dict(x=dict(knobs=['orbit_x']), y=dict(knobs=['orbit_y'])),
                coupling=dict(knobs=['skew']), optics=dict(knobs=['quad']),
                tunes=dict(knobs=['tune']), chromaticity=dict(knobs=['chrom'])))

        def __getitem__(self, name):
            return self.values[name]

        def set(self, names, values=None):
            self.values.update(names if isinstance(names, dict) else dict(zip(names, values)))

        def get(self, names):
            return [self.values[name] for name in names]

        def twiss4d(self, **kwargs):
            if kwargs['chrom']:
                assert kwargs['delta_chrom'] == settings.chromaticity.delta_chrom
                assert self.values['on_errors'] == 0. and self.values['on_nonlinear'] == 1.
            return SimpleNamespace(particle_on_co=object(), values=self.values.copy())

    p.line = Line()
    settings = SimpleNamespace(orbit=SimpleNamespace(corrector_strength_weight=.001),
        chromaticity=SimpleNamespace(delta_chrom=2e-4),
        max_iterations=10, max_orbit_failures=6, max_consecutive_orbit_failures=3,
        polishing=SimpleNamespace(c_minus_tol=3e-4, max_iterations=40))
    p.workflow = module.ErrorRampWorkflow(p.line, measurement_rngs=p.rng, settings=settings)

    def prepare(line, reference_twiss, **kwargs):
        assert kwargs['measurement_rngs'] is p.rng
        p.builds.append(line.values.copy())
        correction = SimpleNamespace(enabled=SimpleNamespace(chromaticity=False),
            coupling_optimizer=SimpleNamespace(c_minus_tol=.003),
            reference_twiss=reference_twiss)

        def cleanup(**kwargs):
            p.cleanups.append(dict(values=line.values.copy(), **kwargs))
            assert kwargs['require_ready']
            if len(p.cleanups) > 1 and p.mode == 'orbit_failure':
                line.values['orbit_x'] = 1000.
                raise ValueError('Orbit bounds failed')
            return SimpleNamespace(orbit_reading=line.twiss4d(chrom=False),
                                   corrector_strength_weight=p.selected_weight, report={})

        def correct(**kwargs):
            polishing = correction.enabled.chromaticity
            p.calls.append(dict(values=line.values.copy(), polishing=polishing,
                                noise=p.rng.normal(), **kwargs))
            fraction = line.values['on_errors']
            assert line.values['on_nonlinear'] == fraction
            assert kwargs['twiss'].values == line.values
            line.set(knobs, np.arange(1., 7.) * fraction)
            if not polishing:
                if p.mode == 'interrupt':
                    raise KeyboardInterrupt
                if p.mode == 'unexpected':
                    raise KeyError('Unexpected failure')
                if p.mode == 'exception':
                    raise RuntimeError('Twiss failed')
                if p.mode == 'reported_interrupt':
                    status = 'interrupted'
                else:
                    rejected = (p.mode == 'reject'
                        or (p.mode == 'first_reject' and len(p.calls) == 1)
                        or (p.mode == 'reject_after_first' and len(p.calls) > 1))
                    status = 'stalled' if rejected else 'converged'
                assert correction.coupling_optimizer.c_minus_tol == .003
                assert kwargs['max_orbit_failures'] == 6
            else:
                assert fraction == 1.
                assert correction.coupling_optimizer.c_minus_tol == 3e-4
                assert 'max_orbit_failures' not in kwargs
                status = p.polishing_status
            metrics = dict(all_targets_met=status == 'converged',
                chromaticity_target_met=(status == 'converged') if polishing else None)
            return SimpleNamespace(twiss=line.twiss4d(chrom=False), metrics=metrics,
                report=dict(status=status, iterations_attempted=2, **metrics))

        correction.orbit_cleanup = SimpleNamespace(run=cleanup)
        correction.orbit_correction = SimpleNamespace(correct=cleanup)
        correction.correct = correct
        return correction

    monkeypatch.setattr(module, 'CommissioningCorrection', prepare)
    return p


@pytest.mark.parametrize('selected_weight,expected', [(None, .001), (0., 0.), (.05, .05)])
def test_shared_models_extrapolation_and_final_polishing(problem, selected_weight, expected):
    p = problem
    p.selected_weight = selected_weight
    result = p.workflow.run(initial_increment=.2, max_increment=.4)
    assert all(c['corrector_strength_weight'] == expected for c in p.cleanups[1:])
    assert all(c['orbit_corrector_strength_weight'] == expected for c in p.calls)
    assert len(p.builds) == 1
    assert p.builds[0]['on_nonlinear'] == 1. and p.builds[0]['on_errors'] == 0.
    assert p.cleanups[0]['values']['on_nonlinear'] == 0.
    steps = result.report['attempts']
    assert [s['to_fraction'] for s in steps] == pytest.approx([.2, .45, .7625, 1.])
    for call in p.calls[1:-1]:
        fraction = call['values']['on_errors']
        assert call['values']['skew'] == pytest.approx(3 * fraction)
        previous = p.calls[p.calls.index(call)-1]['values']['on_errors']
        assert call['values']['chrom'] == pytest.approx(6 * previous)
    assert not any(call['polishing'] for call in p.calls[:-1])
    assert p.calls[-1]['polishing']
    assert p.calls[-1]['orbit_only_if_needed']
    assert not any(call.get('orbit_only_if_needed', False) for call in p.calls[:-1])
    assert result.report['status'] == 'completed' and result.error_fraction == 1.
    assert result.twiss is p.workflow.polishing_result.twiss
    assert p.line.values['nominal'] == 7.


def test_rejection_restores_knobs_and_retries_smaller_without_rewinding_noise(problem):
    p = problem
    p.mode = 'first_reject'
    result = p.workflow.run(initial_increment=.2, max_increment=.4)
    first, second = result.report['attempts'][:2]
    assert not first['accepted'] and second['accepted']
    assert second['from_fraction'] == 0. and second['to_fraction'] == .1
    assert p.calls[1]['values']['skew'] == 0. and p.calls[1]['values']['chrom'] == 0.
    assert p.calls[0]['noise'] != p.calls[1]['noise']
    assert len(p.builds) == 1


@pytest.mark.parametrize('mode', ['reject', 'exception', 'orbit_failure'])
def test_minimum_increment_restores_accepted_machine(problem, mode):
    p = problem
    p.mode = mode
    with pytest.raises(RuntimeError, match='minimum allowed'):
        p.workflow.run(initial_increment=.2, min_increment=.1, max_increment=.4)
    assert p.workflow.error_fraction == 0.
    np.testing.assert_array_equal(p.line.get(p.workflow.machine_knob_names), p.workflow.accepted_knob_values)
    assert p.line.values['on_errors'] == p.line.values['on_nonlinear'] == 0.
    assert p.workflow.polishing_result is None


@pytest.mark.parametrize('mode,error', [('interrupt', KeyboardInterrupt),
    ('reported_interrupt', KeyboardInterrupt), ('unexpected', KeyError)])
def test_interruption_and_unexpected_errors_restore_before_propagating(problem, mode, error):
    p = problem
    p.mode = mode
    with pytest.raises(error):
        p.workflow.run(initial_increment=.2, max_increment=.4)
    np.testing.assert_array_equal(p.line.get(p.workflow.machine_knob_names), p.workflow.accepted_knob_values)
    assert len(p.workflow.ramp_history) == 1


def test_polishing_interruption_retains_endpoint_before_propagating(problem):
    workflow = problem.workflow
    problem.polishing_status = 'interrupted'
    with pytest.raises(KeyboardInterrupt):
        workflow.run(initial_increment=.5, max_increment=.5)
    assert workflow.accepted_twiss is workflow.polishing_result.twiss
    assert workflow.accepted_metrics is workflow.polishing_result.metrics
    assert workflow.report['polishing']['status'] == 'interrupted'
    np.testing.assert_array_equal(problem.line.get(workflow.machine_knob_names), workflow.accepted_knob_values)


def test_incomplete_polishing_keeps_endpoint_and_reports_failure(problem):
    p = problem
    p.polishing_status = 'stalled'
    result = p.workflow.run(initial_increment=.5, max_increment=.5)
    assert result.report['status'] == 'polishing_incomplete'
    assert result.error_fraction == 1.
    assert not result.report['metrics']['all_targets_met']


def test_scripts_share_targets_but_error_ramp_disables_readout_noise():
    root = Path(__file__).resolve().parents[1]
    configs = []
    for name in ('101_correct.py', '101b_correct_error_ramp.py'):
        tree = ast.parse((root/name).read_text())
        # Execute only imports and settings: no loading, tracking or correction.
        statements = [node for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]).startswith('settings'))]
        namespace = {}
        exec(compile(ast.Module(body=statements, type_ignores=[]), name, 'exec'), namespace)
        configs.append(namespace['settings'])
        assert not any(isinstance(node, ast.FunctionDef) for node in tree.body)
    noise_fields = dict(orbit='noise_std', coupling='rdt_noise_std', optics='phase_noise_std')
    for group in ('orbit', 'coupling', 'optics', 'tunes', 'chromaticity', 'polishing'):
        squeeze = vars(getattr(configs[0], group)).copy()
        ramp = vars(getattr(configs[1], group)).copy()
        if group in noise_fields:
            assert squeeze.pop(noise_fields[group]) > 0.
            assert ramp.pop(noise_fields[group]) == 0.
        assert squeeze == ramp


def test_failure_after_progress_keeps_last_accepted_twiss_and_strengths(problem):
    p = problem
    p.mode = 'reject_after_first'
    with pytest.raises(RuntimeError, match='minimum allowed'):
        p.workflow.run(initial_increment=.2, min_increment=.1, max_increment=.4)
    assert p.workflow.error_fraction == .2
    assert p.workflow.accepted_metrics['all_targets_met']
    assert not p.workflow.ramp_history[-1]['correction']['all_targets_met']
    assert p.line.values == p.workflow.accepted_twiss.values
    assert p.line.values['on_errors'] == p.line.values['on_nonlinear'] == .2
    assert p.line.values['skew'] == pytest.approx(.6)
    assert p.line.values['chrom'] == pytest.approx(1.2)
