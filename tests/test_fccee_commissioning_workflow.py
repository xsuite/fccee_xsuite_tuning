"""Interpolation, adaptive steps, complete rollback and restart checkpoints."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def problem(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module('commissioning_workflow')
    summary = {}
    for index, factor in enumerate((1., 2., 5.)):
        name = f'optics_{index:03d}.json'
        summary[name] = dict(beta_factor=factor)
        (tmp_path/name).write_text(json.dumps(dict(nominal=factor, betx=.09*factor)))
    (tmp_path/'scan_summary.json').write_text(json.dumps(summary))
    scan = importlib.import_module('optics_scan').OpticsScan(tmp_path)

    class Line:
        def __init__(self):
            self.values = dict(nominal=5., betx=.45, orbit_x=.1, orbit_y=.2,
                               skew=.3, quad=.4, tune=.5, chrom=.6)
            self.metadata = dict(correction_knobs=dict(
                orbit=dict(x=dict(knobs=['orbit_x']), y=dict(knobs=['orbit_y'])),
                coupling=dict(knobs=['skew']), optics=dict(knobs=['quad']),
                tunes=dict(knobs=['tune']), chromaticity=dict(knobs=['chrom'])))

        def set(self, names, values=None):
            self.values.update(names if isinstance(names, dict) else dict(zip(names, values)))

        def get(self, names):
            return [self.values[name] for name in names]

        def to_json(self, path):
            Path(path).write_text(json.dumps(dict(values=self.values, metadata=self.metadata)))

        def twiss4d(self, **kwargs):
            return SimpleNamespace(factor=self.values['nominal'], particle_on_co=SimpleNamespace(
                to_json=lambda path: Path(path).write_text('{}')))

    line = Line()
    line.set(scan.strengths(5.))
    rng = np.random.default_rng(123)
    p = SimpleNamespace(line=line, scan=scan, rng=rng, prepared=[], mode='success',
                        input_values=line.values.copy(), module=module, start_ready=True,
                        corrections=[], cleanups=[], scans=[], weight=100., initial_mode='success')
    squeeze = module.CommissioningWorkflow(line, optics_scan=scan, orbit_measurement=None, phase_rng=rng,
        model_settings={}, correction_settings=dict(orbit_corrector_strength_weight=100.),
        output_dir=tmp_path/'output', log=lambda *a, **kw: None)
    p.squeeze = squeeze

    def save_combined(line, optics, result, directory):
        directory.mkdir(parents=True, exist_ok=True)
        name = 'corrected.json' if result.report['on_momentum_ready'] else 'partial.json'
        line.to_json(directory/name)
    monkeypatch.setattr(module.output, 'save_combined_correction', save_combined)
    monkeypatch.setattr(module.output, 'save_orbit_cleanup', lambda *args: None)

    def prepare(factor, guess):
        p.prepared.append(factor)
        squeeze.preparation_seconds = 0.
        line.set(scan.strengths(factor))
        rng.normal()
        def correct(**kwargs):
            rng.normal()
            p.corrections.append(dict(factor=factor, models=squeeze.models, **kwargs))
            if len(p.prepared) == 1 and p.start_ready:
                tw = line.twiss4d()
                return SimpleNamespace(twiss=tw, measurement=tw,
                    report=dict(status='converged', on_momentum_ready=True, iterations_attempted=0))
            mode = p.initial_mode if len(p.prepared) == 1 else p.mode
            # Every stage can change a different trim; all must roll back on rejection.
            line.set({name: line.values[name]+factor for name in squeeze.trim_names})
            if mode == 'interrupt':
                raise KeyboardInterrupt
            if mode == 'unexpected':
                raise KeyError('Injected failure')
            ready = mode != 'reject' and (mode != 'first_reject' or len(p.prepared) > 2)
            tw = line.twiss4d()
            return SimpleNamespace(twiss=tw, measurement=tw,
                report=dict(status='converged' if ready else 'stalled',
                            on_momentum_ready=ready, iterations_attempted=2))
        def clean_initial():
            p.cleanups.append(squeeze.models)
            return SimpleNamespace(orbit=line.twiss4d(), report=dict(ready_for_optics=True,
                selected_state=dict(corrector_strength_weight=p.weight)))
        def find_stable(**kwargs):
            p.scans.append(kwargs)
            return SimpleNamespace(twiss=None if p.initial_mode == 'no_twiss' else line.twiss4d(),
                report=dict(status='no_stable_point' if p.initial_mode == 'no_twiss' else 'already_stable'))
        squeeze.correction = SimpleNamespace(correct=correct,
            tune_correction=SimpleNamespace(find_stable_twiss=find_stable),
            evaluate=lambda measured: dict(on_momentum_ready=True),
            coupling_correction=SimpleNamespace(), optics_correction=SimpleNamespace())
        squeeze.models = SimpleNamespace(reference=None, optics=object(),
            phase_measurement=SimpleNamespace(from_twiss=lambda tw: tw),
            orbit_cleanup=SimpleNamespace(run=clean_initial, initial_state=SimpleNamespace(orbit=None),
                correct_orbit_at_fixed_weight=lambda **kw: SimpleNamespace(
                    report=dict(ready=p.mode != 'bad_baseline'), orbit=line.twiss4d())))
    monkeypatch.setattr(squeeze, '_prepare', prepare)
    return p


def test_interpolation_and_exact_endpoint(problem):
    p = problem
    assert p.scan.strengths(3.5) == pytest.approx(dict(nominal=3.5, betx=.315))
    assert p.scan.strengths(1.) == dict(nominal=1., betx=.09)
    with pytest.raises(ValueError):
        p.scan.strengths(.9)


def test_squeeze_adapts_steps_and_checkpoints_nominal(problem):
    p = problem
    result = p.squeeze.run(beta_star_scale=5., co_guess=None, resume=True)
    assert result.report['status'] == 'completed' and result.beta_star_scale == 1.
    first, second, *rest = result.report['attempts']
    assert first['to_factor'] == pytest.approx(3.5)
    assert second['log_step'] == pytest.approx(1.5*first['log_step'])
    assert max(t['log_step'] for t in result.report['attempts']) <= -np.log(.5)
    assert p.line.values['nominal'] == 1. and p.line.values['betx'] == .09
    checkpoint = json.loads((p.squeeze.output_dir/'checkpoint.json').read_text())
    assert checkpoint['values'] == p.line.values
    assert checkpoint['metadata']['squeeze']['beta_factor'] == 1.
    assert not checkpoint['metadata']['commissioning']['ready_for_squeeze']
    assert not result.report['chromaticity_checked']


def test_rejection_halves_log_step_without_rewinding_noise(problem):
    p = problem
    p.mode = 'first_reject'
    before = p.rng.bit_generator.state
    result = p.squeeze.run(beta_star_scale=5., co_guess=None, resume=True)
    first, second, *rest = result.report['attempts']
    assert not first['accepted'] and second['accepted']
    assert second['from_factor'] == 5.
    assert second['log_step'] == pytest.approx(first['log_step']/2)
    assert p.rng.bit_generator.state != before
    # Failed trial's trim increments are absent from the accepted machine.
    expected = sum(t['to_factor'] for t in result.report['attempts'] if t['accepted'])
    assert p.line.values['quad'] == pytest.approx(p.input_values['quad'] + expected)


@pytest.mark.parametrize('mode,status', [('reject','minimum_step'), ('interrupt','interrupted'),
                                        ('unexpected','failed')])
def test_every_exit_restores_nominal_and_all_trim_groups(problem, mode, status):
    p = problem
    p.mode = mode
    if mode == 'unexpected':
        with pytest.raises(KeyError):
            p.squeeze.run(beta_star_scale=5., co_guess=None, resume=True)
    else:
        p.squeeze.run(beta_star_scale=5., co_guess=None, resume=True)
    assert p.squeeze.report['status'] == status
    assert p.line.values == p.input_values
    assert p.squeeze.beta_star_scale == 5.
    saved = json.loads((p.squeeze.output_dir/'checkpoint.json').read_text())
    assert saved['values'] == p.input_values
    assert saved['metadata']['commissioning']['phase_rng_state'] == p.rng.bit_generator.state


def test_restart_uses_saved_factor_and_next_step(problem):
    p = problem
    p.line.set(p.scan.strengths(2.))
    result = p.squeeze.run(beta_star_scale=2., co_guess=None, resume=True, next_log_beta_step=-np.log(.9))
    assert result.report['attempts'][0]['to_factor'] == pytest.approx(1.8)
    assert result.beta_star_scale == 1.


def test_failed_destination_baseline_counts_as_one_orbit_failure(problem):
    p = problem
    p.mode = 'bad_baseline'
    result = p.squeeze.run(beta_star_scale=5., co_guess=None, resume=True)
    assert result.report['status'] == 'minimum_step'
    assert all(t['orbit_failures'] == 1 for t in result.report['attempts'])
    assert p.line.values == p.input_values


def test_failed_model_preparation_restores_switches_and_tune_trims(problem, monkeypatch):
    p = problem
    line = p.line
    line.metadata['correction_knobs']['switches'] = dict(
        errors='on_errors', tunes='on_tunes', nonlinear='on_nonlinear')
    line.set(dict(on_errors=1., on_tunes=1., on_nonlinear=1.))
    monkeypatch.setattr(type(line), '__getitem__', lambda self, key: self.values[key], raising=False)
    def fail(**kwargs):
        assert line.values['on_errors'] == line.values['on_tunes'] == 0.
        assert line.values['on_nonlinear'] == 1.
        raise RuntimeError('Unstable clean destination')
    monkeypatch.setattr(line, 'twiss4d', fail)
    expected = line.values.copy()
    with pytest.raises(RuntimeError, match='Unstable clean destination'):
        p.module.prepare_models(line, orbit_measurement=None, orbit=None, orbit_settings=None,
            coupling_settings=None, optics_settings=None, tune_settings=None,
            interaction_points=(), noise_std=0., phase_rng=p.rng)
    assert line.values == expected


@pytest.mark.parametrize('selected_weight', [23., None])
def test_startup_reuses_models_and_correction_before_squeezing(problem, selected_weight):
    p = problem
    p.start_ready = False
    p.weight = selected_weight
    result = p.squeeze.run(beta_star_scale=5., co_guess=None)
    assert result.report['status'] == 'completed'
    assert p.prepared[0] == 5. and p.prepared.count(5.) == 1
    assert p.cleanups == [p.corrections[0]['models']]
    assert len(p.scans) == 1 and p.scans[0]['tune_step'] == .05
    assert p.corrections[0]['max_iterations'] == 40
    assert all(c['max_iterations'] == 10 for c in p.corrections[1:])
    assert all(c['orbit_corrector_strength_weight'] == (selected_weight or 100.) for c in p.corrections)
    expected = 5. + sum(t['to_factor'] for t in result.report['attempts'] if t['accepted'])
    assert p.line.values['quad'] == pytest.approx(p.input_values['quad'] + expected)


@pytest.mark.parametrize('mode,status', [('reject', 'failed'), ('interrupt', 'interrupted'),
                                        ('no_twiss', 'failed')])
def test_failed_initial_point_never_starts_squeeze_or_saves_accepted_checkpoint(problem, mode, status):
    p = problem
    p.start_ready = False
    p.initial_mode = mode
    result = p.squeeze.run(beta_star_scale=5., co_guess=None)
    assert result.report['status'] == status
    assert p.prepared == [5.] and not result.report['attempts']
    assert not (p.squeeze.output_dir/'checkpoint.json').exists()
    if mode == 'reject':
        partial = json.loads((p.squeeze.output_dir/'correction/partial.json').read_text())
        assert partial['values'] == p.line.values
    elif mode == 'no_twiss':
        assert not p.corrections
        assert p.line.values == p.input_values


def test_resume_skips_startup_cleanup_and_scan(problem):
    p = problem
    p.squeeze.run(beta_star_scale=5., co_guess=None, resume=True)
    assert not p.cleanups and not p.scans
    assert p.corrections[0]['factor'] == 5.


def test_rejection_restores_corrected_starting_point(problem):
    p = problem
    p.start_ready = False
    p.mode = 'reject'
    result = p.squeeze.run(beta_star_scale=5., co_guess=None)
    assert result.report['status'] == 'minimum_step'
    assert result.beta_star_scale == 5.
    assert p.line.values['quad'] == pytest.approx(p.input_values['quad'] + 5.)
    assert result.twiss.factor == 5.
    saved = json.loads((p.squeeze.output_dir/'checkpoint.json').read_text())
    assert saved['values'] == p.line.values
