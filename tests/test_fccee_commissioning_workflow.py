"""Interpolation, adaptive steps, complete rollback and in-memory results."""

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

        def twiss4d(self, **kwargs):
            return SimpleNamespace(factor=self.values['nominal'], particle_on_co=object())

    line = Line()
    line.set(scan.strengths(5.))
    rng = np.random.default_rng(123)
    p = SimpleNamespace(line=line, scan=scan, rng=rng, prepared=[], mode='success',
                        input_values=line.values.copy(), module=module, start_ready=True,
                        corrections=[], cleanups=[], scans=[], weight=100., initial_mode='success')
    settings = SimpleNamespace(orbit=SimpleNamespace(corrector_strength_weight=100.),
        tunes=SimpleNamespace(scan_step=.05), initial_max_iterations=40, max_iterations=10,
        initial_reduction=.30, max_reduction=.50, min_reduction=.01,
        max_orbit_failures=6, max_consecutive_orbit_failures=3)
    squeeze = module.CommissioningWorkflow(line, optics_scan=scan, orbit_measurement=None, phase_rng=rng,
        settings=settings)
    p.squeeze = squeeze

    def prepare(*, co_guess):
        factor = line.values['nominal']
        p.prepared.append(factor)
        rng.normal()
        def correct(**kwargs):
            rng.normal()
            p.corrections.append(dict(factor=factor, models=squeeze.correction_models, **kwargs))
            if len(p.prepared) == 1 and p.start_ready:
                tw = line.twiss4d()
                return SimpleNamespace(twiss=tw, measurement=tw,
                    report=dict(status='converged', on_momentum_ready=True, iterations_attempted=0))
            mode = p.initial_mode if len(p.prepared) == 1 else p.mode
            # Every stage can change a different trim; all must roll back on rejection.
            line.set({name: line.values[name]+factor for name in squeeze.correction_knob_names})
            if mode == 'interrupt':
                raise KeyboardInterrupt
            if mode == 'unexpected':
                raise KeyError('Injected failure')
            ready = mode != 'reject' and (mode != 'first_reject' or len(p.prepared) > 2)
            tw = line.twiss4d()
            return SimpleNamespace(twiss=tw, measurement=tw,
                report=dict(status='converged' if ready else 'stalled',
                            on_momentum_ready=ready, iterations_attempted=2))
        def clean_initial(*, require_ready):
            assert require_ready
            p.cleanups.append(squeeze.correction_models)
            return SimpleNamespace(orbit=line.twiss4d(), ready=True, corrector_strength_weight=p.weight,
                report=dict(ready_for_optics=True,
                selected_state=dict(corrector_strength_weight=p.weight)))
        def find_stable(**kwargs):
            p.scans.append(kwargs)
            assert kwargs['require_stable']
            if p.initial_mode == 'no_twiss':
                raise ValueError('No stable full Twiss found in the tune scan')
            return SimpleNamespace(twiss=None if p.initial_mode == 'no_twiss' else line.twiss4d(),
                report=dict(status='no_stable_point' if p.initial_mode == 'no_twiss' else 'already_stable'))
        def clean_destination(**kwargs):
            assert kwargs['require_ready']
            if p.mode == 'bad_baseline':
                raise ValueError('Orbit correction endpoint is outside the BPM bounds')
            return SimpleNamespace(report=dict(ready=True), orbit=line.twiss4d())
        squeeze.combined_correction = SimpleNamespace(correct=correct,
            tune_correction=SimpleNamespace(find_stable_twiss=find_stable),
            evaluate=lambda measured: dict(on_momentum_ready=True),
            coupling_correction=SimpleNamespace(), optics_correction=SimpleNamespace())
        squeeze.correction_models = SimpleNamespace(reference=None, optics=object(),
            phase_measurement=SimpleNamespace(from_twiss=lambda tw: tw),
            orbit_cleanup=SimpleNamespace(run=clean_initial, initial_state=SimpleNamespace(orbit=None),
                correct_orbit_at_fixed_weight=clean_destination))
    monkeypatch.setattr(squeeze, '_prepare_correction_models', prepare)
    return p


def test_interpolation_and_exact_endpoint(problem):
    p = problem
    assert p.scan.strengths(3.5) == pytest.approx(dict(nominal=3.5, betx=.315))
    assert p.scan.strengths(1.) == dict(nominal=1., betx=.09)
    with pytest.raises(ValueError):
        p.scan.strengths(.9)


def test_squeeze_adapts_steps_and_reaches_nominal(problem):
    p = problem
    result = p.squeeze.run(beta_star_scale=5., co_guess=None)
    assert result.report['status'] == 'completed' and result.beta_star_scale == 1.
    first, second, *rest = result.report['attempts']
    assert first['to_factor'] == pytest.approx(3.5)
    assert second['log_step'] == pytest.approx(1.5*first['log_step'])
    assert max(t['log_step'] for t in result.report['attempts']) <= -np.log(.5)
    assert p.line.values['nominal'] == 1. and p.line.values['betx'] == .09
    assert result.report['nominal_reached']
    assert not result.report['chromaticity_checked']


def test_rejection_halves_log_step_without_rewinding_noise(problem):
    p = problem
    p.mode = 'first_reject'
    before = p.rng.bit_generator.state
    result = p.squeeze.run(beta_star_scale=5., co_guess=None)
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
            p.squeeze.run(beta_star_scale=5., co_guess=None)
    else:
        p.squeeze.run(beta_star_scale=5., co_guess=None)
    assert p.squeeze.report['status'] == status
    assert p.line.values == p.input_values
    assert p.squeeze.beta_star_scale == 5.


@pytest.mark.parametrize('failure,status', [(RuntimeError, 'minimum_step'),
                                           (KeyboardInterrupt, 'interrupted')])
def test_model_failure_after_changing_optics_restores_accepted_machine(problem, monkeypatch, failure, status):
    p = problem
    prepare = p.squeeze._prepare_correction_models
    def fail_at_destination(*, co_guess):
        if p.line.values['nominal'] != 5.:
            raise failure('Model preparation failed after applying proposed optics')
        prepare(co_guess=co_guess)
    monkeypatch.setattr(p.squeeze, '_prepare_correction_models', fail_at_destination)
    result = p.squeeze.run(beta_star_scale=5., co_guess=None)
    assert result.report['status'] == status
    assert p.line.values == p.input_values
    assert result.beta_star_scale == result.twiss.factor == 5.
    assert len(p.corrections) == 1
    assert all(not trial['accepted'] for trial in result.report['attempts'])


def test_failed_destination_baseline_rejects_before_combined_correction(problem):
    p = problem
    p.mode = 'bad_baseline'
    result = p.squeeze.run(beta_star_scale=5., co_guess=None)
    assert result.report['status'] == 'minimum_step'
    assert all('outside the BPM bounds' in t['error'] for t in result.report['attempts'])
    assert len(p.corrections) == 1  # Only the initial optics point was corrected.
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
        p.module.prepare_models(line, orbit_measurement=None, orbit=None,
            settings=p.squeeze.settings, phase_rng=p.rng)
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
    assert 'max_orbit_failures' not in p.corrections[0]
    assert 'max_consecutive_orbit_failures' not in p.corrections[0]
    assert all(c['max_orbit_failures'] == 6 for c in p.corrections[1:])
    assert all(c['max_consecutive_orbit_failures'] == 3 for c in p.corrections[1:])
    assert all(c['max_iterations'] == 10 for c in p.corrections[1:])
    assert all(c['orbit_corrector_strength_weight'] == (selected_weight or 100.) for c in p.corrections)
    assert all(c['settings'] is p.squeeze.settings for c in p.corrections)
    assert p.squeeze.settings.orbit.corrector_strength_weight == 100.
    expected = 5. + sum(t['to_factor'] for t in result.report['attempts'] if t['accepted'])
    assert p.line.values['quad'] == pytest.approx(p.input_values['quad'] + expected)


@pytest.mark.parametrize('mode,status', [('reject', 'failed'), ('interrupt', 'interrupted'),
                                        ('no_twiss', 'failed')])
def test_failed_initial_point_never_starts_squeeze(problem, mode, status):
    p = problem
    p.start_ready = False
    p.initial_mode = mode
    result = p.squeeze.run(beta_star_scale=5., co_guess=None)
    assert result.report['status'] == status
    assert p.prepared == [5.] and not result.report['attempts']
    assert p.squeeze.accepted_knob_values is None
    if mode == 'no_twiss':
        assert not p.corrections
        assert p.line.values == p.input_values


def test_rejection_restores_corrected_starting_point(problem):
    p = problem
    p.start_ready = False
    p.mode = 'reject'
    result = p.squeeze.run(beta_star_scale=5., co_guess=None)
    assert result.report['status'] == 'minimum_step'
    assert result.beta_star_scale == 5.
    assert p.line.values['quad'] == pytest.approx(p.input_values['quad'] + 5.)
    assert result.twiss.factor == 5.
