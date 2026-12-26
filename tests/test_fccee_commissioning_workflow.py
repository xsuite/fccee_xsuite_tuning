"""Interpolation, adaptive steps, complete rollback and in-memory results."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from commissioning_run import CommissioningRunConfig
from correction import Correction
from machine_preparation import nominal_reference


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
    scan = importlib.import_module('optics').OpticsScan(tmp_path)

    class Line:
        def __init__(self):
            self.values = dict(nominal=5., betx=.45, orbit_x=.1, orbit_y=.2,
                               skew=.3, quad=.4, tune=.5, chrom=.6)
            self.metadata = dict(correction_knobs=dict(
                switches={},
                orbit=dict(x=dict(knobs=['orbit_x']), y=dict(knobs=['orbit_y'])),
                coupling=dict(knobs=['skew']), optics=dict(knobs=['quad']),
                tunes=dict(knobs=['tune']), chromaticity=dict(knobs=['chrom'])))

        def set(self, names, values=None):
            self.values.update(names if isinstance(names, dict) else dict(zip(names, values)))

        def get(self, names):
            return [self.values[name] for name in names]

        def twiss4d(self, **kwargs):
            return SimpleNamespace(factor=self.values['nominal'], particle_on_co=object(),
                                   c_minus=p.c_minus, original_ready=True, dqx=1., dqy=2.)

    line = Line()
    line.set(scan.strengths(5.))
    rng = SimpleNamespace(phase=np.random.default_rng(123),
                          orbit=np.random.default_rng(124), coupling=np.random.default_rng(125))
    p = SimpleNamespace(line=line, scan=scan, rng=rng, prepared=[], mode='success',
                        input_values=line.values.copy(), module=module, start_ready=True,
                        corrections=[], cleanups=[], scans=[], weight=100., initial_mode='success',
                        c_minus=2e-4, polished_c_minus=1e-4, polished_ready=True,
                        polishing_status='converged', polishing_error=None,
                        final_chromaticity_target_met=True)
    settings = SimpleNamespace(orbit=SimpleNamespace(corrector_strength_weight=100.),
        chromaticity=SimpleNamespace(delta_chrom=2e-4),
        tunes=SimpleNamespace(scan_step=.05), initial_max_iterations=40, max_iterations=10,
        initial_reduction=.30, max_reduction=.50, min_reduction=.01,
        max_orbit_failures=6, max_consecutive_orbit_failures=3,
        polishing=SimpleNamespace(c_minus_tol=3e-4, max_iterations=40))
    config = CommissioningRunConfig(seed=123, reference_dir=tmp_path, output_dir=tmp_path)
    squeeze = module.CommissioningWorkflow(line, config=config, optics_scan=scan,
                                           measurement_rngs=rng, settings=settings)
    p.squeeze = squeeze

    def find_stable(correction, **kwargs):
        assert correction is squeeze.combined_correction.tune_correction
        p.scans.append(kwargs)
        assert kwargs['require_stable']
        if p.initial_mode == 'no_twiss':
            raise ValueError('No stable full Twiss found in the tune scan')
        return SimpleNamespace(twiss=None if p.initial_mode == 'no_twiss' else line.twiss4d(),
            report=dict(status='no_stable_point' if p.initial_mode == 'no_twiss' else 'already_stable'))
    monkeypatch.setattr(module, 'find_stable_twiss', find_stable)

    def prepare(line, reference, **kwargs):
        assert kwargs['measurement_rngs'] is rng
        assert 'orbit_measurement' not in kwargs
        factor = line.values['nominal']
        assert reference.factor == factor
        if kwargs.get('responses') is not None:
            assert reference is kwargs['responses'].reference
        p.prepared.append(factor)
        rng.phase.normal()
        def correct(**kwargs):
            rng.phase.normal()
            p.corrections.append(dict(factor=factor, correction=squeeze.combined_correction,
                active_c_minus_tol=squeeze.combined_correction.coupling_optimizer.c_minus_tol,
                chromaticity_enabled=squeeze.combined_correction.enabled.chromaticity, **kwargs))
            if squeeze.combined_correction.coupling_optimizer.c_minus_tol == settings.polishing.c_minus_tol:
                p.before_polishing = line.values.copy()
                p.polishing_input = kwargs['twiss']
                tw = kwargs['twiss']
                status = 'converged'
                if abs(tw.c_minus) >= squeeze.combined_correction.coupling_optimizer.c_minus_tol:
                    line.set({name: line.values[name]+1. for name in squeeze.correction_knob_names})
                    if p.polishing_error is not None:
                        raise p.polishing_error('Polishing failed')
                    tw = line.twiss4d()
                    tw.c_minus, tw.original_ready = p.polished_c_minus, p.polished_ready
                    status = p.polishing_status
                metrics = check_goals(tw)
                if status == 'converged' and not metrics['all_targets_met']:
                    status = 'stalled'
                return SimpleNamespace(twiss=tw, measurement=tw, metrics=metrics,
                    report=dict(status=status, iterations_attempted=2, **metrics))
            if len(p.prepared) == 1 and p.start_ready:
                tw = line.twiss4d()
                return SimpleNamespace(twiss=tw, measurement=tw, metrics=check_goals(tw),
                    report=dict(status='converged', on_momentum_ready=True, iterations_attempted=0))
            mode = p.initial_mode if len(p.prepared) == 1 else p.mode
            # Every stage can change a different trim; all must roll back on rejection.
            line.set({name: line.values[name]+factor for name in squeeze.correction_knob_names})
            if mode == 'interrupt':
                raise KeyboardInterrupt
            if mode == 'reported_interrupt':
                return SimpleNamespace(report=dict(status='interrupted'))
            if mode == 'unexpected':
                raise KeyError('Injected failure')
            ready = mode != 'reject' and (mode != 'first_reject' or len(p.prepared) > 2)
            tw = line.twiss4d()
            return SimpleNamespace(twiss=tw, measurement=tw, metrics=check_goals(tw),
                report=dict(status='converged' if ready else 'stalled',
                            on_momentum_ready=ready, all_targets_met=ready and mode != 'reject_chromaticity', iterations_attempted=2))
        def clean_initial(*, co_guess, require_ready):
            assert require_ready
            p.initial_co_guess = co_guess
            p.cleanups.append(squeeze.combined_correction)
            return SimpleNamespace(orbit=line.twiss4d(), ready=True, corrector_strength_weight=p.weight,
                report=dict(ready_for_optics=True,
                selected_state=dict(corrector_strength_weight=p.weight)))
        def clean_destination(**kwargs):
            assert kwargs['co_guess'] is squeeze.accepted_twiss.particle_on_co
            assert kwargs['require_ready']
            if p.mode == 'bad_baseline':
                raise ValueError('Orbit correction endpoint is outside the BPM bounds')
            p.cleaned_orbit = line.twiss4d()
            return SimpleNamespace(report=dict(ready=True), orbit=p.cleaned_orbit)
        def check_goals(measured):
            optimizer = squeeze.combined_correction.coupling_optimizer
            ready = measured.original_ready and abs(measured.c_minus) < optimizer.c_minus_tol
            chromaticity_ready = None
            if squeeze.combined_correction.enabled.chromaticity:
                chromaticity_ready = (p.final_chromaticity_target_met
                    if optimizer.c_minus_tol == settings.polishing.c_minus_tol else True)
            return dict(on_momentum_ready=ready, coupling=dict(c_minus=measured.c_minus),
                chromaticity_target_met=chromaticity_ready,
                all_targets_met=ready and chromaticity_ready is not False)
        return SimpleNamespace(correct=correct, enabled=SimpleNamespace(coupling=True, optics=True, chromaticity=False), coupling_optimizer=SimpleNamespace(c_minus_tol=.003),
            reference_twiss=reference, tune_correction=object(),
            orbit_cleanup=SimpleNamespace(run=clean_initial),
            orbit_correction=SimpleNamespace(correct=clean_destination))
    monkeypatch.setattr(module, 'CommissioningCorrection', prepare)
    return p


def run_global_stages(workflow, *, beta_star_scale=5., co_guess=None):
    """The synthetic line already has a circulating beam and has no IP stages."""
    workflow._initialize_run(beta_star_scale)
    workflow.initial_correction(co_guess)
    workflow.squeeze()
    workflow.polish()
    return workflow._finish_run()


def test_interpolation_and_exact_endpoint(problem):
    p = problem
    assert p.scan.strengths(3.5) == pytest.approx(dict(nominal=3.5, betx=.315))
    assert p.scan.strengths(1.) == dict(nominal=1., betx=.09)
    with pytest.raises(ValueError):
        p.scan.strengths(.9)


def test_squeeze_adapts_steps_and_reaches_nominal(problem):
    p = problem
    co_guess = object()
    result = run_global_stages(p.squeeze, co_guess=co_guess)
    assert p.initial_co_guess is co_guess
    assert list(result.report['stage_seconds']) == ['initial_correction', 'squeeze', 'polish']
    assert result.report['stage_seconds'] is p.squeeze.stage_seconds
    assert result.report['status'] == 'completed' and result.beta_star_scale == 1.
    first, second, *rest = result.report['attempts']
    assert first['to_factor'] == pytest.approx(3.5)
    assert second['log_step'] == pytest.approx(1.5*first['log_step'])
    assert max(t['log_step'] for t in result.report['attempts']) <= -np.log(.5)
    assert p.line.values['nominal'] == 1. and p.line.values['betx'] == .09
    assert result.report['nominal_reached']
    assert result.report['chromaticity_checked']
    assert result.report['polishing'] is p.squeeze.polishing_result.report
    assert result.twiss is p.squeeze.polishing_result.twiss


def test_rejection_halves_log_step_without_rewinding_noise(problem):
    p = problem
    p.mode = 'first_reject'
    before = p.rng.phase.bit_generator.state
    result = run_global_stages(p.squeeze)
    first, second, *rest = result.report['attempts']
    assert not first['accepted'] and second['accepted']
    assert second['from_factor'] == 5.
    assert second['log_step'] == pytest.approx(first['log_step']/2)
    assert p.rng.phase.bit_generator.state != before
    # Failed trial's trim increments are absent from the accepted machine.
    expected = sum(t['to_factor'] for t in result.report['attempts'] if t['accepted'])
    assert p.line.values['quad'] == pytest.approx(p.input_values['quad'] + expected)


@pytest.mark.parametrize('mode,error', [('reject', RuntimeError), ('interrupt', KeyboardInterrupt),
                                       ('reported_interrupt', KeyboardInterrupt),
                                       ('unexpected', KeyError)])
def test_every_exit_restores_nominal_and_all_trim_groups(problem, mode, error):
    p = problem
    p.mode = mode
    with pytest.raises(error):
        run_global_stages(p.squeeze)
    assert p.line.values == p.input_values
    assert p.squeeze.beta_star_scale == 5.


@pytest.mark.parametrize('failure', [RuntimeError, KeyboardInterrupt, KeyError])
def test_model_failure_after_changing_optics_restores_accepted_machine(problem, monkeypatch, failure):
    p = problem
    prepare = p.module.CommissioningCorrection
    def fail_at_destination(line, reference, **kwargs):
        if p.line.values['nominal'] != 5.:
            raise failure('Model preparation failed after applying proposed optics')
        return prepare(line, reference, **kwargs)
    monkeypatch.setattr(p.module, 'CommissioningCorrection', fail_at_destination)
    if failure is RuntimeError:
        with pytest.raises(RuntimeError, match='Beta squeeze failed'):
            run_global_stages(p.squeeze)
    else:
        with pytest.raises(failure):
            run_global_stages(p.squeeze)
    assert p.line.values == p.input_values
    assert p.squeeze.beta_star_scale == p.squeeze.accepted_twiss.factor == 5.
    assert len(p.corrections) == 1
    assert all(not trial['accepted'] for trial in p.squeeze.squeeze_history)


def test_squeeze_uses_current_reference_and_cleaned_orbit(problem):
    p = problem
    p.line._radiation_model = 'mean'
    corrected = []

    def twiss(**kwargs):
        tw = p.line.twiss4d()
        if kwargs['method'] == '6d':
            # Each nominal reference has a distinct local momentum.
            tw.delta = [tw.factor * 1e-4]
        else:
            assert kwargs['method'] == '5d' and not kwargs['chrom']
            assert kwargs['delta0'] == tw.factor * 1e-4
            assert kwargs['co_guess'] is p.cleaned_orbit.particle_on_co
            corrected.append(tw.factor)
        return tw

    p.line.twiss = twiss
    result = run_global_stages(p.squeeze)
    assert corrected == pytest.approx([step['to_factor'] for step in result.report['attempts']])
    assert corrected[-1] == 1.


def test_failed_destination_baseline_rejects_before_combined_correction(problem):
    p = problem
    p.mode = 'bad_baseline'
    with pytest.raises(RuntimeError, match='Beta squeeze failed'):
        run_global_stages(p.squeeze)
    assert all('outside the BPM bounds' in t['error'] for t in p.squeeze.squeeze_history)
    assert len(p.corrections) == 1  # Only the initial optics point was corrected.
    assert p.line.values == p.input_values


def test_failed_model_preparation_propagates(problem, monkeypatch):
    p = problem
    line = p.line
    line.metadata['correction_knobs']['switches'] = dict(
        errors='on_errors', tunes='on_tunes', chromaticity='on_chromaticity', nonlinear='on_nonlinear')
    line.set(dict(on_errors=1., on_tunes=1., on_chromaticity=1., on_nonlinear=1.))
    monkeypatch.setattr(type(line), '__getitem__', lambda self, key: self.values[key], raising=False)
    def fail(**kwargs):
        assert line.values['on_errors'] == line.values['on_tunes'] == 0.
        assert line.values['on_nonlinear'] == 1.
        raise RuntimeError('Unstable clean destination')
    monkeypatch.setattr(line, 'twiss4d', fail)
    expected = line.values.copy()
    with pytest.raises(RuntimeError, match='Unstable clean destination'):
        p.squeeze._build_correction(None, chromaticity=True)
    assert line.values == expected


def test_missing_reference_chromaticities_fail_before_any_probes(problem):
    from commissioning_correction import CommissioningCorrection

    reference = problem.line.twiss4d()
    del reference.dqy
    with pytest.raises(ValueError, match='chromaticities'):
        CommissioningCorrection(problem.line, reference, settings=problem.squeeze.settings,
                                measurement_rngs=problem.rng)


def test_prepared_point_reuses_reference_without_touching_machine(problem, monkeypatch):
    p = problem
    reference = p.line.twiss4d()
    responses = SimpleNamespace(reference=reference)

    def unexpected(*args, **kwargs):
        pytest.fail('Cached construction must not change switches or compute a Twiss')

    monkeypatch.setattr(p.line, 'set', unexpected)
    monkeypatch.setattr(p.line, 'twiss4d', unexpected)
    p.squeeze._build_correction(responses, chromaticity=True)
    assert p.squeeze.combined_correction.reference_twiss is reference


@pytest.mark.parametrize('stage,family', [('tune', 'tunes'), ('chromaticity', 'chromaticity')])
def test_family_builder_restores_failed_probe_and_never_switches_for_cache(problem, monkeypatch, stage, family):
    from commissioning_settings import make_commissioning_settings

    module = importlib.import_module('corr_' + stage)
    build = getattr(module, 'build_' + stage + '_correction')
    settings = getattr(make_commissioning_settings(), family)
    line = problem.line
    circuits = line.metadata['correction_knobs']
    knob, = circuits[family]['knobs']
    circuits['switches'] = {family: 'enabled'}
    line.values['enabled'] = 0.
    expected = line.values.copy()
    monkeypatch.setattr(type(line), '__getitem__', lambda obj, k: obj.values[k], raising=False)
    monkeypatch.setattr(type(line), '__setitem__', lambda obj, k, v: obj.values.update({k: v}), raising=False)
    cached = object()

    reference = SimpleNamespace(qx=.31, qy=.32, dqx=1., dqy=2.)

    def fail_probe():
        assert line[knob] == 0. and line['enabled'] == 1.
        line[knob] = 123.
        raise RuntimeError('probe failed')

    def set_response(response):
        assert response is cached

    def optimizer(*, vary, action_results, **kwargs):
        return SimpleNamespace(actions=list(action_results), vary=vary,
                               build_response=fail_probe, set_response=set_response)

    monkeypatch.setattr(module, 'CorrectionOptimizer', optimizer)
    with pytest.raises(RuntimeError, match='probe failed'):
        build(line, reference, settings=settings)
    assert line.values == expected

    def unexpected(*args, **kwargs):
        pytest.fail('Cached construction must not change the machine')

    monkeypatch.setattr(line, 'set', unexpected)
    monkeypatch.setattr(type(line), '__setitem__', unexpected)
    correction = build(line, reference, settings=settings, response=cached)
    assert correction.optimizer.actions == [correction.measurement]
    assert correction.knobs == [knob]


@pytest.mark.parametrize('fail_svd', [False, True])
def test_construction_prepares_svds_and_restores_machine(problem, monkeypatch, fail_svd):
    module = importlib.import_module('commissioning_correction')
    line = problem.line
    circuits = line.metadata['correction_knobs']
    circuits['switches'] = dict(errors='on_errors', tunes='on_tunes', chromaticity='on_chromaticity', nonlinear='on_nonlinear')
    for plane in 'xy':
        circuits['orbit'][plane]['monitors'] = ['bpm']
    line.set(dict(on_errors=1., on_tunes=1., on_chromaticity=1., on_nonlinear=1.))
    monkeypatch.setattr(type(line), '__getitem__', lambda self, key: self.values[key], raising=False)
    monkeypatch.setattr(type(line), '__setitem__', lambda self, key, value: self.values.update({key: value}), raising=False)
    expected = line.values.copy()
    prepared = []

    def acquire_orbit(**kwargs):
        pytest.fail('Construction must not acquire the machine orbit')

    orbit_measurements = []
    def build_orbit_measurement(current_line, **kwargs):
        assert kwargs['rng'] is problem.rng.orbit
        assert kwargs['noise_std'] == 1e-6
        assert current_line is line
        measurement = SimpleNamespace(line=line, run=acquire_orbit, bpm_names=['bpm'],
                                      from_twiss=lambda reference, ideal: object())
        orbit_measurements.append(measurement)
        return measurement
    monkeypatch.setattr(module.corr_orbit, 'OrbitMeasurement', build_orbit_measurement)

    class Response:
        def __init__(self, name):
            self.name = name

        @property
        def svd(self):
            prepared.append(self.name)
            if fail_svd and self.name == 'tune':
                raise RuntimeError('SVD failed after tune probes')
            return object()

    def optimizer(name, measurement):
        return SimpleNamespace(actions=[measurement], vary=[SimpleNamespace(name=name)],
                               response=Response(name), settings=SimpleNamespace(c_minus_tol=.003),
                               c_minus_tol=.003, dy_rms_tol=.003)

    def orbit_optimizer(current_line, reference, *, plane, measurement, response, **kwargs):
        assert response is None
        assert line['on_errors'] == line['on_tunes'] == 0.
        assert line['on_nonlinear'] == 1.
        opt = optimizer('orbit_' + plane, measurement)
        opt.plane = plane
        opt.knob_names = [opt.vary[0].name]
        opt.bpm_rows = [0]
        opt.targets = [SimpleNamespace(value=0.)]
        return opt

    def tunes(**kwargs):
        assert line['tune'] == 0. and line['on_tunes'] == 1.
        line['tune'] = 123.  # Stand in for a probe that changed the installed trim.
        return optimizer('tune', kwargs['measurement'])

    def stage(name):
        def build(line, reference, **kwargs):
            measurement = SimpleNamespace(**kwargs)
            return Correction(line, measurement=measurement, optimizer=optimizer(name, measurement))
        return build

    def chromaticity(*, action_results, **kwargs):
        assert line['chrom'] == 0. and line['on_chromaticity'] == 1.
        assert line['on_errors'] == line['on_tunes'] == 0.
        opt = optimizer('chrom', next(iter(action_results)))
        opt.build_response = lambda: opt.response
        opt.set_response = lambda response: None
        return opt

    monkeypatch.setattr(module.corr_orbit, 'build_orbit_corr_optimizer', orbit_optimizer)
    monkeypatch.setattr(module.corr_coupling, 'build_coupling_correction', stage('skew'))
    monkeypatch.setattr(module.corr_optics, 'build_optics_correction', stage('quad'))
    monkeypatch.setattr(module.corr_tune, 'build_tune_corr_optimizer', tunes)
    monkeypatch.setattr(module.corr_chromaticity, 'CorrectionOptimizer', chromaticity)
    from commissioning_settings import make_commissioning_settings
    settings = make_commissioning_settings()
    options = dict(settings=settings, measurement_rngs=problem.rng)
    if fail_svd:
        with pytest.raises(RuntimeError, match='SVD failed'):
            with nominal_reference(line, delta_chrom=settings.chromaticity.delta_chrom) as reference:
                module.CommissioningCorrection(line, reference, **options)
    else:
        with nominal_reference(line, delta_chrom=settings.chromaticity.delta_chrom) as reference:
            correction = module.CommissioningCorrection(line, reference, **options)
        assert correction.reference_twiss is reference
        assert correction.chromaticity_correction.measurement.reference_twiss is reference
        assert correction.orbit_cleanup.correction is correction.orbit_correction
        assert correction.orbit_measurement is orbit_measurements[0]
        assert correction.orbit_correction.measurement is correction.orbit_measurement
        assert all(opt.actions == [correction.orbit_measurement] for opt in correction.orbit_correction.optimizers)
        assert correction.reference_twiss.factor == 5.
        assert correction.coupling_optimizer.c_minus_tol == .003
        assert correction.coupling_optimizer.dy_rms_tol == .003
        assert not hasattr(correction, 'c_minus_tol')
        assert correction.optics_correction.optimizer is correction.optics_optimizer
        assert correction.coupling_correction.orbit_tune_feedback is None
        assert correction.phase_measurement.tune_measurement is correction.tune_measurement
        assert correction.coupling_measurement.tune_measurement is correction.tune_measurement
        assert correction.phase_measurement.rng is problem.rng.phase
        assert correction.coupling_measurement.rng is problem.rng.coupling
        assert correction.optics_correction.measured is None  # Construction did not correct.
        previous_optimizer = correction.coupling_optimizer
        with nominal_reference(line, delta_chrom=settings.chromaticity.delta_chrom) as reference:
            correction = module.CommissioningCorrection(line, reference, **options)
        assert correction.coupling_optimizer is not previous_optimizer
        assert correction.orbit_measurement is orbit_measurements[1]
        assert correction.orbit_correction.measurement is correction.orbit_measurement
        assert correction.coupling_correction.optimizer is correction.coupling_optimizer
        assert correction.optics_correction.optimizer is correction.optics_optimizer
        assert correction.tune_correction.optimizer is correction.tune_optimizer
        for stage in (correction.coupling_correction, correction.optics_correction):
            assert stage.orbit_tune_feedback is None
        names = ['skew', 'orbit_x', 'orbit_y', 'tune', 'quad', 'chrom']
        assert correction.knob_names == names
        correction.optics_correction.orbit_tune_feedback = SimpleNamespace(knob_names=['tune', 'extra'])
        assert correction.knob_names == [*names[:-1], 'extra', 'chrom']
        assert correction.phase_measurement.rng is problem.rng.phase
        assert correction.coupling_measurement.rng is problem.rng.coupling
    builds = 1 if fail_svd else 2
    assert len(orbit_measurements) == builds
    assert prepared == (['orbit_x', 'orbit_y', 'skew', 'quad', 'tune']
                        + ([] if fail_svd else ['chrom'])) * builds
    assert line.values == expected


@pytest.mark.parametrize('selected_weight', [23., None])
def test_startup_reuses_models_and_correction_before_squeezing(problem, selected_weight):
    p = problem
    p.start_ready = False
    p.weight = selected_weight
    result = run_global_stages(p.squeeze)
    assert result.report['status'] == 'completed'
    assert p.prepared[0] == 5. and p.prepared.count(5.) == 1
    assert p.cleanups == [p.corrections[0]['correction']]
    assert len(p.scans) == 1 and p.scans[0]['tune_step'] == .05
    assert p.corrections[0]['max_iterations'] == 40
    assert 'max_orbit_failures' not in p.corrections[0]
    assert 'max_consecutive_orbit_failures' not in p.corrections[0]
    assert all(c['max_orbit_failures'] == 6 for c in p.corrections[1:-1])
    assert all(c['max_consecutive_orbit_failures'] == 3 for c in p.corrections[1:-1])
    assert all(c['max_iterations'] == 10 for c in p.corrections[1:-1])
    assert all(c['orbit_corrector_strength_weight'] == (selected_weight or 100.) for c in p.corrections)
    assert all(c['settings'] is p.squeeze.settings for c in p.corrections)
    assert p.squeeze.settings.orbit.corrector_strength_weight == 100.
    expected = 5. + sum(t['to_factor'] for t in result.report['attempts'] if t['accepted'])
    assert p.line.values['quad'] == pytest.approx(p.input_values['quad'] + expected)


@pytest.mark.parametrize('mode,error', [('reject', ValueError), ('interrupt', KeyboardInterrupt),
                                       ('no_twiss', ValueError), ('unexpected', KeyError)])
def test_failed_initial_point_never_starts_squeeze(problem, mode, error):
    p = problem
    p.start_ready = False
    p.initial_mode = mode
    p.squeeze._initialize_run(5.)
    with pytest.raises(error):
        p.squeeze.initial_correction(co_guess=None)
    assert p.prepared == [5.] and not p.squeeze.squeeze_history
    assert list(p.squeeze.stage_seconds) == ['initial_correction']
    assert p.squeeze.accepted_knob_values is None
    if mode == 'no_twiss':
        assert not p.corrections
        assert p.line.values == p.input_values


def test_rejection_restores_corrected_starting_point(problem):
    p = problem
    p.start_ready = False
    p.mode = 'reject'
    with pytest.raises(RuntimeError, match='Beta squeeze failed at scale 5'):
        run_global_stages(p.squeeze)
    assert p.squeeze.status == 'failed'
    assert p.squeeze.beta_star_scale == 5.
    assert p.line.values['quad'] == pytest.approx(p.input_values['quad'] + 5.)
    assert p.squeeze.accepted_twiss.factor == 5.
    assert p.squeeze.polishing_result is None and 'polishing' not in p.squeeze.report


@pytest.mark.parametrize('c_minus,ready,status', [
    (1e-4, True, 'converged'),
    (6e-4, True, 'stalled'),
    (.002, True, 'iteration_limit'),
    (.001, True, 'stalled'),
    (1e-4, False, 'not_ready'),
    (1e-4, True, 'failed'),
])
def test_polishing_reuses_models_and_returns_correction_endpoint(problem, c_minus, ready, status):
    p = problem
    p.c_minus = .001
    p.polished_c_minus, p.polished_ready, p.polishing_status = c_minus, ready, status
    result = run_global_stages(p.squeeze)
    endpoint, polishing = p.corrections[-2:]
    assert endpoint['factor'] == polishing['factor'] == 1.
    assert endpoint['correction'] is polishing['correction']
    assert p.prepared.count(1.) == 1
    assert polishing['max_iterations'] == 40 and polishing['active_c_minus_tol'] == 3e-4
    assert 'c_minus_tol' not in polishing
    assert p.squeeze.combined_correction.coupling_optimizer.c_minus_tol == 3e-4
    assert polishing['orbit_corrector_strength_weight'] == endpoint['orbit_corrector_strength_weight']
    assert polishing['orbit_only_if_needed']
    assert not any(call.get('orbit_only_if_needed', False) for call in p.corrections[:-1])
    assert 'max_orbit_failures' not in polishing and 'max_consecutive_orbit_failures' not in polishing
    assert result.report['polishing'] is p.squeeze.polishing_result.report
    assert result.report['status'] == ('completed' if status == 'converged' else 'polishing_incomplete')
    assert result.report['nominal_reached']
    assert result.report['metrics']['on_momentum_ready'] == (ready and abs(c_minus) < 3e-4)
    assert result.report['metrics']['coupling']['c_minus'] == c_minus
    assert result.twiss is p.squeeze.polishing_result.twiss
    assert p.line.values['skew'] == p.before_polishing['skew'] + 1.


@pytest.mark.parametrize('error', [KeyboardInterrupt, ValueError, KeyError])
def test_polishing_exception_propagates_without_workflow_rollback(problem, error):
    p = problem
    p.c_minus = .001
    p.polishing_error = error
    with pytest.raises(error):
        run_global_stages(p.squeeze)
    assert p.line.values['skew'] == p.before_polishing['skew'] + 1.
    assert p.squeeze.combined_correction.coupling_optimizer.c_minus_tol == 3e-4
    assert p.squeeze.beta_star_scale == 1.


def test_polishing_interruption_report_propagates(problem):
    p = problem
    p.c_minus = .001
    p.polishing_status = 'interrupted'
    with pytest.raises(KeyboardInterrupt):
        run_global_stages(p.squeeze)
    assert p.squeeze.accepted_twiss is p.squeeze.polishing_result.twiss
    assert p.line.values['skew'] == p.before_polishing['skew'] + 1.


def test_polishing_uses_combined_correction_even_when_already_at_target(problem):
    p = problem
    result = run_global_stages(p.squeeze)
    assert result.report['polishing']['status'] == 'converged'
    assert p.squeeze.polishing_result is not None
    assert p.corrections[-1]['active_c_minus_tol'] == 3e-4
    assert p.line.values == p.before_polishing


@pytest.mark.parametrize('beta_star_scale', [5., 1.])
def test_chromaticity_enabled_for_squeeze_and_final_refinement(problem, beta_star_scale):
    p = problem
    run_global_stages(p.squeeze, beta_star_scale=beta_star_scale)
    assert not p.corrections[0]['chromaticity_enabled']
    assert all(c['chromaticity_enabled'] for c in p.corrections[1:])
    assert p.squeeze.report['chromaticity_checked']
    assert p.squeeze.report['squeeze_chromaticity_checked'] == (beta_star_scale > 1.)


def test_final_refinement_requires_chromaticity_too(problem):
    p = problem
    p.final_chromaticity_target_met = False
    result = run_global_stages(p.squeeze)
    assert result.report['status'] == 'polishing_incomplete'
    assert result.report['metrics']['on_momentum_ready']
    assert not result.report['metrics']['chromaticity_target_met']
    assert not result.report['metrics']['all_targets_met']


def test_failed_chromaticity_rejects_destination_and_restores_family_trims(problem):
    p = problem
    p.mode = 'reject_chromaticity'
    with pytest.raises(RuntimeError, match='Beta squeeze failed'):
        run_global_stages(p.squeeze)
    assert p.line.values == p.input_values
    assert all(not attempt['accepted'] for attempt in p.squeeze.squeeze_history)
    assert all(attempt['correction']['on_momentum_ready'] for attempt in p.squeeze.squeeze_history)


def attach_cache(problem, points):
    from response_cache import OpticsResponseCache
    cache = OpticsResponseCache.__new__(OpticsResponseCache)
    cache.beta_star_scales = np.array(points)
    requested = []
    def responses(beta):
        requested.append(beta)
        return SimpleNamespace(reference=SimpleNamespace(factor=beta)) if beta in points else None
    cache.at = responses
    problem.squeeze.response_cache = cache
    return requested


def test_cache_snaps_adaptive_proposals_instead_of_visiting_every_point(problem):
    p = problem
    requested = attach_cache(p, [5., 4.4, 3.6, 2.7, 2.2, 1.])
    result = run_global_stages(p.squeeze)
    attempts = result.report['attempts']
    assert [t['to_factor'] for t in attempts] == [3.6, 2.2, 1.]
    assert requested == [5., 3.6, 2.2, 1.]
    assert attempts[0]['log_step'] == pytest.approx(np.log(5./3.6))
    assert result.report['status'] == 'completed'


def test_failed_cached_destination_is_eligible_after_intermediate_acceptance(problem):
    p = problem
    p.mode = 'first_reject'
    requested = attach_cache(p, [5., 4.4, 3.6, 2.7, 2.2, 1.])
    result = run_global_stages(p.squeeze)
    first, second, third, *rest = result.report['attempts']
    assert not first['accepted'] and second['accepted'] and third['accepted']
    assert [t['to_factor'] for t in (first, second, third)] == [3.6, 4.4, 3.6]
    assert third['from_factor'] == 4.4
    assert requested[:4] == [5., 3.6, 4.4, 3.6]
    assert result.report['status'] == 'completed'


def test_cache_miss_keeps_the_continuous_target_including_at_startup(problem):
    p = problem
    requested = attach_cache(p, [2., 1.])
    result = run_global_stages(p.squeeze)
    assert requested[0] == 5.
    assert result.report['attempts'][0]['to_factor'] == pytest.approx(3.5)
    assert result.report['status'] == 'completed'


def test_cache_does_not_repeat_failed_snap_and_still_obeys_minimum_step(problem):
    p = problem
    p.mode = 'reject'
    attach_cache(p, [5., 4.5, 1.])
    with pytest.raises(RuntimeError, match='below the minimum'):
        run_global_stages(p.squeeze)
    attempts = p.squeeze.squeeze_history
    targets = [t['to_factor'] for t in attempts]
    assert targets[0] == pytest.approx(3.5)
    assert targets[1] == 4.5
    assert targets[2] == pytest.approx(np.sqrt(5.*4.5))
    assert len(set(targets)) == len(targets)
    assert p.line.values == p.input_values
