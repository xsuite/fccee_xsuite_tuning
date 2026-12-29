"""Cached-only fitting, guard enforcement and transactional retention."""
from types import SimpleNamespace
import numpy as np
import pytest
from measurement_helpers import SyntheticIPFeedback
import xtrack as xt
from fccee_tuning.corrections import corr_chromatic_optics as normal
from fccee_tuning.responses import ip_references as refs
from fccee_tuning.commissioning.commissioning_settings import IPSettings
from fccee_tuning.responses.ip_references import IPReference
from fccee_tuning.corrections.constraints import constrained_step
from fccee_tuning.progress_log import report_json


def test_masked_objective_still_enforces_excluded_guard_rows():
    matrix=np.array([[1.],[2.]])
    vector=np.array([2.,0.])
    groups=[dict(indices=np.array([1]),center=np.array([0.]),radius=1.)]
    step,result=constrained_step(matrix,vector,np.zeros(1),vector,groups,
        fit=np.array([True,False]), ridge=.03, bounds=[(-20.,20.)], row_weights=np.ones(2), nonlinear={})
    assert result['success']
    assert step[0]==pytest.approx(-.5,abs=1e-6)
    assert abs((vector+matrix@step)[1])<=1+1e-6


def test_smooth_constraints_at_zero_and_empty_constraints():
    for groups in ([],[dict(indices=np.array([0,1]),center=np.zeros(2),radius=.5)]):
        step,result=constrained_step(np.eye(2),np.array([1.,1.]),np.zeros(2),np.zeros(2),groups,
            fit=None, ridge=.03, bounds=[(-20.,20.)]*2, row_weights=np.ones(2), nonlinear={})
        assert result['success']
        assert np.all(np.isfinite(step))
        if groups:assert np.linalg.norm(step)<=.5+1e-6


def test_missing_normal_cache_never_builds_on_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(refs, 'chromatic_optics_directory', lambda *a: (tmp_path, {}))
    monkeypatch.setattr(refs, 'nominal_ip_line', lambda **kwargs: pytest.fail('Unexpected nominal machine'))
    with pytest.raises(FileNotFoundError, match='100d_prepare_off_momentum_responses'):
        refs.load_chromatic_optics_references(tmp_path, normal.ChromaticOpticsSettings(), IPSettings(), None)


def test_normal_offsets_follow_sawtooth():
    evaluation=object.__new__(normal.MultiMomentumMeasurement)
    evaluation.momentum_offsets = (-.003, .003)
    evaluation.line=SimpleNamespace(twiss=lambda **kw:kw['delta0'])
    evaluation.reference=SimpleNamespace(twiss_kwargs=dict(steps_R_matrix={}, delta0=.0017, radiation_method='kick_as_co'))
    result=evaluation.off_momentum_twiss(
        starting_twiss=SimpleNamespace(delta=[.0019], particle_on_co=None))
    np.testing.assert_allclose(list(result.values()),[-.0013,.0047])


def test_validation_starts_from_nearest_fit_orbit_and_keeps_requested_offsets():
    def twiss(d):
        return xt.Table(dict(name=np.array(['bpm']), qx=2., qy=3., c_minus=0.,
                             dy=np.array([0.]), delta=np.array([d])), col_names=['name', 'dy', 'delta'])

    calls = []
    def off(starting_twiss, *, offsets, line):
        assert line is checkpoint
        d, = offsets
        calls.append((starting_twiss.delta[0], d))
        if d == .009:
            raise xt.twiss.ClosedOrbitSearchError()
        return {d: twiss(d)}

    settings = normal.ChromaticOpticsSettings()
    from fccee_tuning.corrections.measurement import Acquisition, ChromaticOpticsReading
    checkpoint = object()
    tables = {d: twiss(d) for d in (0., *settings.momentum_offsets)}
    scan = Acquisition(tables[0.])
    scan.line = checkpoint
    scan.off_momentum_acquisitions = {d: Acquisition(tables[d]) for d in settings.momentum_offsets}
    measured = ChromaticOpticsReading(scan, SimpleNamespace(read=lambda acquisition: acquisition))
    measurement = object.__new__(normal.MultiMomentumMeasurement)
    measurement.off_momentum_twiss = off
    ev = SimpleNamespace(line=object(), settings=settings, measurement=measurement, reference=SimpleNamespace(bpm_indices=[0]))
    rows = normal.ChromaticOpticsCorrection.validation_grid(ev, measured)
    assert calls == [(-.006, -.009), (-.006, -.008), (.006, .008), (.006, .009)]
    assert len(rows) == 9
    assert [k for k, row in rows.items() if 'error' in row] == ['+0.0090']
    assert 'ClosedOrbitSearchError' in rows['+0.0090']['error']


def test_nonfinite_diagnostic_is_saved_without_losing_failure_details():
    import json
    data=report_json({'settings':{'bound':1.},'trials':[{'objective':np.inf}],
        'metrics':{'x':np.array([np.nan,1.])}})
    assert json.loads(json.dumps(data,allow_nan=False))==dict(
        settings=dict(bound=1.),trials=[dict(objective=None)],metrics=dict(x=[None,1.]))


def test_101_missing_normal_cache_stops_before_installing_errors(tmp_path,monkeypatch):
    from fccee_tuning.commissioning import commissioning_run as workflow
    def missing(*a,**kw):
        assert a[-1] == 'clean'
        raise FileNotFoundError('Run 100d_prepare_off_momentum_responses.py first')
    def forbidden(*a,**kw):pytest.fail('Must not start a seed before checking cache availability')
    monkeypatch.setattr(workflow,'load_ip_references',lambda *a, **kw: ('clean', {}, {}))
    monkeypatch.setattr(workflow,'load_chromatic_optics_references',missing)
    monkeypatch.setattr(workflow,'prepare_machine',forbidden)
    monkeypatch.setattr(workflow,'start_progress_log',lambda *a,**kw:None)
    config=workflow.CommissioningRunConfig(seed=123,reference_dir=tmp_path,output_dir=tmp_path/'out')
    with pytest.raises(FileNotFoundError,match='100d_prepare'):
        workflow.run_commissioning(config)


def normal_machine(tmp_path, monkeypatch):
    quad = 'qf1al.1.p'
    line = xt.Line(elements={quad: xt.Quadrupole(length=.001)})
    line.set(['trim', 'feedback'], [0., 0.])
    line.metadata['commissioning'] = dict(fixed_taper_sha256='taper')
    line.metadata['correction_knobs'] = dict(optics=dict(knobs=['trim'], quadrupoles=[quad]))
    (tmp_path/'reference.json').write_text('{"reference_sha256": "ref"}')

    def twiss(*, delta0=0., **kwargs):
        names = np.array(['bpm1', 'ipa', 'ipd', 'ipg', 'ipj', 'bpm2', quad])
        data = dict(name=names, delta=np.full(len(names), delta0), qx=2., qy=3., qs=.01, particle_on_co=None,
                    c_minus=0., c_minus_re_0=0., c_minus_im_0=0.)
        for key in ('x', 'y', 'alfx', 'alfy', 'dy', 'dpy', 'mux', 'muy'):
            data[key] = np.zeros(len(names))
        for key in ('f1001', 'f1010'):
            data[key] = np.zeros(len(names), complex)
        for key in ('betx', 'bety'):
            data[key] = np.ones(len(names))
        data['dx'] = np.full(len(names), delta0 * line['trim'])
        return xt.Table(data, col_names=[key for key, val in data.items() if np.ndim(val)])

    monkeypatch.setattr(line, 'twiss', twiss)
    reference = IPReference(twiss(), tmp_path, {.003: twiss(delta0=.003)})
    feedback = SyntheticIPFeedback(names=['feedback'], incoming_twiss=twiss(), reset=lambda: None,
                               correct=lambda: (twiss(), []))
    return line, reference, feedback


def test_normal_targets_and_constraints_read_their_own_offsets(tmp_path, monkeypatch):
    line, reference, feedback = normal_machine(tmp_path, monkeypatch)
    settings = normal.ChromaticOpticsSettings(momentum_offsets=(-.003, .003))
    correction = normal.ChromaticOpticsCorrection(line, reference, feedback, settings, IPSettings(), nominal=True)
    assert correction.reference_reading is correction.initial_reading
    assert reference.off_momentum_twiss[.003] is correction.initial_reading[.003].twiss
    line['trim'] = .25
    reading = correction.measure()
    for d in settings.momentum_offsets:
        reading[d].dy[reference.bpm_indices] = d
    targets = {t.tag: t for t in correction.optimizer.targets}
    for d in settings.momentum_offsets:
        prefix = f'off_{d:+.4f}_'
        np.testing.assert_allclose(targets[prefix+'dx'].tar(reading), .25*d)
        np.testing.assert_allclose(targets[prefix+'dy'].tar(reading), d)


def test_normal_initial_scan_uses_incoming_beta_and_reuses_offsets(tmp_path, monkeypatch):
    line, reference, feedback = normal_machine(tmp_path, monkeypatch)
    settings = normal.ChromaticOpticsSettings(momentum_offsets=(.003,))
    feedback.incoming_twiss.betx[reference.bpm_indices] = [1.2, 1.3]
    feedback.incoming_twiss.bety[reference.bpm_indices] = [.9, 1.1]
    feedback.incoming_twiss.dx[reference.bpm_indices] = [-.002, .002]
    feedback.incoming_twiss['qx'] = 2.002
    feedback.incoming_twiss['qy'] = 2.996
    feedback.incoming_twiss.f1001[reference.bpm_indices] = [1e-4+2e-4j, 3e-4-4e-4j]
    off = {.003: line.twiss(delta0=.003)}
    monkeypatch.setattr(line, 'twiss', lambda **kw: pytest.fail('Unexpected Twiss'))
    monkeypatch.setattr(feedback, 'correct', lambda: pytest.fail('Unexpected feedback'))

    correction = normal.ChromaticOpticsCorrection(line, reference, feedback, settings, IPSettings(), incoming_off_momentum_twiss=off)
    assert correction.initial_reading is correction.retained_reading
    assert correction.optimizer.reference_twiss is feedback.incoming_twiss
    assert correction.initial_reading[0.].twiss is feedback.incoming_twiss
    assert correction.initial_reading[0.] is not feedback.incoming_twiss
    assert correction.initial_reading[.003].twiss is off[.003]
    np.testing.assert_array_equal(correction.reference_reading[0.].betx[reference.bpm_indices], [1., 1.])
    targets = {t.tag: t for t in correction.targets}
    np.testing.assert_allclose(targets['bpm_log_betx'].value, np.log([1.2, 1.3]))
    np.testing.assert_allclose(targets['bpm_f1001_real'].value, [1e-4, 3e-4])
    np.testing.assert_allclose(targets['bpm_f1001_imag'].value, [2e-4, -4e-4])
    bound = correction.optimizer.constraints['bpm_log_betx']
    np.testing.assert_allclose(bound.center, np.log([1.2, 1.3]))

    # The plotted center uses clean optics even when all preservation changes are zero.
    metrics = correction.metrics()
    assert set(metrics['off_momentum']) == {'+0.0030'}
    assert metrics['beta_error_rms'] == pytest.approx(dict(betx=np.sqrt(.065), bety=.1))
    assert metrics['dx_error_rms_m'] == pytest.approx(.002)
    assert metrics['tune_errors'] == pytest.approx([.002, -.004])
    assert metrics['phase_error_rms'] == pytest.approx(dict(x=.002/np.sqrt(2), y=.004/np.sqrt(2)))
    assert metrics['beta_change_rms'] == dict(betx=0., bety=0.)
    assert metrics['phase_change_rms'] == dict(x=0., y=0.)
    assert metrics['dx_change_rms_m'] == metrics['tune_change'] == 0.

    reference.off_momentum_twiss = {-.003: off[.003]}
    with pytest.raises(ValueError, match='Nominal off-momentum reference offsets'):
        normal.ChromaticOpticsCorrection(line, reference, feedback, settings, IPSettings(), incoming_off_momentum_twiss=off)


def test_optics_growth_limits_stay_at_initial_after_accepting_a_step(tmp_path, monkeypatch):
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingSettings

    line, reference, feedback = normal_machine(tmp_path, monkeypatch)
    settings = normal.ChromaticOpticsSettings(momentum_offsets=(.003,))
    ip = IPSettings(momentum_offsets=settings.momentum_offsets)
    skew_settings = ChromaticDyAndCouplingSettings()
    feedback.settings = skew_settings.feedback
    feedback.errors = lambda tw: dict(x=0., y=0.)

    def offset_twiss(dy, beta_error):
        twiss = line.twiss(delta0=.003)
        twiss.dy[reference.bpm_indices] = dy
        twiss.betx[reference.bpm_indices] = 1. + beta_error
        return {.003: twiss}

    correction = normal.ChromaticOpticsCorrection(
        line=line, reference=reference, feedback=feedback, settings=settings, ip_settings=ip,
        incoming_off_momentum_twiss=offset_twiss(dy=.005, beta_error=.04))
    correction.skew_settings = skew_settings
    correction.waist = correction.metrics()
    correction.incoming_ip_issues = correction.check_goals(absolute_ip_only=True)

    def reading(dy, beta_error):
        acquisition = correction.measurement.scan(
            on_momentum_twiss=feedback.incoming_twiss, off_momentum_twiss=offset_twiss(dy=dy, beta_error=beta_error))
        return correction.measurement.read(acquisition=acquisition)

    correction.retain(reading=reading(dy=.0059, beta_error=.043))
    assert correction.check_goals() == []
    # Both values would pass if the last accepted step had moved the limits.
    trial = reading(dy=.0061, beta_error=.045)
    assert correction.check_goals(reading=trial, absolute_ip_only=True) == []
    issues = correction.check_goals(reading=trial)
    assert [(i['observable'], i['delta']) for i in issues] == [('off_dy_growth', .003), ('off_betx_growth', .003)]


def test_chromatic_optics_replays_retained_readings(tmp_path, monkeypatch):
    line, reference, feedback = normal_machine(tmp_path, monkeypatch)
    twiss = line.twiss
    settings = normal.ChromaticOpticsSettings(momentum_offsets=(.003,))
    off = {.003: twiss(delta0=.003)}
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingSettings
    fit = ChromaticDyAndCouplingSettings()
    feedback.settings = fit.feedback
    feedback.errors = lambda tw: dict(x=0., y=0.)
    ip = IPSettings(momentum_offsets=settings.momentum_offsets)
    with monkeypatch.context() as patch:
        patch.setattr(line, 'twiss', lambda **kw: pytest.fail('Unexpected initial Twiss'))
        with pytest.raises(ValueError, match='Incoming off-momentum offsets'):
            normal.ChromaticOpticsCorrection(line, reference, feedback, settings, IPSettings(), incoming_off_momentum_twiss={})
        correction = normal.ChromaticOpticsCorrection(
            line, reference, feedback, settings, IPSettings(), incoming_off_momentum_twiss=off)
    assert correction.initial_reading.twiss is feedback.incoming_twiss
    assert correction.initial_reading.acquisition.off_momentum_acquisitions[.003].twiss is off[.003]
    np.testing.assert_array_equal(correction.initial_reading.acquisition.knob_values, [0.])
    measurement = correction.measurement
    calls = []

    def shift(data):
        calls.append(True)
        data['dmux'] += len(calls)*1e-5 if len(calls) <= 2 else 1e-3

    monkeypatch.setattr(measurement.optics_measurement.phase_measurement, '_apply_noise', shift)
    resets = []
    monkeypatch.setattr(feedback, 'reset', lambda: resets.append(line['trim']))
    column = refs.measure_chromatic_columns(correction, slice(None))[:, 0]
    # The two probes and the final set() each reset before installing the trims.
    assert len(resets) == 3
    assert not calls
    correction = normal.build_chromatic_optics_correction(
        line, reference, feedback, settings, ip,
        response=dict(matrix=column[:, None]), response_spec=correction.response_spec,
        waist=correction.metrics(correction.initial_reading), skew_settings=fit, incoming_off_momentum_twiss=off)
    measurement, opt = correction.measurement, correction.optimizer
    monkeypatch.setattr(measurement.optics_measurement.phase_measurement, '_apply_noise', shift)

    # Same optics, different trims. Only the checkpoint's knob penalty changes.
    initial = correction.initial_reading
    checkpoint = xt.Line()
    checkpoint.set(['trim', 'feedback'], [.75, .01])
    with monkeypatch.context() as patch:
        patch.setattr('fccee_tuning.machine.machine_preparation.load_correction_line',
                      lambda *a, **kw: checkpoint)
        patch.setattr('fccee_tuning.corrections.measurement.ip_twiss', lambda line, reference: line.twiss())
        patch.setattr(checkpoint, 'twiss', twiss)
        patch.setattr(line, 'twiss', lambda **kw: pytest.fail('Unexpected live Twiss'))
        patch.setattr(feedback, 'correct', lambda: pytest.fail('Unexpected feedback'))
        saved = measurement.measure_checkpoint('candidate.json.gz')
        grid = correction.validation_grid(saved)
    assert len(grid) == len(settings.validation_offsets)
    assert all('error' not in row for row in grid.values())
    np.testing.assert_array_equal(saved.acquisition.knob_values, [.75])
    np.testing.assert_array_equal(saved.acquisition.feedback_values, [.01])
    assert correction.objective(saved) - correction.objective(initial) == pytest.approx(.03**2 * .75**2)
    assert correction.retained_reading is correction.initial_reading is initial
    assert not calls

    # Binding keeps each physical limit intact, including vector bounds and norms.
    for declared, bound in zip(correction.constraints, opt.constraints, strict=True):
        assert (bound.tag, bound.kind) == (declared.tag, declared.kind)
        np.testing.assert_array_equal(bound.center, np.broadcast_to(declared.center, bound.indices.shape))
        np.testing.assert_array_equal(bound.limit, np.broadcast_to(declared.limit, np.shape(bound.limit)))
        assert [t.tar for t in bound.targets] == [t.tar for t in declared.targets]
    np.testing.assert_array_equal(opt.response.matrix[:, 0], column)
    assert opt.n_rows > opt.n_objectives > len(correction.targets)
    # Keep the guard scales reproducible even though these rows have no fit cost.
    norm = reference.bpm_norm
    for key, scale in [('cminus', .001), ('dy', .003*norm), ('log_betx', .01*norm), ('log_bety', .01*norm)]:
        constraint = opt.constraints['off_+0.0030_'+key]
        assert np.all(constraint.indices >= opt.n_objectives)
        assert constraint.targets[0].weight == 1/scale
    assert correction.response_spec['units'] == 'physical'
    np.testing.assert_allclose(opt.response['off_+0.0030_dx'][:, 0], .003)
    line.set(['trim', 'feedback'], [.25, .02])
    measured = measurement.measure()
    acquisition = measured.acquisition
    assert measured[.003]['dx', 'bpm1'] == .003 * .25
    assert measured[0.]['dmux', 'bpm1'] == 1e-5
    assert measurement.read(acquisition)[.003]['dmux', 'bpm1'] == 2e-5
    assert len(calls) == 2
    assert not hasattr(measured, 'value')
    assert opt.response_values(measured)[0] == measured[0.].qx
    target = opt.targets[r'off_\+0\.0030_phase_x']
    np.testing.assert_allclose(target.tar(measured), [2e-5, 2. + 2e-5])
    np.testing.assert_allclose(target.tar(measured) - target.value, 2e-5)
    metrics = opt.compute_metrics(measured)
    assert metrics['phase_error_rms']['x'] == pytest.approx(1e-5)
    assert metrics['off_momentum']['+0.0030']['phase_error_rms']['x'] == pytest.approx(2e-5)
    assert opt.goal(measured)
    step = correction.correction_direction(measured)
    assert step[0] == pytest.approx(-.25)

    line.set(['trim', 'feedback'], [2., 1.])
    correction.retain(correction.measure())
    assert opt.compute_metrics(correction.retained_reading) != metrics
    assert not opt.goal(correction.retained_reading)
    monkeypatch.setattr(line, 'twiss', lambda **kw: pytest.fail('Unexpected Twiss'))
    monkeypatch.setattr(opt.vary[0], 'container', {})
    assert opt.compute_metrics(measured) is metrics
    assert opt.goal(measured)
    np.testing.assert_array_equal(correction.correction_direction(measured), step)
    r = np.concatenate([(np.asarray(t.tar(measured)) - t.value) * t.weight
                        for t in opt.targets[:len(correction.targets)]])
    weights = [v.weight for v in correction.vary]
    total = (acquisition.knob_values - correction.initial_reading.acquisition.knob_values) / weights
    assert correction.objective(measured) == pytest.approx(r @ r + .03**2 * (total @ total))
    other = correction.retained_reading
    assert correction.is_accepted(measured, other) is True
    assert correction.is_accepted(measured, measured) is False
    with monkeypatch.context() as patch:
        patch.setattr(correction, 'check_goals', lambda candidate: [dict(observable='dx_change_rms_m', delta=0.)])
        keep, info = correction.is_accepted(measured, other, return_info=True)
        assert not keep and info['failures'][0]['observable'] == 'dx_change_rms_m'
        assert info['metrics'] is metrics
        assert info['objective'] == correction.objective(measured)
    assert correction.retained_reading is other
    assert len(calls) == 4
    retained = correction.retained_reading
    correction.restore(acquisition)
    assert len(resets) == 3
    assert correction.retained_reading is retained
    correction.retain(measured)
    assert correction.initial_reading is initial
    assert correction.initial_reading[.003]['dx', 'bpm1'] == 0.
    assert correction.reference_reading[.003] is not initial[.003]
    assert correction.twiss is acquisition.twiss
    assert correction.retained_reading.off_momentum_twiss[.003] is acquisition.off_momentum_acquisitions[.003].twiss
    assert correction.retained_reading.acquisition.feedback_history is acquisition.feedback_history
    assert len(calls) == 4
    np.testing.assert_array_equal(line.get(['trim', 'feedback']), [.25, .02])


@pytest.fixture
def normal_fit(tmp_path, monkeypatch):
    """A one-step normal fit with a linear measurement and an actual optimizer."""
    left_quad, right_quad = 'qf1al.1.p', 'qd2r.1.p'
    line = xt.Line(elements={left_quad: SimpleNamespace(length=.001),
                             right_quad: SimpleNamespace(length=.0005)})
    line.set(['left', 'right'], [0., 0.])
    line.metadata['commissioning'] = dict(fixed_taper_sha256='taper')
    line.metadata['correction_knobs'] = dict(optics=dict(knobs=['left'], quadrupoles=[left_quad]))
    (tmp_path/'reference.json').write_text('{"reference_sha256": "ref"}')
    probes = []
    names = np.array(['bpm', 'ip', left_quad, right_quad])

    def twiss():
        left, right = line.get(['left', 'right'])
        probes.append((left, right))
        data = {k: np.zeros(len(names)) for k in
                ('x', 'y', 'dx', 'dy', 'dpy', 'alfx', 'alfy', 'mux', 'muy', 'dmux', 'dmuy')}
        data.update(name=names, betx=np.ones(len(names)), bety=np.ones(len(names)),
                    f1001=np.zeros(len(names), complex), f1010=np.zeros(len(names), complex))
        return xt.Table(dict(data, qx=2., qy=3., c_minus=0., c_minus_re_0=0., c_minus_im_0=0.,
                             error=left-2., guard=10.+2*left, extra=left+1.+right), col_names=list(data))

    reference = SimpleNamespace(twiss=twiss(), bpm_indices=[0], ip_indices=[1], bpm_norm=1.,
        reference_dir=tmp_path, twiss_kwargs=dict(radiation_method='kick_as_co', delta0=0.))
    settings = normal.ChromaticOpticsSettings(momentum_offsets=(.003,), max_iterations=1)
    ip = IPSettings()
    line['feedback'] = 0.
    feedback = SyntheticIPFeedback(incoming_twiss=twiss(), names=['feedback'], reset=lambda: None,
                               correct=lambda: (twiss(), []))
    monkeypatch.setattr('fccee_tuning.corrections.measurement.IPOpticsMeasurement', lambda *a, **kw: SimpleNamespace(
        reference_twiss=reference.twiss, read=lambda acquisition: acquisition.twiss,
        from_twiss=lambda twiss, **kw: twiss))
    monkeypatch.setattr(refs, 'nominal_ip_line', lambda **kwargs: (line, reference))
    monkeypatch.setattr(refs, 'nominal_feedback', lambda **kwargs: feedback)
    monkeypatch.setattr(normal.MultiMomentumMeasurement, 'off_momentum_twiss', lambda self, starting_twiss, **kw: {.003: starting_twiss})
    monkeypatch.setattr(normal.ChromaticOpticsCorrection, 'metrics', lambda ev, reading=None: {})
    monkeypatch.setattr(normal.ChromaticOpticsCorrection, 'check_goals',
                        lambda ev, reading=None, *, absolute_ip_only=False: [])

    def measure(ev, *args, **kwargs):
        return refs.measure_chromatic_columns(ev, slice(None))

    monkeypatch.setattr(refs, '_prepare_optics_matrix', measure)
    monkeypatch.setattr(refs, 'chromatic_optics_directory', lambda *a: (tmp_path, {}))

    # Substitute the small linear problem at the point where 100d and 101 bind the rows.
    def error_only(target):
        return [target(lambda t: t[0.]['error'], 0., tag='error')], []

    problem = SimpleNamespace(declare=error_only, line=line, probes=probes, feedback=feedback, twiss=twiss)
    init = normal.CorrectionOptimizer.__init__

    def bind_rows(optimizer, *, targets, constraints, action_results, **kwargs):
        measurement, = action_results
        targets[:], constraints[:] = problem.declare(measurement.target)
        init(optimizer, targets=targets, constraints=constraints, action_results=action_results, **kwargs)

    monkeypatch.setattr(normal.CorrectionOptimizer, '__init__', bind_rows)

    def prepare():
        line.set(['left', 'right'], [0., 0.])
        return refs.prepare_chromatic_optics_responses(
            tmp_path, settings=settings, ip_settings=ip)

    def correct(response_spec, response):
        ev = normal.build_chromatic_optics_correction(
            line, reference, feedback, settings, ip, response=response, response_spec=response_spec,
            waist=None, skew_settings=None)
        assert ev.response_spec == response_spec
        reported = []
        result = ev.correct(report=reported.append)
        assert result is ev.result
        assert reported == ev.history
        assert ev.history[-1]['objective'] == result['objective']
        assert result['attempts'] == ev.iterations_attempted == len(ev.history)
        assert result['accepted_steps'] == sum(row['accepted'] for row in ev.history)
        assert result['objective'] == ev.objective(ev.retained_reading)
        np.testing.assert_array_equal(line.get(ev.knobs), ev.retained_knobs)
        return ev, result

    problem.prepare, problem.correct = prepare, correct
    return problem


def test_normal_failed_solve_restores_without_trials(normal_fit, monkeypatch):
    def fail_solve(optimizer, *, action_results, max_scaled_step, return_info, **options):
        assert max_scaled_step == 20. and return_info
        measured, = action_results
        np.testing.assert_array_equal(options['knob_values'], measured.acquisition.knob_values)
        normal_fit.line.set(['left', 'feedback'], [1., 2.])
        return np.array([1.]), dict(success=False, message='infeasible')

    monkeypatch.setattr(normal.CorrectionOptimizer, 'compute_constrained_lstsq_step', fail_solve)
    failed, result = normal_fit.correct(*normal_fit.prepare())
    assert result['stop_reason'] == 'solver_failed'
    assert result['attempts'] == 1 and result['accepted_steps'] == 0
    assert failed.direction is None and failed.last_trial is None
    assert failed.history[0]['trials'] == []
    assert failed.history[0]['solver']['message'] == 'infeasible'
    np.testing.assert_array_equal(normal_fit.line.get(['left', 'feedback']), [0., 0.])


def test_normal_direction_rejects_infeasible_and_nonfinite_steps(normal_fit, monkeypatch):
    correction, _ = normal_fit.correct(*normal_fit.prepare())
    info = dict(success=False)
    monkeypatch.setattr(correction.optimizer, 'compute_constrained_lstsq_step',
                        lambda **kw: (np.array([np.nan]), info))
    assert correction.correction_direction(correction.retained_reading, return_info=True) == (None, info)
    with pytest.raises(RuntimeError, match='No feasible'):
        correction.correction_direction(correction.retained_reading)
    info['success'] = True
    for return_info in (False, True):
        with pytest.raises(ValueError, match='Non-finite correction direction'):
            correction.correction_direction(correction.retained_reading, return_info=return_info)


def test_normal_keeps_first_gain_passing_measured_checks(normal_fit, monkeypatch):
    response_spec, response = normal_fit.prepare()

    def check_goals(correction, reading, *, absolute_ip_only=False):
        if absolute_ip_only:
            return []
        # The full step has the lowest cost but exceeds the measured limit.
        return [dict(observable='guard', delta=0.)] if reading[0.]['guard'] > 12. else []

    monkeypatch.setattr(normal.ChromaticOpticsCorrection, 'check_goals', check_goals)
    correction, result = normal_fit.correct(response_spec=response_spec, response=response)
    assert result['accepted_steps'] == 1
    full, half = correction.history[0]['trials']
    assert full['objective'] < half['objective'] < result['initial_objective']
    assert full['gain'] == 1. and not full['accepted'] and full['failures']
    assert half['gain'] == .5 and half['accepted'] and not half['failures']
    assert result['objective'] == half['objective']
    assert normal_fit.line['left'] == pytest.approx(1./1.0009)


def test_normal_rejected_gains_restore_feedback_without_remeasurement(normal_fit, monkeypatch):
    response_spec, response = normal_fit.prepare()
    line = normal_fit.line
    acquisitions = []

    def run_feedback():
        acquisitions.append(line['left'])
        line['feedback'] = len(acquisitions)
        return normal_fit.twiss(), [len(acquisitions)]

    monkeypatch.setattr(normal_fit.feedback, 'correct', run_feedback)
    def check_goals(correction, reading, *, absolute_ip_only=False):
        if absolute_ip_only or reading[0.]['error'] == -2.:
            return []
        return [dict(observable='guard', delta=0.)]

    monkeypatch.setattr(normal.ChromaticOpticsCorrection, 'check_goals', check_goals)
    ev, rejected = normal_fit.correct(response_spec=response_spec, response=response)
    assert rejected['stop_reason'] == 'no_improving_trial'
    assert rejected['accepted_steps'] == 0 and len(acquisitions) == 6
    assert [t['gain'] for t in ev.history[0]['trials']] == list(normal.IP_GAINS)
    assert ev.history[0]['acceptance_failures'] == []
    assert line['feedback'] == 1 and ev.retained_reading.acquisition.feedback_history == [1]
    assert ev.retained_reading[0.]['error'] == -2.


def test_chromatic_optics_declarations_drive_probes_and_correction(normal_fit, monkeypatch):
    from fccee_tuning.corrections.constraints import Constraint

    prepare, correct = normal_fit.prepare, normal_fit.correct
    line, probes = normal_fit.line, normal_fit.probes
    original, response = prepare()
    assert probes[-2:] == [(.25, 0.), (-.25, 0.)]
    np.testing.assert_array_equal(response['matrix'], [[1.]])
    ev, first = correct(original, response)
    assert ev.retained_knobs[0] == pytest.approx(2./1.0009)
    assert first['stop_reason'] == 'iteration_limit'
    assert ev.history[0]['accepted_steps'] == 1

    # A constraint-only reading follows the objective in both the cache and optimizer.
    error_only = normal_fit.declare

    def with_guard(target):
        targets, _ = error_only(target)
        guard = target(lambda t: t[0.]['guard'], None, tag='guard')
        return targets, [Constraint.norm(guard, center=10., limit=2., tag='guard')]

    normal_fit.declare = with_guard
    with pytest.raises(ValueError, match='blocks'):
        correct(original, response)
    guarded, response = prepare()
    np.testing.assert_array_equal(response['matrix'], [[1.], [2.]])
    ev, result = correct(guarded, response)
    assert list(ev.optimizer.response.rows) == ['error', 'guard']
    assert ev.optimizer.n_objectives == 1
    np.testing.assert_array_equal(ev.optimizer.response_values(ev.initial_reading), [-2., 10.])
    assert result['initial_objective'] == first['initial_objective'] == 4.
    assert ev.retained_knobs[0] == pytest.approx(1.)
    assert result['objective'] == pytest.approx(1.0009)

    def expanded_fit(target):
        targets, constraints = with_guard(target)
        targets.insert(0, target(lambda t: t[0.]['extra'], 0., weight=2., tag='extra'))
        return targets, constraints

    normal_fit.declare = expanded_fit
    expanded, response = prepare()
    np.testing.assert_array_equal(response['matrix'], [[1.], [1.], [2.]])
    ev, result = correct(expanded, response)
    assert result['initial_objective'] == 8.
    assert ev.retained_knobs[0] == pytest.approx(-2./5.0009)

    # Share an objective with its constraint and insert a second physical knob.
    def shared_fit(target):
        guard = target(lambda t: t[0.]['guard'], 10., tag='guard')
        extra = target(lambda t: t[0.]['extra'], 0., weight=2., tag='extra')
        return [guard, extra], [Constraint.norm(guard, center=10., limit=2., tag='guard')]

    normal_fit.declare = shared_fit
    line.metadata['correction_knobs']['optics'] = dict(
        knobs=['right', 'left'], quadrupoles=['qd2r.1.p', 'qf1al.1.p'])
    response_spec, response = prepare()
    assert response_spec['knobs'] == ['right', 'left']
    assert response_spec['probe_steps'] == [.5, .25]
    np.testing.assert_array_equal(response['matrix'], [[0., 2.], [1., 1.]])
    ev, _ = correct(response_spec=response_spec, response=response)
    assert ev.optimizer.n_objectives == len(ev.optimizer.targets) == 2
    monkeypatch.setattr(refs, '_prepare_optics_matrix',
                        lambda *a, **kw: pytest.fail('Unexpected response probes'))
    loaded_response_spec, cached = prepare()
    assert loaded_response_spec == response_spec
    np.testing.assert_array_equal(cached['matrix'], response['matrix'])

    def fail(*, ideal):
        assert ideal
        raise RuntimeError('probe failed')

    ev.measurement.measure = fail
    with pytest.raises(RuntimeError, match='probe failed'):
        refs.measure_chromatic_columns(ev, slice(1))
    np.testing.assert_array_equal(line.get(ev.knobs), np.zeros(2))


def test_optics_worker_keeps_reference_and_checkpoints_columns(tmp_path, monkeypatch):
    import json
    from fccee_tuning.progress_log import save_json

    kwargs = dict(delta0=.0017, radiation_method='kick_as_co')
    save_json(tmp_path/'job.json', dict(reference_dir=str(tmp_path), twiss_kwargs=kwargs))
    save_json(tmp_path/'spec.json', dict(knobs=['a', 'b', 'c', 'd', 'e']))
    line = SimpleNamespace(get=lambda names: np.arange(len(names)))
    monkeypatch.setattr(normal.xt, 'load', lambda *a, **kw: line)
    monkeypatch.setattr(refs, 'enable_mean_radiation', lambda line: None)
    monkeypatch.setattr(refs, 'reference_twiss', lambda line: object())
    monkeypatch.setattr(refs, 'IPReference', lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(refs, 'nominal_feedback', lambda **kwargs: object())

    def build(line, reference, feedback, settings, ip_settings, response_spec, *, nominal):
        assert nominal and reference.twiss_kwargs == kwargs
        vary = [SimpleNamespace(step=.25, weight=1.) for _ in response_spec['knobs']]
        state = np.zeros(len(vary))
        def evaluate(*, ideal):
            assert ideal
            v = state @ np.arange(len(vary))
            return np.array([v, -v])
        return SimpleNamespace(line=line, knobs=response_spec['knobs'], set=lambda v: np.copyto(state, v),
                               vary=vary, measurement=SimpleNamespace(measure=evaluate),
                               optimizer=SimpleNamespace(n_rows=2, response_values=lambda m: m))

    monkeypatch.setattr(refs, 'ChromaticOpticsCorrection', build)
    result = refs._optics_columns(slice(1, 5, 2), tmp_path, None, None)
    np.testing.assert_array_equal(result, [[1., 3.], [-1., -3.]])
    with np.load(tmp_path/'worker_1.npz') as saved:
        np.testing.assert_array_equal(saved['indices'], [1, 3])
        np.testing.assert_array_equal(saved['matrix'], result)
    assert json.loads((tmp_path/'worker_1.json').read_text()) == dict(completed=2, last_column=3)
