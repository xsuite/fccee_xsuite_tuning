"""Cached-only fitting, guard enforcement and transactional retention."""
from types import SimpleNamespace
import numpy as np
import pytest
from measurement_helpers import SyntheticIPFeedback
import xtrack as xt
import corr_chromatic_optics as normal
import ip_references as refs
from commissioning_settings import IPSettings
from ip_references import IPReference
from constraints import constrained_step
from progress_log import report_json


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
    monkeypatch.setattr(refs, 'nominal_ip_line', lambda *a: pytest.fail('Unexpected nominal machine'))
    with pytest.raises(FileNotFoundError, match='100d_prepare_off_momentum_responses'):
        refs.load_chromatic_optics_references(tmp_path, normal.ChromaticOpticsSettings(), IPSettings(), None)


def test_normal_offsets_follow_sawtooth():
    evaluation=object.__new__(normal.MultiMomentumMeasurement)
    evaluation.momentum_offsets = (-.003, .003)
    evaluation.line=SimpleNamespace(twiss=lambda **kw:kw['delta0'])
    evaluation.reference=SimpleNamespace(twiss_kwargs=dict(steps_R_matrix={}, delta0=.0017, radiation_method='kick_as_co'))
    result=evaluation.off_momentum_twiss(SimpleNamespace(delta=[.0019],particle_on_co=None))
    np.testing.assert_allclose(list(result.values()),[-.0013,.0047])


def test_validation_starts_from_nearest_fit_orbit_and_keeps_requested_offsets():
    def twiss(d):
        return xt.Table(dict(name=np.array(['bpm']), qx=2., qy=3., c_minus=0.,
                             dy=np.array([0.]), delta=np.array([d])), col_names=['name', 'dy', 'delta'])

    calls = []
    def off(guess, *, offsets, line):
        assert line is checkpoint
        d, = offsets
        calls.append((guess.delta[0], d))
        if d == .009:
            raise xt.twiss.ClosedOrbitSearchError()
        return {d: twiss(d)}

    settings = normal.ChromaticOpticsSettings()
    from measurement import Acquisition, ChromaticOpticsReading
    checkpoint = object()
    tables = {d: twiss(d) for d in (0., *settings.momentum_offsets)}
    scan = Acquisition(tables[0.])
    scan.line = checkpoint
    scan.offsets = {d: Acquisition(tables[d]) for d in settings.momentum_offsets}
    measured = ChromaticOpticsReading(scan, SimpleNamespace(read=lambda state: state))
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
    import commissioning_run as workflow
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
def test_chromatic_optics_replays_retained_readings(tmp_path, monkeypatch):
    line = xt.Line()
    line.set(['trim', 'feedback'], [0., 0.])
    line.metadata['commissioning'] = dict(fixed_taper_sha256='taper')
    line.metadata['correction_knobs'] = dict(optics=dict(knobs=['trim'], quadrupoles=['q']))
    (tmp_path/'reference.json').write_text('{"reference_sha256": "ref"}')
    monkeypatch.setattr(normal, 'build_chromatic_optics_vary',
                        lambda *_: [xt.Vary('trim', step=.125, weight=1.)])

    def twiss(*, delta0=0., **kwargs):
        names = np.array(['bpm1', 'ipa', 'ipd', 'ipg', 'ipj', 'bpm2'])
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
    feedback = SyntheticIPFeedback(names=['feedback'], base=twiss(), reset=lambda: None,
                               correct=lambda: (twiss(), []))
    settings = normal.ChromaticOpticsSettings(momentum_offsets=(.003,))
    off = {.003: twiss(delta0=.003)}
    from corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingSettings
    fit = ChromaticDyAndCouplingSettings()
    feedback.settings = fit.feedback
    feedback.errors = lambda tw: dict(x=0., y=0.)
    ip = IPSettings(momentum_offsets=settings.momentum_offsets)
    with monkeypatch.context() as patch:
        patch.setattr(line, 'twiss', lambda **kw: pytest.fail('Unexpected initial Twiss'))
        with pytest.raises(ValueError, match='Incoming off-momentum offsets'):
            normal.ChromaticOpticsCorrection(line, reference, feedback, settings, IPSettings(), initial_off={})
        correction = normal.ChromaticOpticsCorrection(
            line, reference, feedback, settings, IPSettings(), initial_off=off)
    assert correction.initial.twiss is feedback.base
    assert correction.initial.acquisition.offsets[.003].twiss is off[.003]
    np.testing.assert_array_equal(correction.initial.acquisition.knob_values, [0.])
    measurement = correction.measurement
    calls = []

    def shift(data):
        calls.append(True)
        data['dmux'] += len(calls)*1e-5 if len(calls) <= 2 else 1e-3

    monkeypatch.setattr(measurement.optics.phase_measurement, '_apply_noise', shift)
    resets = []
    monkeypatch.setattr(feedback, 'reset', lambda: resets.append(line['trim']))
    column = refs.measure_chromatic_columns(correction, slice(None))[:, 0]
    # The two probes and the final set() each reset before installing the trims.
    assert len(resets) == 3
    assert not calls
    correction = normal.build_chromatic_optics_correction(
        line, reference, feedback, settings, ip, response=dict(matrix=column[:, None]), spec=correction.spec,
        waist=correction.metrics(correction.initial), skew_settings=fit, initial_off=off)
    measurement, opt = correction.measurement, correction.optimizer
    monkeypatch.setattr(measurement.optics.phase_measurement, '_apply_noise', shift)

    # Same optics, different trims. Only the checkpoint's knob penalty changes.
    initial = correction.initial
    checkpoint = xt.Line()
    checkpoint.set(['trim', 'feedback'], [.75, .01])
    with monkeypatch.context() as patch:
        patch.setattr('machine_preparation.load_correction_line', lambda *a, **kw: checkpoint)
        patch.setattr('measurement.ip_twiss', lambda machine, ref: machine.twiss())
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
    assert correction.measured is correction.initial is initial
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
    assert correction.spec['units'] == 'physical'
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
    assert metrics['off_momentum']['+0.0030']['phase_error_rms']['x'] == pytest.approx(2e-5)
    assert opt.goal(measured)
    step = correction.correction_direction(measured)
    assert step[0] == pytest.approx(-.25)

    line.set(['trim', 'feedback'], [2., 1.])
    correction.retain(correction.measure())
    assert opt.compute_metrics(correction.measured) != metrics
    assert not opt.goal(correction.measured)
    monkeypatch.setattr(line, 'twiss', lambda **kw: pytest.fail('Unexpected Twiss'))
    monkeypatch.setattr(opt.vary[0], 'container', {})
    assert opt.compute_metrics(measured) is metrics
    assert opt.goal(measured)
    np.testing.assert_array_equal(correction.correction_direction(measured), step)
    r = np.concatenate([(np.asarray(t.tar(measured)) - t.value) * t.weight
                        for t in opt.targets[:len(correction.targets)]])
    weights = [v.weight for v in correction.vary]
    total = (acquisition.knob_values - correction.initial.acquisition.knob_values) / weights
    assert correction.objective(measured) == pytest.approx(r @ r + .03**2 * (total @ total))
    other = correction.measured
    assert correction.is_accepted(measured, other) is True
    assert correction.is_accepted(measured, measured) is False
    with monkeypatch.context() as patch:
        patch.setattr(correction, 'check_goals', lambda candidate: [dict(observable='dx_change_rms_m', delta=0.)])
        keep, info = correction.is_accepted(measured, other, return_info=True)
        assert not keep and info['failures'][0]['observable'] == 'dx_change_rms_m'
        assert info['metrics'] is metrics
        assert info['objective'] == correction.objective(measured)
    assert correction.measured is other
    assert len(calls) == 4
    retained = correction.measured
    correction.restore(acquisition)
    assert len(resets) == 3
    assert correction.measured is retained
    correction.retain(measured)
    assert correction.initial is initial
    assert correction.initial[.003]['dx', 'bpm1'] == 0.
    assert correction.reference_optics[.003] is not initial[.003]
    assert correction.last_twiss is acquisition.twiss
    assert correction.measured.off_momentum[.003] is acquisition.offsets[.003].twiss
    assert correction.measured.acquisition.iterations is acquisition.iterations
    assert len(calls) == 4
    np.testing.assert_array_equal(line.get(['trim', 'feedback']), [.25, .02])


def test_chromatic_optics_declarations_drive_probes_and_correction(tmp_path, monkeypatch):
    from constraints import Constraint

    line = xt.Line()
    line.set(['left', 'right'], [0., 0.])
    line.metadata['commissioning'] = dict(fixed_taper_sha256='taper')
    line.metadata['correction_knobs'] = dict(optics=dict(
        knobs=['left', 'right'], quadrupoles=['q1', 'q2']))
    (tmp_path/'reference.json').write_text('{"reference_sha256": "ref"}')
    probes = []

    def twiss():
        left, right = line.get(['left', 'right'])
        probes.append((left, right))
        return dict(error=left-2., guard=10.+2*left, extra=left+1.+right)

    reference = SimpleNamespace(twiss=SimpleNamespace(name=np.array(['bpm'])), bpm_indices=[0],
        reference_dir=tmp_path, twiss_kwargs=dict(radiation_method='kick_as_co', delta0=0.))
    settings = normal.ChromaticOpticsSettings(momentum_offsets=(.003,), max_iterations=1)
    ip = IPSettings()
    line['feedback'] = 0.
    feedback = SyntheticIPFeedback(base=twiss(), names=['feedback'], reset=lambda: None,
                               correct=lambda: (twiss(), []))
    monkeypatch.setattr('measurement.IPOpticsMeasurement', lambda *a, **kw: SimpleNamespace(
        reference_twiss=reference.twiss, read=lambda acq: acq.twiss, from_twiss=lambda tw, **kw: tw))
    monkeypatch.setattr(refs, 'nominal_ip_line', lambda *args: (line, reference))
    monkeypatch.setattr(refs, 'nominal_feedback', lambda *args: feedback)
    monkeypatch.setattr(normal.MultiMomentumMeasurement, 'off_momentum_twiss', lambda *a, **kw: {.003: None})
    monkeypatch.setattr(normal.ChromaticOpticsCorrection, 'metrics', lambda ev, measured=None: {})
    monkeypatch.setattr(normal.ChromaticOpticsCorrection, 'ip_issues', lambda ev, metrics: [])
    monkeypatch.setattr(normal.ChromaticOpticsCorrection, 'check_goals', lambda ev, measured=None: [])

    def measure(ev, *args, **kwargs):
        return refs.measure_chromatic_columns(ev, slice(None))

    monkeypatch.setattr(refs, '_prepare_optics_matrix', measure)
    monkeypatch.setattr(normal, 'build_chromatic_optics_vary',
                        lambda *_: [xt.Vary('left', step=.125, weight=1.)])
    monkeypatch.setattr(normal, 'build_chromatic_optics_targets',
                        lambda m, d: [m.target(lambda t: t[0.]['error'], 0., tag='error')] if d else [])
    monkeypatch.setattr(normal, 'build_chromatic_optics_constraints', lambda m, d, *_: [])

    monkeypatch.setattr(refs, 'chromatic_optics_directory', lambda *a: (tmp_path, {}))

    def prepare():
        return refs.prepare_chromatic_optics_responses(
            tmp_path, settings=settings, ip_settings=ip)

    def correct(spec, response):
        ev = normal.build_chromatic_optics_correction(
            line, reference, feedback, settings, ip, response=response, spec=spec,
            waist=None, skew_settings=None)
        result = ev.correct()
        assert result is ev.result
        assert result['attempts'] == ev.iterations_attempted == len(ev.history)
        assert result['accepted_steps'] == sum(row['accepted'] for row in ev.history)
        assert result['objective'] == ev.objective(ev.measured)
        line.set(['left', 'right'], [0., 0.])
        return ev, result

    original, response = prepare()
    assert probes[-2:] == [(.125, 0.), (-.125, 0.)]
    np.testing.assert_array_equal(response['matrix'], [[1.]])
    ev, first = correct(original, response)
    assert ev.retained_knobs[0] == pytest.approx(2./1.0009)

    # Reject every candidate. Restore the first feedback setting and reading
    # directly, without drawing another measurement for the retained point.
    with monkeypatch.context() as patch:
        acquisitions = []

        def run_feedback():
            acquisitions.append(line['left'])
            line['feedback'] = len(acquisitions)
            return twiss(), [len(acquisitions)]

        patch.setattr(feedback, 'correct', run_feedback)
        patch.setattr(normal.ChromaticOpticsCorrection, 'check_goals',
                      lambda ev, measured: [dict(observable='guard', delta=0.)] if measured[0.]['error'] != -2. else [])
        ev, rejected = correct(original, response)
        assert rejected['accepted_steps'] == 0 and len(acquisitions) == 6
        assert line['feedback'] == 1 and ev.measured.acquisition.iterations == [1]
        assert ev.measured[0.]['error'] == -2.

    # A constraint-only reading follows the objective in both the cache and optimizer.
    monkeypatch.setattr(normal, 'build_chromatic_optics_constraints', lambda m, d, *_: [] if d else [
        Constraint.norm(m.target(lambda t: t[0.]['guard'], None, tag='guard'), center=10., limit=2., tag='guard')])
    with pytest.raises(ValueError, match='blocks'):
        correct(original, response)
    guarded, response = prepare()
    np.testing.assert_array_equal(response['matrix'], [[1.], [2.]])
    ev, result = correct(guarded, response)
    assert list(ev.optimizer.response.rows) == ['error', 'guard']
    assert ev.optimizer.n_objectives == 1
    np.testing.assert_array_equal(ev.optimizer.response_values(ev.initial), [-2., 10.])
    assert result['initial_objective'] == first['initial_objective'] == 4.
    assert ev.retained_knobs[0] == pytest.approx(1.)
    assert result['objective'] == pytest.approx(1.0009)

    monkeypatch.setattr(normal, 'build_chromatic_optics_targets', lambda m, d: [] if not d else [
        m.target(lambda t: t[0.]['extra'], 0., weight=2., tag='extra'),
        m.target(lambda t: t[0.]['error'], 0., tag='error')])
    expanded, response = prepare()
    np.testing.assert_array_equal(response['matrix'], [[1.], [1.], [2.]])
    ev, result = correct(expanded, response)
    assert result['initial_objective'] == 8.
    assert ev.retained_knobs[0] == pytest.approx(-2./5.0009)

    # Share an objective with its constraint and insert a second physical knob.
    monkeypatch.setattr(normal, 'build_chromatic_optics_constraints', lambda m, d, targets, *_: [] if d else [
        Constraint.norm(targets['guard'], center=10., limit=2., tag='guard')])
    monkeypatch.setattr(normal, 'build_chromatic_optics_targets', lambda m, d:
        [m.target(lambda t: t[0.]['extra'], 0., weight=2., tag='extra')] if d else
        [m.target(lambda t: t[0.]['guard'], 10., tag='guard')])
    monkeypatch.setattr(normal, 'build_chromatic_optics_vary', lambda *_: [
        xt.Vary('right', step=.25, weight=2.), xt.Vary('left', step=.125, weight=1.)])
    spec, response = prepare()
    assert spec['knobs'] == ['right', 'left']
    assert spec['probe_steps'] == [.25, .125]
    np.testing.assert_array_equal(response['matrix'], [[0., 2.], [1., 1.]])
    ev, _ = correct(spec, response)
    assert ev.optimizer.n_objectives == len(ev.optimizer.targets) == 2
    monkeypatch.setattr(refs, '_prepare_optics_matrix',
                        lambda *a, **kw: pytest.fail('Unexpected response probes'))
    loaded, cached = prepare()
    assert loaded == spec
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
    from progress_log import save_json

    kwargs = dict(delta0=.0017, radiation_method='kick_as_co')
    save_json(tmp_path/'job.json', dict(reference_dir=str(tmp_path), twiss_kwargs=kwargs))
    save_json(tmp_path/'spec.json', dict(knobs=['a', 'b', 'c', 'd', 'e']))
    line = SimpleNamespace(get=lambda names: np.arange(len(names)))
    monkeypatch.setattr(normal.xt, 'load', lambda *a, **kw: line)
    monkeypatch.setattr(refs, 'enable_mean_radiation', lambda line: None)
    monkeypatch.setattr(refs, 'reference_twiss', lambda line: object())
    monkeypatch.setattr(refs, 'IPReference', lambda *args: SimpleNamespace())
    monkeypatch.setattr(refs, 'nominal_feedback', lambda *args: object())

    def build(line, ref, feedback, settings, ip_settings, spec, *, nominal):
        assert nominal and ref.twiss_kwargs == kwargs
        vary = [SimpleNamespace(step=.25, weight=1.) for _ in spec['knobs']]
        state = np.zeros(len(vary))
        def evaluate(*, ideal):
            assert ideal
            v = state @ np.arange(len(vary))
            return np.array([v, -v])
        return SimpleNamespace(line=line, knobs=spec['knobs'], set=lambda v: np.copyto(state, v),
                               vary=vary, measurement=SimpleNamespace(measure=evaluate),
                               optimizer=SimpleNamespace(n_rows=2, response_values=lambda m: m))

    monkeypatch.setattr(refs, 'ChromaticOpticsCorrection', build)
    result = refs._optics_columns(slice(1, 5, 2), tmp_path, None, None)
    np.testing.assert_array_equal(result, [[1., 3.], [-1., -3.]])
    with np.load(tmp_path/'worker_1.npz') as saved:
        np.testing.assert_array_equal(saved['indices'], [1, 3])
        np.testing.assert_array_equal(saved['matrix'], result)
    assert json.loads((tmp_path/'worker_1.json').read_text()) == dict(completed=2, last_column=3)
