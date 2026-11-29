"""Stage handoff, restart and failure behavior of the commissioning entry point."""
import pytest
import xtrack as xt
import commissioning as module


def test_septum_view_shares_controls_but_isolates_run_state(tmp_path):
    line = xt.Line(elements=[xt.Marker(), xt.Drift(length=2.), xt.Marker()],
                   element_names=['ipa', 'drift', 'septum'])
    line['trim'] = 0.
    line.metadata['phase_measurements'] = {'draws': 4}
    line.twiss_default.update(co_guess={'x': 1e-3}, steps_R_matrix={'dx': 1e-8})

    view = module.make_commissioning_line(line)
    assert list(view.element_names) == ['septum', 'ipa', 'drift']
    assert list(line.element_names) == ['ipa', 'drift', 'septum']
    assert view.env is line.env
    assert view.element_dict['drift'] is line.element_dict['drift']
    view['trim'] = .25
    assert line['trim'] == .25
    view.metadata['phase_measurements']['draws'] = 5
    view.twiss_default['steps_R_matrix']['dx'] = 2e-8
    assert line.metadata['phase_measurements']['draws'] == 4
    assert line.twiss_default['steps_R_matrix']['dx'] == 1e-8
    assert line.twiss_default['co_guess'] == {'x': 1e-3}
    assert 'co_guess' not in view.twiss_default

    view.to_json(tmp_path/'septum.json')
    saved = xt.load(tmp_path/'septum.json')
    assert list(saved.element_names) == list(view.element_names)
    assert saved.metadata == view.metadata
    assert saved['trim'] == .25


@pytest.mark.parametrize('start,expected', [
    ('threading', ['threading', 'orbit_cleanup', 'phase']),
    ('orbit_cleanup', ['orbit_cleanup', 'phase']), ('phase', ['phase'])])
def test_restart_keeps_machine_and_full_strengths(monkeypatch, tmp_path, start, expected):
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line['on_errors'] = line['on_nonlinear'] = 1.
    calls = []
    result = object()
    def stage(name):
        def run(machine, output, **kwargs):
            assert machine is line and output == tmp_path
            assert machine['on_errors'] == machine['on_nonlinear'] == 1.
            assert calls == expected[:len(calls)]
            calls.append(name)
            if name == 'orbit_cleanup':
                return dict(ready_for_optics=True, target_met=False, stop_reason='stalled')
            if name == 'phase':
                assert kwargs == {'max_iterations': 7}
                return result
        return run
    for name, attr in [('threading','thread_machine'), ('orbit_cleanup','clean_orbit'), ('phase','correct_phase')]:
        monkeypatch.setattr(module, attr, stage(name))
    assert module.commission(line, tmp_path, start_from=start, max_iterations=7) is result
    assert calls == expected


def test_cleanup_not_ready_stops_without_exception(monkeypatch, tmp_path):
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line['on_errors'] = line['on_nonlinear'] = 1.
    monkeypatch.setattr(module, 'clean_orbit', lambda *a: dict(ready_for_optics=False))
    monkeypatch.setattr(module, 'correct_phase',
                        lambda *a, **kw: pytest.fail('Optics after unusable cleanup'))
    assert module.commission(line, tmp_path, start_from='orbit_cleanup') is None


def test_cleanup_failed_initial_twiss_saves_not_ready(monkeypatch, tmp_path):
    import json
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line['on_errors'] = line['on_nonlinear'] = line['on_orbit_corr'] = 1.
    monkeypatch.setattr(line, 'configure_radiation', lambda **kw: None)
    def fail(**kwargs):
        raise ValueError('Periodic optics unavailable')
    monkeypatch.setattr(line, 'twiss4d', fail)
    report = module.clean_orbit(line, tmp_path)
    assert not report['ready_for_optics']
    assert report['stop_reason'] == 'initial_periodic_twiss_failed'
    assert json.loads((tmp_path/'orbit_cleanup_report.json').read_text()) == report
    saved = xt.load(tmp_path/'fccee_z_lcc_orbit_cleaned.json')
    assert saved.metadata['orbit_cleanup'] == report
    assert saved['on_errors'] == saved['on_nonlinear'] == saved['on_orbit_corr'] == 1.


def test_failed_threading_stops_before_cleanup(monkeypatch, tmp_path):
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line['on_errors'] = line['on_nonlinear'] = 1.
    def fail(*args, **kwargs):
        raise RuntimeError('No periodic orbit')
    monkeypatch.setattr(module, 'thread_machine', fail)
    monkeypatch.setattr(module, 'clean_orbit', lambda *a: pytest.fail('Cleanup after failed threading'))
    monkeypatch.setattr(module, 'correct_phase', lambda *a, **kw: pytest.fail('Correction after failed threading'))
    with pytest.raises(RuntimeError, match='No periodic orbit'):
        module.commission(line, tmp_path)


def test_reference_failure_restores_errors(monkeypatch, tmp_path):
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line['on_errors'] = line['on_nonlinear'] = 1.
    monkeypatch.setattr(line, 'configure_radiation', lambda **kw: None)
    def fail(**kwargs):
        assert line['on_errors'] == 0.
        raise RuntimeError('Reference failed')
    monkeypatch.setattr(line, 'twiss4d', fail)
    with pytest.raises(RuntimeError, match='Reference failed'):
        module.thread_machine(line, tmp_path)
    assert line['on_errors'] == line['on_nonlinear'] == 1.


@pytest.mark.parametrize('success', [True, False])
def test_phase_entry_does_not_require_chromatic_twiss(monkeypatch, tmp_path, success):
    from types import SimpleNamespace
    line = xt.Line(elements=[xt.Drift(length=1.)])
    line['on_errors'] = line['on_nonlinear'] = 1.
    line.metadata['correction_knobs'] = dict(
        orbit={'x': {'knobs': []}, 'y': {'knobs': []}},
        **{name: {'knobs': []} for name in ('optics', 'coupling', 'tunes', 'chromaticity')})
    line.metadata['orbit_guesses'] = {line.element_names[0]: {'x': 0.}}
    monkeypatch.setattr(line, 'configure_radiation', lambda **kw: None)
    reference, measured = object(), object()
    monkeypatch.setattr(module, 'prepare_reference', lambda line: reference)
    calls = []
    def twiss(**kwargs):
        calls.append(kwargs)
        assert kwargs['chrom'] is False
        return measured
    correction = SimpleNamespace(twiss=twiss, compute_metrics=lambda tw: {},
                                 failure_reason='All correction stages stalled')
    def build(*args, **kwargs):
        settings = kwargs['optimizer_settings']['optics']
        assert settings.phase_max_tol == 2e-3
        assert settings.phase_rms_tol == 3e-4
        assert settings.dispersion_weight == 3.
        assert module.DEFAULT_PHASE_CORR_SETTINGS.phase_max_tol == 1e-3
        return correction
    monkeypatch.setattr(module, 'FCCeeCorrection', build)
    def correct(state, **kwargs):
        assert state.last_accepted_twiss is measured
        assert isinstance(state.commissioning_readiness, module.CommissioningReadiness)
        return success
    monkeypatch.setattr(module, 'correct_from_threading', correct)
    saved = []
    def save(*args):
        saved.append(args[-1])
        return {'original_optics_goal_diagnostic': True, 'failed_criteria': ['optics']}
    monkeypatch.setattr(module, 'save_phase_result', save)
    result = module.correct_phase(line, tmp_path, log=lambda *a: None)
    assert result is (correction if success else None)
    assert saved == [success]
    assert len(calls) == 1
