"""Stage handoff, restart and failure behavior of the commissioning entry point."""
import pytest
import xtrack as xt
import commissioning as module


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
            if name == 'phase':
                assert kwargs == {'max_iterations': 7}
                return result
        return run
    for name, attr in [('threading','thread_machine'), ('orbit_cleanup','clean_orbit'), ('phase','correct_phase')]:
        monkeypatch.setattr(module, attr, stage(name))
    assert module.commission(line, tmp_path, start_from=start, max_iterations=7) is result
    assert calls == expected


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
