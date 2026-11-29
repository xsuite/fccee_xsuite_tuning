"""Turn-boundary response, continuous launch, BPM-only correction and rollback."""
import numpy as np
import pytest

from test_single_pass_orbit import problem
from corr_second_turn import SecondTurnOrbitCorrection
from response_builders import second_turn_orbit_response


def build(problem, launch=None):
    _, line, _, _ = problem
    reference = line.twiss4d(chrom=False)
    correction = SecondTurnOrbitCorrection(line, reference,
        correction_start='h3', second_turn_end='b1',
        launch=launch or dict(x=0., px=0., y=0., py=0., zeta=0., delta=0.))
    return line, reference, correction


@pytest.mark.parametrize('plane', ['x', 'y'])
def test_second_turn_response_matches_static_kick_tracking(problem, plane):
    line, reference, correction = build(problem)
    monitors = correction.monitors[plane][1]
    circuit = line.metadata['correction_knobs']['orbit'][plane]
    matrix = second_turn_orbit_response(reference, monitors, circuit['correctors'], plane)
    # Turn off BPM rolls to compare against the nominal uncoupled response.
    for name in circuit['monitors']:
        line[f'{name}_rot_s_rad'] = 0.
    for j, knob in enumerate(circuit['knobs']):
        readings = []
        for value in [1e-7, -1e-7]:
            line[knob] = value
            readings.append(correction.measure()[plane])
        line[knob] = 0.
        np.testing.assert_allclose(matrix[:, j],
            (readings[0][1]-readings[1][1])/2e-7, rtol=1e-6, atol=1e-7)
        if knob in correction.knobs[plane]:
            column = correction.knobs[plane].index(knob)
            np.testing.assert_allclose(correction.response[plane][:, column],
                (np.concatenate(readings[0])-np.concatenate(readings[1]))/2e-7,
                rtol=1e-6, atol=1e-7)


def test_continuous_particle_bpm_correction_and_svd_reuse(problem, monkeypatch):
    line, reference, correction = build(problem)
    # A final-section kick spoils both the first-turn and second-turn readings.
    line['kx5'], line['ky5'] = 2e-4, -1e-4
    upstream = {f'k{p}{i}': line[f'k{p}{i}'] for p in 'xy' for i in range(3)}
    original_track = line.track
    calls = []

    def track(particle, **kwargs):
        calls.append((particle, int(particle.at_turn[0])))
        return original_track(particle, **kwargs)

    monkeypatch.setattr(line, 'track', track)
    monkeypatch.setattr(np.linalg, 'svd', lambda *a, **kw: pytest.fail('Unexpected SVD rebuild'))
    monkeypatch.setattr(line, 'twiss4d', lambda *a, **kw: pytest.fail('Closed-orbit/Twiss lookup in correction'))
    report = correction.correct(log=lambda *a: None)
    assert report['goals_met']
    assert len(report['history']) > 1
    assert all(line[k] == v for k, v in upstream.items())
    assert all(rms <= 50e-6 for values in report['bpm_rms'].values() for rms in values)
    for first, second in zip(calls[::2], calls[1::2]):
        assert first[0] is second[0]  # Same particle across boundary, no relaunch.
        assert first[1] == 0 and second[1] == 1
    assert correction.svd_count == 2


@pytest.mark.parametrize('exception', [ValueError, KeyboardInterrupt])
def test_failed_trials_restore_final_section_knobs(problem, monkeypatch, exception):
    line, _, correction = build(problem)
    line['kx5'] = 2e-4
    baseline = {name: line[name] for names in correction.knobs.values() for name in names}
    original = correction.measure
    calls = 0

    def fail():
        nonlocal calls
        calls += 1
        if calls > 1:
            raise exception('Measurement failed')
        return original()

    monkeypatch.setattr(correction, 'measure', fail)
    if exception is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            correction.correct(min_step=.25)
    else:
        report = correction.correct(min_step=.25)
        assert not report['goals_met']
    assert all(line[name] == value for name, value in baseline.items())


def test_response_ignores_bpm_alignment_and_readout_sees_it(problem):
    line, _, correction = build(problem)
    before = correction.measure()
    line['b0_shift_x'] += 1e-3
    after = correction.measure()
    np.testing.assert_array_equal(before['x'][0], after['x'][0])
    assert abs(after['x'][1][0]-before['x'][1][0]) > .0009
    _, _, rebuilt = build(problem)
    for p in 'xy':
        np.testing.assert_array_equal(correction.response[p], rebuilt.response[p])


def test_repeated_drift_names_can_define_window_boundaries(problem):
    _, line, _, _ = problem
    line.discard_tracker()
    line.element_names = ['d0' if name == 'd3' else name for name in line.element_names]
    reference = line.twiss4d(chrom=False)
    start = reference.name[list(line.element_names).index('q3')+1]
    assert start not in line.element_names  # Qualified occurrence name.
    correction = SecondTurnOrbitCorrection(line, reference,
        correction_start=start, second_turn_end='b1',
        launch=dict(x=0., px=0., y=0., py=0., zeta=0., delta=0.))
    readings = correction.measure()
    assert all(len(readings[p][1]) == 2 for p in 'xy')


def test_lost_beam_is_not_treated_as_zero_bpm_readings(problem):
    line, _, correction = build(problem)
    correction.launch['x'] = 2.  # Outside the default global 1 m tracking limit.
    before = line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK
    with pytest.raises(ValueError, match='Beam lost'):
        correction.measure()
    assert line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK == before
