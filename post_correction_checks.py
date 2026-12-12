"""Post-correction diagnostics on independent analysis lines, with live events."""
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
import runpy
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import xobjects as xo
import xtrack as xt
from xtrack.monitors.beam_stats_monitor.covariance import covariance_optics_from_sigma

from progress_log import json_value
from tracking_aperture import DEFAULT_APERTURE_RADIUS, install_start_aperture

logger = logging.getLogger(__name__)
CHECKS = [('injection_efficiency', 'Injection survival'),
          ('momentum_scan', 'Tunes and coupling vs momentum'),
          ('emittance_damping', 'Vertical-emittance cooling')]
STEPS_R_MATRIX = dict(dx=1e-8, dpx=1e-9, dy=1e-8, dpy=1e-9,
                      dzeta=1e-7, ddelta=1e-8)


@dataclass
class CheckSettings:
    delta_max: float = .013
    momentum_points: int = 27
    num_particles: int = 50
    num_turns: int = 1000
    block_turns: int = 25
    final_average_turns: int = 50
    initial_vertical_emittance: float = .5e-12
    minimum_shrinkage: float = .15
    tracking_threads: int = 8
    bunch_seed: int = 1121977
    radiation_seed: int = 1151977
    start: str = 'septum.p'
    aperture_radius: float = DEFAULT_APERTURE_RADIUS
    injection_nominal_input: str | None = None  # Default: clean nominal Z lattice in 113.

    def validate(self):
        if not np.isfinite(self.aperture_radius) or self.aperture_radius <= 0:
            raise ValueError('aperture_radius must be finite and positive')
        if not np.isfinite(self.delta_max) or self.delta_max <= 0:
            raise ValueError('delta_max must be finite and positive')
        if self.momentum_points < 3 or self.momentum_points % 2 != 1:
            raise ValueError('momentum_points must be odd and >= 3')
        if self.num_particles < 7 or self.num_turns < 1 or self.block_turns < 1:
            raise ValueError('Require at least seven particles and positive turn counts')
        if not 1 <= self.final_average_turns <= self.num_turns:
            raise ValueError('Final averaging window must fit in the tracked turns')
        if (not np.isfinite(self.initial_vertical_emittance)
                or self.initial_vertical_emittance <= 0 or not 0 < self.minimum_shrinkage < 1):
            raise ValueError('Invalid vertical emittance or shrinkage threshold')


def publish(event, data):
    logger.info(data.get('message', event.replace('_', ' ')),
                extra={'event': event, 'progress': data})


def plan_checks():
    """Tell the viewer that correction completion will be followed by checks."""
    publish('checks_planned', dict(checks=[dict(check=key, title=title) for key, title in CHECKS]))


def save_summary(path, data):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(json_value(data), allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def save_figure(fig, folder, name):
    for suffix in ('png', 'pdf'):
        fig.savefig(folder / f'{name}.{suffix}', dpi=160)
    plt.close(fig)


def momentum_check(input_file, folder, settings, progress):
    """Radiation/RF off; retain failures and never jump across a failed branch."""
    progress(dict(message='Loading momentum-scan machine'))
    line = xt.load(input_file, with_progress=False)
    line.twiss_default.clear()
    line.cycle(name_first_element=settings.start, inplace=True)
    line.configure_radiation(model=None)
    line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = True
    try:
        tw0 = line.twiss4d(delta0=0., co_search_at='ipd', chrom=False,
                          steps_R_matrix=STEPS_R_MATRIX)
    except xt.twiss.ClosedOrbitSearchError:
        # Changed IR trims can move the zero-guess search outside its basin at
        # the IP. Retry the same momentum at the analysis start; no branch jump.
        progress(dict(message='Retrying on-momentum closed orbit at the analysis start'))
        tw0 = line.twiss4d(delta0=0., co_search_at=None, chrom=False,
                          steps_R_matrix=STEPS_R_MATRIX)
    deltas = np.linspace(-settings.delta_max, settings.delta_max, settings.momentum_points)
    zero = len(deltas) // 2
    deltas[zero] = 0.
    points = [None] * len(deltas)
    completed = 0
    for branch in ([zero] + list(range(zero + 1, len(deltas))), list(range(zero - 1, -1, -1))):
        tw, current, blocked = tw0, 0., ''
        for index in branch:
            target = deltas[index]
            error = blocked
            step = min(5e-4, abs(target - current))
            try:
                while not blocked and abs(target - current) > 1e-14:
                    trial = current + np.sign(target - current) * step
                    progress(dict(message=f'Continuing optics to delta={100 * trial:+.4f}%',
                                  reached_delta=float(current), target_delta=float(target)))
                    try:
                        candidate = line.twiss4d(delta0=tw0.delta[0] + trial,
                            co_guess=tw.particle_on_co, chrom=False, steps_R_matrix=STEPS_R_MATRIX)
                        if not np.all(np.isfinite([candidate.qx, candidate.qy, candidate.c_minus])):
                            raise ValueError('Nonfinite tune/coupling')
                        if max(abs(candidate.qx - tw.qx), abs(candidate.qy - tw.qy)) > .25:
                            raise ValueError('Discontinuous tune branch')
                    except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError):
                        step /= 2
                        if step < 1e-6:
                            raise
                        continue
                    tw, current = candidate, trial
                    step = min(5e-4, 2 * step, abs(target - current))
            except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
                error = f'{type(err).__name__}: {err}'
                blocked = f'Not reached beyond delta={target:+.6f}'
            point = dict(delta=float(target), reached_delta=float(current), error=error,
                         qx=None, qy=None, c_minus=None)
            if not error:
                point.update(qx=float(tw.qx), qy=float(tw.qy), c_minus=float(tw.c_minus))
            points[index] = point
            completed += 1
            progress(dict(completed=completed, total=len(deltas), point=point,
                message=f'delta={100 * target:+.2f}%: ' + ('unresolved' if error else 'computed')))
    values = {key: np.array([np.nan if p[key] is None else p[key] for p in points])
              for key in ('delta', 'reached_delta', 'qx', 'qy', 'c_minus')}
    np.savez_compressed(folder / 'momentum_scan.npz', **values,
                        errors=np.array([p['error'] for p in points]))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    for ax, key, label in zip(axes, ('qx', 'qy', 'c_minus'), ('Qx', 'Qy', 'C−')):
        ax.plot(100 * deltas, values[key], '.-')
        ax.set(xlabel='Momentum offset [%]', ylabel=label)
        ax.grid(alpha=.25)
    fig.suptitle('Retained machine; radiation and RF kicks off')
    save_figure(fig, folder, 'momentum_scan')
    valid = sum(not point['error'] for point in points)
    return dict(status='completed' if valid == len(points) else 'incomplete',
        valid_points=valid, total_points=len(points), points=points,
        radiation=False, rf_kicks=False, tapering=False,
        message=f'{valid}/{len(points)} momentum points computed')


def bunch_emittances(particles):
    coordinates = np.array([np.asarray(getattr(particles, key))
                            for key in ('x', 'px', 'y', 'py', 'zeta', 'pzeta')])
    optics = covariance_optics_from_sigma(sigma=np.cov(coordinates, bias=True),
        num_particles=coordinates.shape[1], beta0_gamma0=float(particles.beta0[0] * particles.gamma0[0]))
    if optics['status'] != 'ok':
        raise ValueError(f'Cannot resolve initial covariance: {optics["message"]}')
    return np.array([optics['gemitt_' + plane] for plane in ('x', 'y', 'zeta')])


def cooling_bunch(line, tw, settings):
    """Control the finite-sample covariance, using the same eigenemittance estimator."""
    normal = np.random.default_rng(settings.bunch_seed).standard_normal((6, settings.num_particles))
    normal -= normal.mean(axis=1, keepdims=True)
    normal = np.linalg.solve(np.linalg.cholesky(np.cov(normal, bias=True)), normal)
    emittances = np.array([tw.eq_gemitt_x, settings.initial_vertical_emittance, tw.eq_gemitt_zeta])
    if not np.all(np.isfinite(emittances) & (emittances > 0)):
        raise ValueError(f'Invalid initialization emittances: {emittances}')
    for _ in range(5):
        particles = line.build_particles(particle_on_co=tw.particle_on_co, W_matrix=tw.W_matrix[0],
            method='6d', gemitt_x=emittances[0], gemitt_y=emittances[1], gemitt_zeta=emittances[2],
            **dict(zip(('x_norm', 'px_norm', 'y_norm', 'py_norm', 'zeta_norm', 'pzeta_norm'), normal)))
        measured = bunch_emittances(particles)
        if abs(measured[1] / settings.initial_vertical_emittance - 1) < 1e-6:
            break
        emittances[1] *= settings.initial_vertical_emittance / measured[1]
    else:
        raise ValueError('Could not initialize the requested vertical eigenemittance')
    rng = np.random.default_rng(settings.radiation_seed)
    particles._init_random_number_generator(
        seeds=rng.integers(1, 2**32, size=settings.num_particles, dtype=np.uint32))
    return particles, measured


def cooling_result(turns, vertical, counts, initial, settings):
    sample = np.asarray(turns) > settings.num_turns - settings.final_average_turns
    valid = (len(turns) > 0 and turns[-1] == settings.num_turns
             and np.all(np.asarray(counts) == settings.num_particles)
             and np.count_nonzero(sample) == settings.final_average_turns
             and np.all(np.isfinite(vertical)))
    final = float(np.mean(np.asarray(vertical)[sample])) if valid else None
    shrinkage = 1 - final / initial if valid else None
    passed = shrinkage >= settings.minimum_shrinkage if valid else None
    return dict(status=('passed' if passed else 'not_met') if valid else 'invalid',
        passed=passed, initial_emittance_pm=initial * 1e12,
        final_emittance_pm=final * 1e12 if valid else None,
        shrinkage=shrinkage, minimum_shrinkage=settings.minimum_shrinkage,
        final_average_turns=settings.final_average_turns,
        message=(f'Vertical emittance shrank by {100 * shrinkage:.1f}%; '
                 f'required {100 * settings.minimum_shrinkage:.0f}%') if valid else
                 'Cooling check invalid: particle loss, missing turns or unresolved emittance')


def emittance_check(input_file, folder, settings, progress):
    progress(dict(message='Loading cooling-check machine'))
    line = xt.load(input_file, with_progress=False)
    line.twiss_default.clear()
    line.cycle(name_first_element=settings.start, inplace=True)
    line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    line.configure_radiation(model=None)
    orbit = line.twiss4d(chrom=False)
    line.configure_radiation(model='mean')
    progress(dict(message='Compensating energy loss and tapering'))
    line.compensate_radiation_energy_loss(co_guess=orbit.particle_on_co)
    progress(dict(message='Computing equilibrium emittances and radiation optics'))
    tw = line.twiss(method='6d', radiation_analysis=True, radiation_method='full',
                    chrom=False, steps_R_matrix=STEPS_R_MATRIX)
    if not np.all(np.isfinite(tw.damping_constants_turns) & (np.asarray(tw.damping_constants_turns) > 0)):
        raise ValueError('All three modes must be damped')
    line.discard_tracker()
    monitor = xt.BeamStatsMonitor(start_at_turn=0, stop_at_turn=settings.num_turns + 1,
        every_n_turns=1, output_file=folder / 'emittance_progress.h5',
        stats=['num_particles', 'gemitt_x', 'gemitt_y', 'gemitt_zeta'])
    line.insert('cooling_monitor', monitor, at=0)
    aperture = install_start_aperture(line, settings.aperture_radius, start=settings.start)
    line.build_tracker(_context=xo.ContextCpu(omp_num_threads=settings.tracking_threads))
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    monitor = line.get('cooling_monitor')
    particles, initial = cooling_bunch(line, tw, settings)
    line.configure_radiation(model='quantum')
    progress(dict(completed=0, total=settings.num_turns,
        message='Tracking cooling bunch', sample=dict(turn=0, emittance_pm=initial[1] * 1e12)))
    for first in range(0, settings.num_turns, settings.block_turns):
        completed = min(first + settings.block_turns, settings.num_turns)
        line.track(particles, num_turns=completed - first, turn_by_turn_monitor=False)
        # Record the exact final-turn endpoint once, outside the ring tracking.
        if completed == settings.num_turns:
            monitor.track(particles)
        monitor.save_to_file()
        surviving = int(np.sum(np.asarray(particles.state) > 0))
        recorded_turn = completed if completed == settings.num_turns else completed - 1
        ey = float(monitor.get('gemitt_y', turn=recorded_turn))
        progress(dict(completed=completed, total=settings.num_turns,
            message=f'{surviving}/{settings.num_particles} survive; vertical emittance {ey * 1e12:.3f} pm',
            sample=dict(turn=recorded_turn, emittance_pm=ey * 1e12, surviving_particles=surviving)))
        if surviving != settings.num_particles:
            break
    recorded = np.asarray(monitor.turns) <= recorded_turn
    turns = np.asarray(monitor.turns)[recorded]
    history = {stat: np.asarray(monitor.get(stat))[recorded] for stat in monitor.stats}
    result = cooling_result(turns, history['gemitt_y'], history['num_particles'], initial[1], settings)
    result.update(radiation='quantum', rf_kicks=True, tapering=True, beam_beam=False,
        start_aperture=aperture,
        initial_emittances=initial.tolist(), twiss_emittances=[tw.eq_gemitt_x, tw.eq_gemitt_y, tw.eq_gemitt_zeta],
        amplitude_damping_turns=(1 / np.asarray(tw.damping_constants_turns)).tolist(),
        num_particles=settings.num_particles, num_turns=settings.num_turns,
        initial_covariance='centered and whitened Gaussian sample; vertical eigenemittance matched',
        estimator='6D covariance eigenemittance; mean over final tracking window',
        interpretation='short cooling screen, not an equilibrium-emittance measurement')
    np.savez_compressed(folder / 'emittance_damping.npz', turns=turns, **history)
    particles.to_json(folder / 'final_particles.json')
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    ax.plot(turns, history['gemitt_y'] * 1e12, label='Vertical eigenemittance')
    ax.axhline(initial[1] * (1 - settings.minimum_shrinkage) * 1e12,
               color='black', ls='--', label='Cooling target')
    ax.axvspan(settings.num_turns - settings.final_average_turns, settings.num_turns,
               alpha=.1, color='C0', label='Final averaging window')
    ax.set(xlabel='Turn', ylabel='Vertical emittance [pm]', title=result['message'])
    ax.grid(alpha=.25)
    ax.legend()
    save_figure(fig, folder, 'emittance_damping')
    return result


def injection_check(input_file, folder, settings, progress, seed=None):
    # Execute the same script used interactively, with explicit batch settings.
    namespace = runpy.run_path(str(Path(__file__).with_name('113_injection_efficiency.py')),
        init_globals=dict(CHECK_CONFIG=dict(input=input_file, output_dir=folder, seed=seed,
            start=settings.start, num_particles=settings.num_particles, num_turns=settings.num_turns,
            tracking_threads=settings.tracking_threads, nominal_input=settings.injection_nominal_input,
            aperture_radius=settings.aperture_radius,
            show_plots=False), CHECK_PROGRESS=progress))
    result = namespace['summary']
    result['status'] = 'completed'
    result['message'] = (f'{result["surviving_particles"]}/{settings.num_particles} survive '
                         f'({100 * result["efficiency"]:.1f}%)')
    return result


def run_checks(input_file, output_dir, *, settings=None, correction_status='completed', seed=None):
    """Save each result independently and keep correction and check status separate."""
    settings = settings or CheckSettings()
    settings.validate()
    input_file, output_dir = Path(input_file), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(input=str(input_file.resolve()),
        input_sha256=hashlib.sha256(input_file.read_bytes()).hexdigest(),
        correction_status=correction_status, seed=seed, configuration=asdict(settings),
        status='in_progress', checks={})
    started = perf_counter()
    save_summary(output_dir / 'summary.json', summary)
    publish('checks_started', dict(output_dir=str(output_dir.resolve()),
                                  correction_status=correction_status))
    functions = dict(injection_efficiency=injection_check,
                     momentum_scan=momentum_check, emittance_damping=emittance_check)
    for key, title in CHECKS:
        function = functions[key]
        folder = output_dir / key
        folder.mkdir(exist_ok=True)
        total = settings.momentum_points if key == 'momentum_scan' else settings.num_turns
        unit = 'points' if key == 'momentum_scan' else 'turns'
        publish('check_started', dict(check=key, title=title, total=total, unit=unit,
            message=f'Starting {title.lower()}', output_dir=str(folder.resolve()),
            minimum_shrinkage=settings.minimum_shrinkage if key == 'emittance_damping' else None))
        def progress(data):
            publish('check_progress', dict(data, check=key))
        t0 = perf_counter()
        try:
            if key == 'injection_efficiency':
                result = function(input_file, folder, settings, progress, seed=seed)
            else:
                result = function(input_file, folder, settings, progress)
        except (KeyboardInterrupt, SystemExit):
            result = dict(status='interrupted', message='Check interrupted')
            summary['checks'][key] = result
            summary.update(status='interrupted', elapsed_seconds=perf_counter() - started)
            save_summary(folder / 'summary.json', result)
            save_summary(output_dir / 'summary.json', summary)
            publish('check_finished', dict(check=key, result=result))
            publish('checks_finished', dict(status='interrupted', correction_status=correction_status))
            raise
        except Exception as err:
            logger.exception('%s failed', title)
            result = dict(status='failed', message=f'{type(err).__name__}: {err}')
        result['elapsed_seconds'] = perf_counter() - t0
        summary['checks'][key] = result
        save_summary(folder / 'summary.json', result)
        save_summary(output_dir / 'summary.json', summary)
        # Full scan points already arrived individually; avoid duplicating them in the feed.
        publish('check_finished', dict(check=key,
            result={k: v for k, v in result.items() if k != 'points'}))
    needs_attention = any(r['status'] not in ('completed', 'passed') for r in summary['checks'].values())
    summary.update(status='needs_attention' if needs_attention else 'completed',
                   elapsed_seconds=perf_counter() - started)
    save_summary(output_dir / 'summary.json', summary)
    publish('checks_finished', dict(status=summary['status'], correction_status=correction_status,
        elapsed_seconds=summary['elapsed_seconds'], output_dir=str(output_dir.resolve())))
    return summary
