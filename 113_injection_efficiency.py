"""Track an off-energy injected bunch and measure finite-turn survival.

Edit constants and run with Python or IPython's %run. The launch uses the
ESRF Z-pole booster parameters and an off-energy orbit/optics calculation.
RF compensation and tapering are applied only to the in-memory analysis line.
No injection bump, septum interception model or beam-beam interaction is added.
"""
from pathlib import Path
from time import perf_counter
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import xobjects as xo
import xtrack as xt

HERE = Path(__file__).resolve().parent
CHECK_CONFIG = globals().get('CHECK_CONFIG', {})  # Overrides supplied by 101's check runner.
CHECK_PROGRESS = globals().get('CHECK_PROGRESS')
SEED = CHECK_CONFIG.get('seed', 1977)
INPUT = Path(CHECK_CONFIG.get('input', HERE / 'experiments' / f'commissioning_{SEED}' / 'final_machine.json'))
OUTPUT_DIR = Path(CHECK_CONFIG.get('output_dir', INPUT.parent / 'injection_efficiency'))
START = CHECK_CONFIG.get('start', 'septum.p')
NUM_PARTICLES = CHECK_CONFIG.get('num_particles', 50)
NUM_TURNS = CHECK_CONFIG.get('num_turns', 500)
DELTA_OFFSET = -0.0117             # Relative to synchronous orbit at the septum.
GEMITT_X = 0.12e-9                # Booster geometric emittances [m].
GEMITT_Y = 10e-12
SIGMA_DELTA = 0.038e-2            # Absolute RMS spread in delta = (p-p0)/p0.
SIGMA_ZETA = 2.43e-3              # RMS bunch length [m].
BUNCH_SEED = 1131977
RADIATION_SEED = 1141977
TRACKING_THREADS = CHECK_CONFIG.get('tracking_threads', 8)  # Conda clang for OpenMP.
TURNS_PER_BLOCK = 25
SHOW_PLOTS = CHECK_CONFIG.get('show_plots', True)
MAX_CONTINUATION_STEP = 5e-4
MIN_CONTINUATION_STEP = 1e-6
STEPS_R_MATRIX = dict(dx=1e-8, dpx=1e-9, dy=1e-8, dpy=1e-9,
                      dzeta=1e-7, ddelta=1e-8)
# ESRF December 2026 update, pp. 15 and 21. Particle count and turn count here
# are our screening settings, not claimed to reproduce ESRF's tracking setup.
SOURCE = ('https://indico.cern.ch/event/1756784/contributions/7384376/'
          'attachments/3392966/6096785/LCC_tuning03122026.pdf')
COORDINATES = ('x', 'px', 'y', 'py', 'zeta', 'delta')


def notify_progress(message, **values):
    if CHECK_PROGRESS is not None:
        CHECK_PROGRESS(dict(message=message, **values))


def injection_optics(line, synchronous_twiss, offset):
    """Continue the radiating orbit to the requested momentum without retuning RF.

    5D optics closes x, px, y, py and delta, allowing zeta to slip per turn.
    It is a launch reference, not a stationary off-energy 6D bunch.
    """
    current = float(synchronous_twiss.delta[0])
    target = current + offset
    tw = synchronous_twiss
    reached = [current]
    step = min(MAX_CONTINUATION_STEP, abs(offset))
    while abs(target - current) > 1e-14:
        trial = current + np.sign(target - current) * step
        try:
            candidate = line.twiss(method='5d', delta0=trial,
                co_guess=tw.particle_on_co, radiation_method='full', chrom=False,
                steps_R_matrix=STEPS_R_MATRIX)
            if not np.all(np.isfinite([candidate.qx, candidate.qy, candidate.qs])):
                raise ValueError('Nonfinite off-energy tunes')
            np.testing.assert_allclose(candidate.delta[0], trial, atol=1e-10, rtol=0)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
            step /= 2
            if step < MIN_CONTINUATION_STEP:
                raise RuntimeError(f'Injection optics failed: target delta={target:+.8f}, '
                                   f'last reached {current:+.8f}') from err
            continue
        tw, current = candidate, trial
        reached.append(current)
        notify_progress(f'Finding injection optics: delta={current:+.6f}',
                        injection_delta=current)
        print(f'Injection optics: delta={current:+.6f}, '
              f'Qx={tw.qx:.6f}, Qy={tw.qy:.6f}', flush=True)
        step = min(MAX_CONTINUATION_STEP, 2 * step, abs(target - current))
    return tw, np.asarray(reached)


def make_injected_bunch(line, tw):
    """Match transverse modes; impose independent booster zeta/delta spreads.

    The off-energy W matrix supplies coupling and linear dispersion across the
    bunch's momentum spread. The centroid orbit itself is found nonlinearly.
    Samples are Gaussian, without truncation or forced sample recentering.
    """
    normal = np.random.default_rng(BUNCH_SEED).standard_normal((6, NUM_PARTICLES))
    particles = line.build_particles(particle_on_co=tw.particle_on_co,
        W_matrix=tw.W_matrix[0], gemitt_x=GEMITT_X, gemitt_y=GEMITT_Y,
        **dict(zip(('x_norm', 'px_norm', 'y_norm', 'py_norm'), normal[:4])),
        zeta=tw.zeta[0] + SIGMA_ZETA * normal[4],
        delta=tw.delta[0] + SIGMA_DELTA * normal[5])
    rng = np.random.default_rng(RADIATION_SEED)
    particles._init_random_number_generator(
        seeds=rng.integers(1, 2**32, size=NUM_PARTICLES, dtype=np.uint32))
    return particles


def snapshot(particles):
    """Keep all coordinates and losses in launch order despite reordering."""
    order = np.argsort(np.asarray(particles.particle_id))
    return {key: np.asarray(getattr(particles, key))[order].copy()
            for key in (*COORDINATES, 'particle_id', 'state', 'at_turn', 'at_element')}


# Prepare the retained machine and the reference orbit with mean radiation.
started = perf_counter()
if NUM_PARTICLES < 1 or NUM_TURNS < 1 or TURNS_PER_BLOCK < 1:
    raise ValueError('Particle count, turn count and block size must be positive')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'Output: {OUTPUT_DIR.resolve()}', flush=True)
summary = dict(input=str(INPUT.resolve()), input_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest(),
    seed=SEED, start=START, num_particles=NUM_PARTICLES, num_turns=NUM_TURNS,
    bunch_seed=BUNCH_SEED, radiation_seed=RADIATION_SEED,
    delta_offset=DELTA_OFFSET, gemitt_x=GEMITT_X, gemitt_y=GEMITT_Y,
    sigma_delta=SIGMA_DELTA, sigma_zeta=SIGMA_ZETA,
    tracking_threads=TRACKING_THREADS, radiation='quantum', rf_kicks=True,
    magnet_tapering=True, beam_beam=False, injection_bump=False,
    septum_interception=False, source=SOURCE,
    launch_optics='5d with mean radiation; longitudinal phase slip allowed',
    longitudinal_launch='independent Gaussian zeta/delta about the off-energy orbit',
    efficiency_definition='fraction of injected particles surviving all requested turns',
    aperture_policy='retain input apertures and global tracking limit; no added chamber or septum',
    efficiency=None, status='preparing')
(OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
try:
    notify_progress('Loading injection machine')
    line = xt.load(INPUT, with_progress=False)
    line.twiss_default.clear()
    line.cycle(name_first_element=START, inplace=True)
    line.build_tracker()
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    line.configure_radiation(model=None)
    orbit_twiss = line.twiss4d(chrom=False)
    line.configure_radiation(model='mean')
    notify_progress('Compensating radiation energy loss and tapering')
    line.compensate_radiation_energy_loss(co_guess=orbit_twiss.particle_on_co)
    notify_progress('Computing synchronous radiation optics')
    synchronous_twiss = line.twiss(method='6d', radiation_method='full', chrom=False,
                                  steps_R_matrix=STEPS_R_MATRIX)
    twiss, reached_delta = injection_optics(line, synchronous_twiss, DELTA_OFFSET)
    # Check physical closure before allowing longitudinal motion during tracking.
    co = twiss.particle_on_co.copy()
    before = np.array([getattr(co, key)[0] for key in COORDINATES])
    line.track(co, num_turns=1)
    closure = np.array([getattr(co, key)[0] for key in COORDINATES]) - before
    if co.state[0] <= 0 or np.any(np.abs(closure[[0, 1, 2, 3, 5]]) >
                                 np.array([1e-7, 1e-8, 1e-7, 1e-8, 1e-8])):
        raise ValueError(f'Off-energy reference orbit fails closure/survival: {closure}')
    table = line.get_table()
    summary.update(synchronous_delta=float(synchronous_twiss.delta[0]),
        injection_delta=float(twiss.delta[0]), injection_closed_orbit=before.tolist(),
        reference_one_turn_change=closure.tolist(),
        aperture_elements=table.name[np.char.startswith(
            np.asarray(table.element_type, dtype=str), 'Limit')].tolist(),
        global_xy_limit=float(line.config.XTRACK_GLOBAL_XY_LIMIT))
    np.savez_compressed(OUTPUT_DIR / 'launch_optics.npz',
        closed_orbit=before, W_matrix=twiss.W_matrix[0], reached_delta=reached_delta,
        tunes=[twiss.qx, twiss.qy, twiss.qs], reference_one_turn_change=closure)

    # Keep RF/tapering at their synchronous-machine settings during injection.
    line.discard_tracker()
    line.build_tracker(_context=xo.ContextCpu(omp_num_threads=TRACKING_THREADS))
    line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
    particles = make_injected_bunch(line, twiss)
    initial = snapshot(particles)
    line.configure_radiation(model='quantum')
    turns, alive = [0], [NUM_PARTICLES]
    notify_progress('Tracking injected bunch', completed=0, total=NUM_TURNS,
                    sample=dict(turn=0, efficiency=1., surviving_particles=NUM_PARTICLES))
    summary['status'] = 'tracking'
    for first_turn in range(0, NUM_TURNS, TURNS_PER_BLOCK):
        completed = min(first_turn + TURNS_PER_BLOCK, NUM_TURNS)
        line.track(particles, num_turns=completed - first_turn, turn_by_turn_monitor=False)
        turns.append(completed)
        alive.append(int(np.sum(np.asarray(particles.state) > 0)))
        summary.update(tracked_turns=completed, surviving_particles=alive[-1],
                       survival_fraction=alive[-1] / NUM_PARTICLES,
                       elapsed_seconds=perf_counter() - started)
        notify_progress(f'{alive[-1]}/{NUM_PARTICLES} particles survive',
            completed=completed, total=NUM_TURNS,
            sample=dict(turn=completed, efficiency=alive[-1] / NUM_PARTICLES,
                        surviving_particles=alive[-1]))
        (OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(f'Turn {completed}/{NUM_TURNS}: {alive[-1]}/{NUM_PARTICLES} survive '
              f'({100 * alive[-1] / NUM_PARTICLES:.1f}%), '
              f'{perf_counter() - started:.1f} s elapsed', flush=True)
        if alive[-1] == 0:
            break

    final = snapshot(particles)
    survived = (final['state'] > 0) & (final['at_turn'] >= NUM_TURNS)
    efficiency = float(np.mean(survived))
    names = np.asarray([*line.element_names, '_end_point'], dtype=str)
    loss_element = np.full(NUM_PARTICLES, '', dtype=names.dtype)
    lost = final['state'] <= 0
    loss_element[lost] = names[final['at_element'][lost]]
    np.savez_compressed(OUTPUT_DIR / 'injection_tracking.npz',
        turns=turns, alive=alive, survived=survived, loss_element=loss_element,
        **{'initial_' + key: value for key, value in initial.items()},
        **{'final_' + key: value for key, value in final.items()})
    particles.to_json(OUTPUT_DIR / 'final_particles.json')
    summary.update(status='complete', efficiency=efficiency,
        surviving_particles=int(survived.sum()), lost_particles=int(lost.sum()),
        elapsed_seconds=perf_counter() - started)
except Exception as err:
    summary.update(status='failed', error=f'{type(err).__name__}: {err}',
                   elapsed_seconds=perf_counter() - started)
    (OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    raise
(OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(f'Injection efficiency after {NUM_TURNS} turns: {100 * efficiency:.1f}% '
      f'({survived.sum()}/{NUM_PARTICLES})', flush=True)

fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
ax.step(turns, np.asarray(alive) / NUM_PARTICLES * 100, where='post')
if alive[-1] == 0 and turns[-1] < NUM_TURNS:
    ax.plot([turns[-1], NUM_TURNS], [0, 0], color='C0')
ax.set(xlabel='Turn', ylabel='Surviving injected particles [%]',
       xlim=(0, NUM_TURNS), ylim=(-2, 102),
       title=f'Seed {SEED}: injection Δδ={100 * DELTA_OFFSET:.2f}%, '
             f'{NUM_PARTICLES} particles; RF and quantum radiation on')
ax.grid(alpha=.25)
for suffix in ('png', 'pdf'):
    fig.savefig(OUTPUT_DIR / f'injection_survival.{suffix}', dpi=160)
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)
