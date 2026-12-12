"""Estimate equilibrium emittances with radiation and quantum-excitation tracking.

Start a Gaussian bunch at half the linear equilibrium emittances and track
through a transient and a sampling interval, both in amplitude damping times.
BeamStatsMonitor records moments at the ring entrance and extracts normal-mode
emittances from the 6D covariance. Projected emittances are saved separately.

Edit constants and run in IPython. Objects remain in the script namespace.
RF compensation and magnet tapering affect only the in-memory analysis line;
the saved correction trims are retained and the input file is not overwritten.
"""
from pathlib import Path
from time import perf_counter
import json

import matplotlib.pyplot as plt
import numpy as np
import xobjects as xo
import xtrack as xt
from tracking_aperture import DEFAULT_APERTURE_RADIUS, install_start_aperture

HERE = Path(__file__).resolve().parent
SEED = 12348
INPUT = HERE / 'experiments' / f'commissioning_{SEED}' / 'final_machine.json'
OUTPUT_DIR = INPUT.parent / 'equilibrium_emittance'
START = 'septum.p'
APERTURE_RADIUS = DEFAULT_APERTURE_RADIUS
NUM_PARTICLES = 50
INITIAL_EMITTANCE_FRACTION = 0.5
RADIATION_SEED = 11212348
TRACKING_THREADS = 8                 # 0: serial; OpenMP compiler required otherwise.
BURN_IN_DAMPING_TIMES = 1.           # Amplitude damping time; emittance damps twice as fast.
SAMPLE_DAMPING_TIMES = 1.            # Two damping times total: transient + sampling.
TURNS_PER_BLOCK = 25                 # Average and print emittances over each block.
SHOW_PLOTS = True
STEPS_R_MATRIX = dict(dx=1e-8, dpx=1e-9, dy=1e-8, dpy=1e-9,
                      dzeta=1e-7, ddelta=1e-8)


# Prepare a radiating machine, retaining its installed errors and correction trims.
started = perf_counter()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'Output: {OUTPUT_DIR.resolve()}', flush=True)
print(f'Loading {INPUT}', flush=True)
line = xt.load(INPUT, with_progress=False)
line.twiss_default.clear()
line.cycle(name_first_element=START, inplace=True)
line.build_tracker()
line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
line.configure_radiation(model=None)
orbit_twiss = line.twiss4d(chrom=False)
line.configure_radiation(model='mean')
print('Compensating RF energy loss and tapering magnets', flush=True)
line.compensate_radiation_energy_loss(co_guess=orbit_twiss.particle_on_co)

# A 6D calculation is required here: synchrotron motion and damping are included.
print('Computing 6D radiation optics and damping times', flush=True)
radiation_twiss = line.twiss(method='6d', radiation_analysis=True,
    radiation_method='full', chrom=False,
    steps_R_matrix=STEPS_R_MATRIX)
twiss_emittances = np.array([radiation_twiss.eq_gemitt_x,
    radiation_twiss.eq_gemitt_y, radiation_twiss.eq_gemitt_zeta])
damping_rates = np.asarray(radiation_twiss.damping_constants_turns)
if not np.all(np.isfinite(damping_rates) & (damping_rates > 0)):
    raise ValueError(f'All three modes must be damped: {damping_rates}')
damping_turns = 1 / damping_rates
burn_in_turns = int(np.ceil(BURN_IN_DAMPING_TIMES * damping_turns.max() / TURNS_PER_BLOCK)) * TURNS_PER_BLOCK
sampling_turns = int(np.ceil(SAMPLE_DAMPING_TIMES * damping_turns.max() / TURNS_PER_BLOCK)) * TURNS_PER_BLOCK
total_turns = burn_in_turns + sampling_turns
print(f'Amplitude damping times [turns]: {damping_turns}', flush=True)
print(f'Linear equilibrium emittances [m]: {twiss_emittances}', flush=True)
print(f'Tracking {NUM_PARTICLES} particles: {burn_in_turns} transient + '
      f'{sampling_turns} sampling turns', flush=True)

# Let Xtrack collect moments and compute covariance-derived emittances.
line.discard_tracker()
monitor = xt.BeamStatsMonitor(start_at_turn=0, stop_at_turn=total_turns,
    every_n_turns=1,
    output_file=OUTPUT_DIR / 'emittance_progress.h5',
    stats=['num_particles', 'gemitt_x', 'gemitt_y', 'gemitt_zeta',
           'gemitt_x_projected', 'gemitt_y_projected', 'gemitt_zeta_projected',
           'sigma_delta', 'sigma_zeta', 'sigma_x', 'sigma_y', 'mean_x', 'mean_y'])
line.insert('emittance_monitor', monitor, at=0)
aperture = install_start_aperture(line, APERTURE_RADIUS, start=START)
line.build_tracker(_context=xo.ContextCpu(omp_num_threads=TRACKING_THREADS))
monitor = line.get('emittance_monitor')

# Initialize all three modes around the radiating closed orbit, including
# dispersion and coupling through the 6D W matrix. Then seed photon emission.
line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
line.configure_radiation(model='quantum')
closed_orbit = radiation_twiss.particle_on_co
rng = np.random.default_rng(RADIATION_SEED)
initial_emittances = INITIAL_EMITTANCE_FRACTION * twiss_emittances
normal_coordinates = rng.standard_normal((6, NUM_PARTICLES))
particles = line.build_particles(particle_on_co=closed_orbit,
    W_matrix=radiation_twiss.W_matrix[0], method='6d',
    gemitt_x=initial_emittances[0], gemitt_y=initial_emittances[1],
    gemitt_zeta=initial_emittances[2],
    **dict(zip(('x_norm', 'px_norm', 'y_norm', 'py_norm', 'zeta_norm', 'pzeta_norm'),
               normal_coordinates)))
particles._init_random_number_generator(
    seeds=rng.integers(1, 2**32, size=NUM_PARTICLES, dtype=np.uint32))

# Track in blocks, with progress and an explicit check against particle losses.
tracking_started = perf_counter()
for turn in range(TURNS_PER_BLOCK, total_turns + 1, TURNS_PER_BLOCK):
    line.track(particles, num_turns=TURNS_PER_BLOCK, turn_by_turn_monitor=False)
    monitor.save_to_file()
    if np.any(np.asarray(particles.state) <= 0):
        raise RuntimeError('Particles lost; cannot estimate an untruncated equilibrium bunch')
    elapsed = perf_counter() - tracking_started
    print(f'Turn {turn}/{total_turns} '
          f'({"transient" if turn <= burn_in_turns else "sampling"}): '
          f'{elapsed:.1f} s elapsed, ~{elapsed*(total_turns-turn)/turn:.1f} s remaining', flush=True)
    # Average the per-turn emittances, with the monitor at the ring entrance.
    block_optics = [monitor.optics_from_covariance(turn=sample_turn)
                    for sample_turn in range(turn - TURNS_PER_BLOCK, turn)]
    measured = {f'gemitt_{plane}': np.mean([row[f'gemitt_{plane}'] for row in block_optics])
                for plane in ('x', 'y', 'zeta')}
    print(f'  Mean emittances over turns {turn - TURNS_PER_BLOCK}–{turn - 1}: '
          f'ex={measured["gemitt_x"]*1e12:.3f} (Twiss {twiss_emittances[0]*1e12:.3f}) pm; '
          f'ey={measured["gemitt_y"]*1e12:.4f} (Twiss {twiss_emittances[1]*1e12:.4f}) pm; '
          f'ez={measured["gemitt_zeta"]*1e6:.4f} (Twiss {twiss_emittances[2]*1e6:.4f}) µm',
          flush=True)

# Average only the post-transient snapshots. Adjacent snapshots are correlated;
# compare the two sampling halves instead of treating turns as independent data.
turns = monitor.turns
history = {stat: np.asarray(monitor.get(stat)) for stat in monitor.stats}
mode_emittances = np.column_stack([history[f'gemitt_{plane}'] for plane in ('x', 'y', 'zeta')])
projected_emittances = np.column_stack([history[f'gemitt_{plane}_projected']
                                       for plane in ('x', 'y', 'zeta')])
sample_mask = turns >= burn_in_turns
sample_emittances = mode_emittances[sample_mask]
if not np.all(np.isfinite(sample_emittances)):
    raise ValueError('BeamStatsMonitor could not resolve all three modes in the sampling interval')
equilibrium_emittances = sample_emittances.mean(axis=0)
half_emittances = np.array([half.mean(axis=0) for half in np.array_split(sample_emittances, 2)])
summary = dict(input=str(INPUT.resolve()), seed=SEED, radiation_seed=RADIATION_SEED,
    start_aperture=aperture,
    start=START, num_particles=NUM_PARTICLES, tracking_threads=TRACKING_THREADS,
    radiation='quantum', rf_kicks=True, magnet_tapering=True,
    collective_effects=False, burn_in_turns=burn_in_turns, sampling_turns=sampling_turns,
    sample_every=1, turns_per_block=TURNS_PER_BLOCK,
    amplitude_damping_turns=damping_turns.tolist(),
    mode_order=['x', 'y', 'zeta'], emittance_units='m',
    estimator='BeamStatsMonitor normal-mode emittances from the 6D bunch covariance',
    twiss_emittances=twiss_emittances.tolist(),
    initial_emittance_fraction=INITIAL_EMITTANCE_FRACTION,
    initial_emittances=initial_emittances.tolist(),
    tracking_emittances=equilibrium_emittances.tolist(),
    sampling_half_emittances=half_emittances.tolist(),
    projected_emittances=projected_emittances[sample_mask].mean(axis=0).tolist(),
    sigma_delta=float(history['sigma_delta'][sample_mask].mean()),
    sigma_zeta=float(history['sigma_zeta'][sample_mask].mean()),
    elapsed_seconds=perf_counter() - started)
np.savez_compressed(OUTPUT_DIR / 'emittance_tracking.npz', turns=turns,
    sample_mask=sample_mask,
    twiss_emittances=twiss_emittances, **history)
particles.to_json(OUTPUT_DIR / 'final_particles.json')
(OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2), flush=True)

# Inspect the plateau and compare it with the linear radiation prediction.
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
for mode, ax in enumerate(axes[0]):
    ax.plot(turns, mode_emittances[:, mode]*1e12, label='Tracking: BeamStatsMonitor')
    ax.axhline(twiss_emittances[mode]*1e12, color='black', ls='--', label='Linear radiation Twiss')
    ax.axhline(equilibrium_emittances[mode]*1e12, color='tab:orange', ls=':', label='Sampling mean')
    ax.set_ylabel(f'{"Horizontal" if mode == 0 else "Vertical"} mode emittance [pm]')
axes[0, 0].legend(fontsize=8)
axes[1, 0].plot(turns, history['sigma_delta'])
axes[1, 0].set_ylabel('RMS momentum spread')
axes[1, 1].plot(turns, history['sigma_zeta']*1e3)
axes[1, 1].set_ylabel('RMS bunch length [mm]')
for ax in axes.flat:
    ax.axvline(burn_in_turns, color='grey', ls='--')
    ax.set_xlabel('Turn')
    ax.grid(alpha=.25)
fig.suptitle(f'Seed {SEED}: equilibrium tracking at {START} — RF, radiation and tapering on')
fig.savefig(OUTPUT_DIR / 'emittance_evolution.png', dpi=160)
fig.savefig(OUTPUT_DIR / 'emittance_evolution.pdf')
if SHOW_PLOTS:
    plt.show()
