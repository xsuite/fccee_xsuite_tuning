"""Thread and close the trajectory at full errors and nonlinear strengths.

Correct successive short sections with cached SVDs and the installed orbit
knobs. The clean machine supplies response optics only. The actual trajectory
is always measured with full errors and sextupoles, without radiation in 4D.
Refine the full pass, close the endpoint with the final section's correctors,
and check periodic Twiss. Reuse the loaded machine and clean response optics
throughout; save both the threaded checkpoint and the final closed trajectory.
"""

from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import xtrack as xt
from corr_second_order_chrom import disable_arc_octupole_correction

from corr_orbit import (DEFAULT_ORBIT_CORR_SETTINGS,
                        build_single_pass_corr_optimizer, correct_single_pass,
                        orbit_error)


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'analysis' / 'desqueeze' / 'fccee_z_lcc_desqueezed_errors.json'
THREADED_OUTPUT = HERE / 'analysis' / 'desqueeze' / 'fccee_z_lcc_threaded.json'
OUTPUT = HERE / 'analysis' / 'desqueeze' / 'fccee_z_lcc_closed_trajectory.json'
SECTION_LENGTH = 500.  # m
MAX_ITERATIONS = 12
CLOSURE_SECTION_LENGTH = 2000.  # m upstream of the ring end
CLOSURE_MAX_ITERATIONS = 30
LAUNCH = dict(x=0., px=0., y=0., py=0., zeta=0., delta=0.)
settings = copy(DEFAULT_ORBIT_CORR_SETTINGS)
settings.orbit_tol = 5e-5  # m, commissioning target
settings.rcond = 1e-4

line = xt.load(INPUT)
disable_arc_octupole_correction(line)
line.configure_radiation(model=None)
# The reference has the same BPMs/correctors and no errors; it is not a ramp.
line['on_errors'] = 0.
tw_ref = line.twiss4d(chrom=False)
line['on_errors'] = 1.
line['on_nonlinear'] = 1.

coordinates = LAUNCH.copy()
start_index = 0
n_svd = 0
history = []
t0 = perf_counter()
threading_complete = False
try:
    while start_index < len(line.element_names) - 1:
        end_index = min(int(np.searchsorted(
            tw_ref.s, tw_ref.s[start_index] + SECTION_LENGTH)),
            len(line.element_names) - 1)
        start, end = tw_ref.name[[start_index, end_index]]
        init = xt.TwissInit(element_name=start, betx=1., bety=1., **coordinates)
        optimizers = [build_single_pass_corr_optimizer(
            line, tw_ref, plane=plane, start=start, end=end, init=init,
            settings=settings) for plane in 'xy']
        tw_section, converged = correct_single_pass(
            line, optimizers, start=start, end=end, init=init,
            max_iterations=MAX_ITERATIONS)
        n_svd += sum(opt.response._svd is not None for opt in optimizers)
        rms = [float(np.sqrt(np.mean(orbit_error(opt, tw_section)**2)))
               for opt in optimizers]
        history.append(dict(s=float(tw_ref.s[end_index]), rms=rms, converged=converged))
        print(f's = {tw_ref.s[end_index]:.1f} m: BPM RMS = '
              f'{1e6*rms[0]:.1f}, {1e6*rms[1]:.1f} um; '
              f'goal met = {converged}; SVDs = {n_svd}', flush=True)
        coordinates = {key: float(tw_section[key, end]) for key in coordinates}
        start_index = end_index

    # Remove section-boundary residuals with just two full-ring decompositions,
    # cached across every iteration and backtracking attempt.
    print('Refining the full single-pass trajectory (two cached SVDs)', flush=True)
    start, end = line.element_names[0], line.element_names[-1]
    launch_init = xt.TwissInit(element_name=start, betx=1., bety=1., **LAUNCH)
    init = launch_init
    full_settings = copy(settings)
    full_settings.rcond = 1e-6
    optimizers_full = [build_single_pass_corr_optimizer(
        line, tw_ref, plane=plane, start=start, end=end, init=init,
        settings=full_settings) for plane in 'xy']
    tw_pass, full_converged = correct_single_pass(
        line, optimizers_full, start=start, end=end, init=init,
        max_iterations=MAX_ITERATIONS)
    n_svd += sum(opt.response._svd is not None for opt in optimizers_full)
    rms_full = [float(np.sqrt(np.mean(orbit_error(opt, tw_pass)**2)))
                for opt in optimizers_full]
    print('Full-pass BPM RMS [um]:', np.array(rms_full) * 1e6, flush=True)
    print('Endpoint x, px, y, py:',
          [float(tw_pass[key, end]) for key in ('x', 'px', 'y', 'py')], flush=True)
    threading_complete = True
finally:
    line.metadata['single_pass_threading'] = dict(
        complete=threading_complete, last_s=float(tw_ref.s[start_index]),
        history=history, svd_count=n_svd)
    output = (THREADED_OUTPUT if threading_complete
              else THREADED_OUTPUT.with_name('threading_partial.json'))
    line.to_json(output, indent=None)
    print(f'Saved {output}; elapsed {perf_counter() - t0:.1f} s', flush=True)

# Close the endpoint using only the final section; keep upstream threading fixed.
entrance, end = line.element_names[0], line.element_names[-1]
tw_before = tw_pass
closure_start_index = int(np.searchsorted(
    tw_ref.s, tw_ref.s[-1] - CLOSURE_SECTION_LENGTH))
start = tw_ref.name[closure_start_index]
incoming = {key: float(tw_before[key, start]) for key in LAUNCH}
init = xt.TwissInit(element_name=start, betx=1., bety=1., **incoming)
closure_settings = copy(settings)
closure_settings.rcond = 1e-10
optimizers_closure = [build_single_pass_corr_optimizer(
    line, tw_ref, plane=plane, start=start, end=end, init=init,
    settings=closure_settings, endpoint_targets=LAUNCH,
    endpoint_weights=(1000., 1000.)) for plane in 'xy']

print('Correcting final section:', start, 'to', end, flush=True)
print('Initial endpoint x, px, y, py:',
      [float(tw_before[key, end]) for key in ('x', 'px', 'y', 'py')], flush=True)
closure_t0 = perf_counter()
tw_section, closure_converged = correct_single_pass(
    line, optimizers_closure, start=start, end=end, init=init,
    max_iterations=CLOSURE_MAX_ITERATIONS, min_step=1 / 1024)
tw_pass = line.twiss4d(start=entrance, end=end, init=launch_init,
                       only_orbit=True, chrom=False)
endpoint_error = {key: float(tw_pass[key, end] - LAUNCH[key])
                  for key in ('x', 'px', 'y', 'py')}
print('Final endpoint mismatch:', endpoint_error, flush=True)
print('Final-section BPM RMS [um]:', [
    1e6 * np.sqrt(np.mean(orbit_error(opt, tw_section)**2))
    for opt in optimizers_closure], flush=True)
print('All closure goals met:', closure_converged,
      'elapsed [s]:', perf_counter() - closure_t0, flush=True)

tw = None
twiss_error = None
try:
    tw = line.twiss4d(chrom=False, co_guess=LAUNCH)
except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
    twiss_error = f'{type(err).__name__}: {err}'
    print('Periodic Twiss failed:', twiss_error, flush=True)
else:
    print('Periodic 4D Twiss converged (chrom=False). Tunes:', tw.qx, tw.qy)
    print(tw.rows[['ipa', 'ipd', 'ipg', 'ipj']].cols['betx bety x y'])

line.metadata['trajectory_closure'] = dict(
    goals_met=bool(closure_converged), endpoint_error=endpoint_error,
    periodic_twiss_succeeded=tw is not None, twiss_error=twiss_error,
    svd_count=sum(opt.response._svd is not None for opt in optimizers_closure))
line.to_json(OUTPUT, indent=None)
print(f'Saved {OUTPUT}; total elapsed {perf_counter() - t0:.1f} s')
