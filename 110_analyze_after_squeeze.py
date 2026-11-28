"""Assess the phase-corrected squeeze: optics errors and tunes versus delta.

Mirror 003 for the output of 104_squeeze.py. Edit INPUT to inspect a
commissioning or intermediate squeeze checkpoint instead. The clean comparison
uses the same saved squeeze controls, with errors and correction trims removed.
Artificial arc octupole trims are disabled in both copies.

Clean and corrected machines are scanned on the same starting-momentum offset
grid. Both beta beating curves use the clean prepared nominal lattice. RF phases
are fixed during each scan; magnet taper settings and dedicated trims are retained.
Orbit is in lattice coordinates, not the BPM measurement frame. Both are
sampled at BPM entrances and ipa/ipd/ipg/ipj. Failed Twiss points remain NaN.
"""

from pathlib import Path
from time import perf_counter
import json

import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt
from twiss_settings import compensate_rf_phases
from correction_workflow import prepare_reference
from corr_second_order_chrom import disable_arc_octupole_correction

# Scan offsets from each machine's nominal starting delta, with RF phases fixed.
HERE = Path(__file__).resolve().parent
INPUT = HERE / 'analysis/desqueeze/squeezed_phase/machine.json'
CLEAN_INPUT = INPUT  # Independent reload, with errors/trims removed at the same squeeze position.
OUTPUT_DIR = HERE / 'analysis/desqueeze/momentum_scan_phase'
TWISS_METHOD = '4d'
RADIATION_MODEL = None

DELTA_MAX = 0.01
NUM_POINTS = 21                     # Odd, so zero is included; spacing 0.001.
SHOW_PLOTS = True                   # Set False for batch runs.
MAX_CONTINUATION_STEP = 5e-4
MIN_CONTINUATION_STEP = 1e-6
MAX_TUNE_STEP = 0.25                # Reject ambiguous/discontinuous mode branches.
IPS = ['ipa', 'ipd', 'ipg', 'ipj']
STEPS_R_MATRIX = dict(dx=1e-8, dpx=1e-9, dy=1e-8, dpy=1e-9,
                      dzeta=1e-7, ddelta=1e-8)


def scan_momentum(line, tw0, deltas, indices, settings, label):
    """Continue one machine independently in both delta directions."""
    zero = len(deltas) // 2
    data = {key: np.full((len(deltas), len(indices)), np.nan)
            for key in ('x', 'y', 'betx', 'bety')}
    tunes = np.full((len(deltas), 2), np.nan)
    errors = [''] * len(deltas)
    reached_delta = np.full(len(deltas), np.nan)
    failures = (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError)

    # Follow each sign independently from zero. Halve a failed step, retaining
    # only accepted seeds; intermediate points are not substituted for grid points.
    for branch in ([zero] + list(range(zero + 1, len(deltas))),
                   list(range(zero - 1, -1, -1))):
        seed, current = tw0, 0.
        for position, ii in enumerate(branch):
            target = deltas[ii]
            step = min(MAX_CONTINUATION_STEP, abs(target - current))
            try:
                while abs(target - current) > 1e-14:
                    trial = current + np.sign(target - current) * step
                    try:
                        candidate = line.twiss(
                            delta0=tw0.delta[0] + trial, co_guess=seed.particle_on_co, **settings)
                        if not np.all(np.isfinite([candidate.qx, candidate.qy])):
                            raise ValueError('Nonfinite tunes')
                        tune_step = np.array([candidate.qx - seed.qx,
                                              candidate.qy - seed.qy])
                        if np.max(np.abs(tune_step)) > MAX_TUNE_STEP:
                            raise ValueError(f'Discontinuous tune branch: ΔQ={tune_step}')
                    except failures:
                        step /= 2
                        if step < MIN_CONTINUATION_STEP:
                            raise
                        continue
                    seed, current = candidate, trial
                    step = min(MAX_CONTINUATION_STEP, 2 * step, abs(target - current))
                tunes[ii] = seed.qx, seed.qy
                for key in data:
                    data[key][ii] = seed[key][indices]
                print(f'{label}: delta={target:+.6f}: Qx={seed.qx:.9f} Qy={seed.qy:.9f}', flush=True)
            except failures as err:
                errors[ii] = f'{type(err).__name__}: {err}'
                print(f'{label}: FAILED delta={target:+.6f}, last reached {current:+.8f}: '
                      f'{errors[ii]}', flush=True)
                reached_delta[ii] = current
                # Further points on this branch cannot be reached continuously.
                # Do not jump across an unresolved region to a different orbit.
                for pending in branch[position + 1:]:
                    errors[pending] = f'Not reached beyond failed delta={target:+.6f}'
                    reached_delta[pending] = current
                    print(f'{label}: delta={deltas[pending]:+.6f}: {errors[pending]}', flush=True)
                break
            reached_delta[ii] = current

    return data, tunes, errors, reached_delta



def on_momentum_diagnostics(line, tw, reference):
    """Report measurable BPM optics and the IP diagnostics left out of correction."""
    names = line.metadata['correction_knobs']['orbit']['x']['monitors']
    indices = np.sort(tw.rows.indices[names])
    phase_errors, beta_rms, dispersion_rms = [], [], []
    for p in 'xy':
        phase = tw['mu'+p][indices]
        ideal = reference['mu'+p][indices]
        advances = np.diff(np.r_[phase, phase[0]+tw['q'+p]])
        ideal_advances = np.diff(np.r_[ideal, ideal[0]+reference['q'+p]])
        phase_errors.append(float(np.sqrt(np.mean((advances-ideal_advances)**2))))
        beta_rms.append(float(np.sqrt(np.mean((tw['bet'+p][indices]/reference['bet'+p][indices]-1)**2))))
        dispersion_rms.append(float(np.sqrt(np.mean((tw['d'+p][indices]-reference['d'+p][indices])**2))))
    return dict(
        phase_error_rms_turns=phase_errors, beta_beating_rms_bpm=beta_rms,
        dispersion_error_rms_bpm_m=dispersion_rms,
        tunes=[float(tw.qx), float(tw.qy)],
        tune_error=[float(tw.qx-reference.qx), float(tw.qy-reference.qy)],
        chromaticities=[float(tw.dqx), float(tw.dqy)],
        second_order_chromaticity=[float(tw.ddqx/2), float(tw.ddqy/2)],
        second_order_convention='Q double-prime / 2; diagnostic only',
        ip={ip:{key:dict(corrected=float(tw[key,ip]), clean=float(reference[key,ip]))
                for key in ('betx','bety','alfx','alfy','dx','dy','x','y')} for ip in IPS})


def main():
    if (not np.isfinite(DELTA_MAX) or DELTA_MAX <= 0
            or NUM_POINTS < 3 or NUM_POINTS % 2 != 1):
        raise ValueError('Require DELTA_MAX > 0 and an odd NUM_POINTS >= 3')
    started = perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print('Loading', INPUT, flush=True)
    line = xt.load(INPUT, with_progress=False)
    settings = dict(method=TWISS_METHOD, chrom=False, steps_R_matrix=STEPS_R_MATRIX)
    def prepare(machine, clean=False):
        disable_arc_octupole_correction(machine)
        machine.configure_radiation(model=RADIATION_MODEL)
        if clean:
            return prepare_reference(machine, method=TWISS_METHOD, steps_R_matrix=STEPS_R_MATRIX)
        if TWISS_METHOD == '4d':
            co_guess = machine.metadata.get('orbit_guesses', {}).get(machine.element_names[0])
            return machine.twiss(delta0=0., co_guess=co_guess, delta_chrom=2e-4,
                                 **{**settings, 'chrom': True})
        co_guess = compensate_rf_phases(machine)
        return machine.twiss(zeta0=0., co_guess=co_guess, delta_chrom=2e-4,
                             **{**settings, 'chrom': True})
    tw0 = prepare(line)
    clean_line = xt.load(CLEAN_INPUT, with_progress=False)
    reference = prepare(clean_line, clean=True)
    np.testing.assert_array_equal(tw0.name, reference.name)
    diagnostics = on_momentum_diagnostics(line, tw0, reference)
    print('On-momentum diagnostics:', json.dumps(diagnostics, indent=2), flush=True)
    circuits = line.metadata['correction_knobs']
    names = list(dict.fromkeys(circuits['orbit']['x']['monitors'] + IPS))
    indices = tw0.rows.indices[names]
    s = tw0.s[indices]
    deltas = np.linspace(-DELTA_MAX, DELTA_MAX, NUM_POINTS)
    zero = NUM_POINTS // 2
    deltas[zero] = 0.
    clean_data, clean_tunes, clean_errors, clean_reached_delta = scan_momentum(
        clean_line, reference, deltas, indices, settings, 'Clean')
    data, tunes, errors, reached_delta = scan_momentum(
        line, tw0, deltas, indices, settings, 'Corrected')

    beta_reference = np.array([reference.betx[indices], reference.bety[indices]])
    beating = np.stack([data['betx'], data['bety']], axis=1) / beta_reference - 1
    clean_beating = np.stack([clean_data['betx'], clean_data['bety']], axis=1) / beta_reference - 1
    np.savez_compressed(OUTPUT_DIR / 'momentum_scan.npz',
                        delta=deltas, name=np.array(names), s=s, tunes=tunes,
                        beta_reference=beta_reference, beta_beating=beating,
                        errors=np.array(errors), reached_delta=reached_delta, **data,
                        clean_tunes=clean_tunes, clean_beta_beating=clean_beating,
                        clean_errors=np.array(clean_errors),
                        clean_reached_delta=clean_reached_delta,
                        **{'clean_' + key: value for key, value in clean_data.items()})
    summary = dict(input=str(INPUT.resolve()), clean_input=str(CLEAN_INPUT.resolve()),
                   on_momentum=diagnostics,
                   squeeze_position=line.metadata.get('beta_squeeze', {}).get('position'),
                   clean_reference='same saved optics with errors and correction trims removed',
                   artificial_arc_octupoles=False,
                   radiation=RADIATION_MODEL,
                   tapering='saved settings' if TWISS_METHOD == '5d' else 'off',
                   method=TWISS_METHOD, start_at=line.element_names[0],
                   delta_definition='offset from each machine starting momentum',
                   observation_points='BPM entrances plus ipa/ipd/ipg/ipj',
                   orbit_coordinates='lattice frame [m], no BPM alignment subtraction',
                   beta_reference='clean prepared machine at zero momentum offset',
                   ideal_tunes=[float(reference.qx), float(reference.qy)],
                   max_continuation_step=MAX_CONTINUATION_STEP,
                   min_continuation_step=MIN_CONTINUATION_STEP,
                   max_tune_step=MAX_TUNE_STEP,
                   failed_points=[dict(delta=float(d), last_reached_delta=float(r), error=e)
                                  for d, r, e in zip(deltas, reached_delta, errors) if e],
                   clean_failed_points=[dict(delta=float(d), last_reached_delta=float(r), error=e)
                                        for d, r, e in zip(deltas, clean_reached_delta, clean_errors) if e],
                   clean_comparison='clean and corrected evaluated at the same delta grid',
                   elapsed_seconds=perf_counter() - started)
    (OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, layout='constrained')
    for jj, plane in enumerate('xy'):
        ax = axes[jj]
        ax.plot(100 * deltas, tunes[:, jj], '.-', color='C0', label='Corrected')
        ax.plot(100 * deltas, clean_tunes[:, jj], '.--', color='C1', label='Clean')
        for machine_errors, color in ((errors, 'C0'), (clean_errors, 'C1')):
            for delta, err in zip(deltas, machine_errors):
                if err:
                    ax.axvline(100 * delta, color=color, alpha=0.15)
        ax.set_ylabel(f'Q{plane}')
        ax.set_xlabel('Δδ at start [%]')
        ax.set_xlim(-100 * DELTA_MAX, 100 * DELTA_MAX)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f'Tunes versus δ; {TWISS_METHOD}; radiation={RADIATION_MODEL}\n'
                 'Blue/orange vertical lines: corrected/clean failed or unreached')
    fig.savefig(OUTPUT_DIR / 'tunes_vs_delta.png', dpi=180)
    if not SHOW_PLOTS:
        plt.close(fig)

    # Overlay absolute beta and show signed beating on separate panels. Use
    # the same BPM/IP observations as the scan, sorted by their ring position.
    order = np.argsort(s)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout='constrained')
    for jj, plane in enumerate('xy'):
        axes[0, jj].plot(s[order] * 1e-3, beta_reference[jj, order],
                         label='Ideal, δ=0', lw=1.5)
        axes[0, jj].plot(s[order] * 1e-3, data['bet' + plane][zero, order],
                         label='Corrected, δ=0', lw=0.8, ls='--')
        axes[0, jj].set_ylabel(f'β{plane} [m]')
        axes[1, jj].plot(s[order] * 1e-3, 100 * beating[zero, jj, order], lw=0.8)
        axes[1, jj].axhline(0, color='grey', lw=0.8)
        axes[1, jj].set_ylabel(f'(β{plane} / β{plane},ideal − 1) [%]')
        axes[1, jj].set_xlabel('s [km]')
        axes[0, jj].legend()
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle(f'On-momentum beta at BPM entrances + four IPs; {TWISS_METHOD}; radiation={RADIATION_MODEL}')
    fig.savefig(OUTPUT_DIR / 'beta_along_ring.png', dpi=180)
    if not SHOW_PLOTS:
        plt.close(fig)

    print(f'Saved {OUTPUT_DIR}; failed/unreached points: '
          f'corrected={sum(bool(e) for e in errors)}, clean={sum(bool(e) for e in clean_errors)}; '
          f'{perf_counter() - started:.1f} s', flush=True)
    if SHOW_PLOTS:
        plt.show()

    return line


if __name__ == '__main__':
    line = main()
