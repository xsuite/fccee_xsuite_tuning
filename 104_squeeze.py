"""Follow the saved beta squeeze with full errors and adaptive correction steps.

Run with the py313 environment. Progress and resumable checkpoints go to
analysis/desqueeze/squeezed_phase. Interpolated substeps use the actual clean
optics as their targets.
Compute the destination responses and SVDs before each step, then reuse them
in memory for its correction iterations. Default steps span ten optics indices,
with at most three correction iterations before retry/halving.
"""

import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import xtrack as xt
import corr_optics

from correction_workflow import (FCCeeCorrection, prepare_reference, DEFAULT_STEPS_R_MATRIX,
                                 disable_arc_octupole_correction)
from correction_from_threading import correct_from_threading
from correction_squeeze import OpticsProgram, retarget_correction, trial_squeeze_step
from corr_orbit import RegularizedOrbitCorrection
from corr_phase import configure_phase_measurements
from commissioning import make_commissioning_line

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--optics-observables', choices=['phase'], default='phase',
                        help=argparse.SUPPRESS)
    parser.add_argument('--resume', type=Path, help='Accepted checkpoint from a previous run')
    parser.add_argument('--response-position', type=float,
                        help='Initial response reference (default: first destination optics)')
    parser.add_argument('--max-position', type=float, default=99.)
    parser.add_argument('--max-iterations', type=int, default=3)
    parser.add_argument('--initial-step', type=float, default=10.)
    parser.add_argument('--max-step', type=float, default=10.)
    parser.add_argument('--min-step', type=float, default=1/64)
    parser.add_argument('--phase-noise-rms', type=float,
                        help='RMS per measured phase advance in turns (default 1e-4, or saved value; 0 disables)')
    parser.add_argument('--phase-noise-seed', type=int,
                        help='Start a new phase-measurement random stream with this seed')
    args = parser.parse_args()
    if not 0 < args.min_step <= args.initial_step <= args.max_step:
        parser.error('Require 0 < min-step <= initial-step <= max-step')
    if args.max_iterations < 1:
        parser.error('max-iterations must be positive')
    output = args.output or HERE / 'analysis/desqueeze/squeezed_phase'
    output.mkdir(parents=True, exist_ok=True)
    progress = (output / 'progress.log').open('a' if args.resume else 'w', buffering=1)
    detail = (output / 'correction.log').open('a' if args.resume else 'w', buffering=1)
    previous = (json.loads((output / 'report.json').read_text())
                if args.resume and (output / 'report.json').exists() else {})
    started = perf_counter()

    def log(*parts):
        stamp = datetime.now(ZoneInfo('Europe/Zurich')).isoformat(timespec='seconds')
        message = f'[{stamp}] ' + ' '.join(map(str, parts))
        print(message, flush=True)
        print(message, file=progress, flush=True)

    def details(*parts):
        print(*parts, file=detail, flush=True)

    optics_dir = HERE / 'analysis/desqueeze/squeeze'
    manifest = json.loads((optics_dir / 'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    offsets = [json.loads((optics_dir / f'optics_{i:03d}.json').read_text())
               for i in range(manifest['n_optics'])]
    if not 0 < args.max_position <= len(offsets)-1:
        raise ValueError('Invalid final optics position')
    log('Loading corrected large-beta machine and clean reference')
    line = xt.load(args.resume or args.input or HERE / 'analysis/desqueeze/corrected_phase/machine.json')
    if not args.resume and line.metadata.get('phase_correction', {}).get('ready_for_squeeze') is False:
        raise ValueError('Commissioning checkpoint is not ready for squeeze; inspect its failed_criteria')
    if line.element_names[0] != 'septum':
        raise ValueError('Squeeze requires a septum-first commissioning checkpoint')
    configure_phase_measurements(line, rms=args.phase_noise_rms, seed=args.phase_noise_seed)
    disable_arc_octupole_correction(line)
    clean = make_commissioning_line(
        xt.load(HERE / 'analysis/desqueeze/fccee_z_lcc_desqueezed_errors.json'))
    for machine in (line, clean):
        machine.configure_radiation(model=None)
        machine.twiss_default['steps_R_matrix'] = DEFAULT_STEPS_R_MATRIX.copy()
    program = OpticsProgram(line, offsets, installed_position=(
        line.metadata['beta_squeeze']['position'] if args.resume else None))
    clean_program = OpticsProgram(clean, offsets)
    circuits = line.metadata['correction_knobs']
    knobs = circuits['orbit']['x']['knobs'] + circuits['orbit']['y']['knobs']
    for name in ('optics', 'coupling', 'tunes', 'chromaticity'):
        knobs += circuits[name]['knobs']
    controls = list(dict.fromkeys(knobs + ['on_errors', 'on_nonlinear']))
    prepare_reference(clean)

    def reference_at(position):
        clean_program.apply(position)
        return clean.twiss(method='4d', chrom=True, delta_chrom=2e-4,
                           co_guess=dict(x=0, px=0, y=0, py=0, zeta=0, delta=0),
                           steps_R_matrix=DEFAULT_STEPS_R_MATRIX.copy())

    builds = previous.get('response_builds', []).copy()

    def build_responses(position, accepted_tw=None):
        log(f'Preparing responses at position {position:.6f}')
        start = perf_counter()
        saved = {name: float(line[name]) for name in controls}
        old_position = program.position
        try:
            program.apply(position)
            with redirect_stdout(detail), redirect_stderr(detail):
                reference = prepare_reference(line)
                correction = FCCeeCorrection(line, reference_twiss=reference,
                    optics_observables='phase', precompute_orbit_svd=False,
                    initialize=False, log=details)
                orbit = [RegularizedOrbitCorrection(line, reference, plane=p) for p in 'xy']
        finally:
            program.apply(old_position)
            line.set(saved)
        correction.last_accepted_twiss = accepted_tw if accepted_tw is not None else correction.twiss(
            co_guess=line.metadata['orbit_guesses'][line.element_names[0]], chrom=False)
        retarget_correction(correction, reference_at(old_position))
        svd_count = (sum(opt.response._svd is not None
                         for opt in vars(correction.optimizers).values())
                     +sum(opt.svd_count for opt in orbit))
        builds.append(dict(position=position, seconds=perf_counter()-start, svd_count=svd_count))
        log(f'Responses ready ({builds[-1]["seconds"]:.1f}s); {svd_count} SVDs prepared')
        return correction, orbit

    # The starting machine is already corrected: prepare the first destination
    # directly instead of a response that no correction step will use.
    initial_response_position = (min(program.position+args.initial_step, args.max_position)
                                 if args.response_position is None
                                 else args.response_position)
    correction, orbit = build_responses(initial_response_position)
    attempts = previous.get('attempts', []).copy()
    accepted = [row for row in previous.get('accepted', [])
                if row['position'] < program.position]
    failure = None
    last_checkpoint = program.position

    def state_record():
        tw = correction.last_accepted_twiss
        return dict(position=program.position,
                    beta_factor=5**(1-program.position/99),
                    betx_ip={ip: float(tw['betx', ip]) for ip in correction.ip_names},
                    bety_ip={ip: float(tw['bety', ip]) for ip in correction.ip_names},
                    metrics=correction.compute_metrics(tw),
                    original_optics_goal_diagnostic=bool(corr_optics.goal(correction.optimizers.optics, tw)),
                    goals={name: bool(opt.goal(tw)) for name,opt in vars(correction.optimizers).items()},
                    max_orbit_kicks={p: float(np.max(np.abs(line.get(circuits['orbit'][p]['knobs'])))) for p in 'xy'})

    def save_report(status):
        report = dict(status=status, failure_reason=failure, optics_observables=args.optics_observables,
                      elapsed_seconds=previous.get('elapsed_seconds', 0.)+perf_counter()-started,
                      on_errors=float(line['on_errors']), on_nonlinear=float(line['on_nonlinear']),
                      orbit_penalty=10.,
                      settings=dict(max_iterations=args.max_iterations, initial_step=args.initial_step,
                                    max_step=args.max_step, min_step=args.min_step,
                                    max_position=args.max_position,
                                    delta_chrom=correction.delta_chrom,
                                    steps_R_matrix=correction.steps_r_matrix,
                                    optics=vars(correction.optimizers.optics.settings)),
                      response_builds=builds, attempts=attempts, accepted=accepted)
        temporary = output / 'report.tmp.json'
        temporary.write_text(json.dumps(report, indent=2, default=lambda x: x.tolist())+'\n')
        temporary.replace(output / 'report.json')

    def checkpoint(filename):
        tw = correction.last_accepted_twiss
        assert line['on_errors'] == line['on_nonlinear'] == 1.
        line.metadata['beta_squeeze'] = dict(position=program.position,
            optics_observables=args.optics_observables,
            source='analysis/desqueeze/squeeze/manifest.json', record=state_record())
        line.metadata['orbit_guesses'] = {
            name: {key: float(tw[key, name]) for key in ('x','px','y','py','zeta','delta')}
            for name in dict.fromkeys([line.element_names[0], 'ipd', 'septum'])}
        line.twiss_default['co_guess'] = line.metadata['orbit_guesses'][line.element_names[0]].copy()
        temporary = output / 'machine.tmp.json'
        line.to_json(temporary, indent=None)
        temporary.replace(output / filename)
        log(f'Saved {filename} at position {program.position:.6f}')

    accepted.append(state_record())
    step = args.initial_step
    refreshed_at = initial_response_position
    force_initial_orbit = False
    save_report('running')
    try:
        while program.position < args.max_position - 1e-10:
            target = min(program.position + step, args.max_position)
            # Use the response for the destination optics before the first trial.
            if abs(target-refreshed_at) > 1e-10:
                correction, orbit = build_responses(target, correction.last_accepted_twiss)
                refreshed_at = target
            log(f'Trying {program.position:.6f} -> {target:.6f}; beta factor {5**(1-target/99):.6f}')
            start = perf_counter()
            reason = None
            correction.fixed_strength_iterations = 0
            try:
                reference = reference_at(target)
                with redirect_stdout(detail), redirect_stderr(detail):
                    success = trial_squeeze_step(correction, program, target, reference,
                        lambda c: correct_from_threading(c, max_iterations=args.max_iterations,
                            orbit_penalty=10., orbit_corrections=orbit, startup_iterations=0,
                            force_initial_orbit=force_initial_orbit))
                if not success:
                    reason = correction.failure_reason
            except correction.correction_errors as err:
                success = False
                reason = f'{type(err).__name__}: {err}'
            iterations = correction.fixed_strength_iterations
            attempts.append(dict(target=target, success=success, iterations=iterations,
                                 seconds=perf_counter()-start, reason=reason,
                                 force_initial_orbit=force_initial_orbit))
            if success:
                force_initial_orbit = False
                record = state_record()
                accepted.append(record)
                log(f'Accepted {target:.6f} in {iterations} iterations; '
                    f'beta_y(IPD)={record["bety_ip"]["ipd"]*1e3:.6f} mm; '
                    f'max kicks x/y={record["max_orbit_kicks"]["x"]*1e6:.2f}/'
                    f'{record["max_orbit_kicks"]["y"]*1e6:.2f} urad')
                if target-last_checkpoint >= 5:
                    checkpoint('checkpoint.json')
                    last_checkpoint = target
                if iterations <= 4:
                    step = min(step*1.5, args.max_step)
                elif iterations >= 12:
                    step = max(step*.75, args.min_step)
            else:
                log(f'Rejected {target:.6f}: {reason}; restored position {program.position:.6f}')
                # The response already belongs to the destination optics.
                if not force_initial_orbit:
                    force_initial_orbit = True
                    log('Retrying with an initial orbit cleanup, even if BPM RMS is within goal')
                else:
                    # Use the attempted distance, including an endpoint-clipped
                    # step; otherwise several halvings retry the same endpoint.
                    step = (target-program.position)/2
                    force_initial_orbit = False
                    if step < args.min_step:
                        failure = f'Minimum squeeze step reached at {program.position:.6f}: {reason}'
                        break
            save_report('running')
        complete = program.position >= args.max_position - 1e-10
        checkpoint('machine.json' if complete else 'partial.json')
        save_report('complete' if complete else 'stalled')
        log('Squeeze complete' if complete else failure)
    except BaseException:
        checkpoint('partial.json')
        save_report('interrupted')
        raise
    return line, correction, program, orbit


if __name__ == '__main__':
    line, correction, program, orbit = main()
