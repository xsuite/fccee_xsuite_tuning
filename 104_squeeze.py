"""Follow the saved beta squeeze with full errors and adaptive correction steps.

Run with the py313 environment. Progress and resumable checkpoints go to
analysis/desqueeze/squeezed_phase. Interpolated substeps use the actual clean
optics as their targets.
Compute the destination responses and SVDs before each step, then reuse them
in memory for its correction iterations. Steps reduce the scheduled beta factor
by 50% initially, with 50% maximum and 1% minimum reductions. Allow ten correction
iterations per trial; restore and halve the logarithmic interval on failure.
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
from correction_squeeze import (BetaSqueezeSteps, OpticsProgram,
                                retarget_correction, trial_squeeze_step, polish_final_optics)
from commissioning_readiness import CommissioningReadiness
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
    parser.add_argument('--max-position', type=float,
                        help='Optional early stop at this optics index (default: nominal endpoint)')
    parser.add_argument('--max-iterations', type=int, default=10)
    parser.add_argument('--polish-max-iterations', type=int, default=40)
    parser.add_argument('--initial-reduction', type=float, default=.30,
                        help='Initial fractional reduction in nominal beta (0.30 means 30%%)')
    parser.add_argument('--max-reduction', type=float, default=.50)
    parser.add_argument('--min-reduction', type=float, default=.01)
    parser.add_argument('--phase-noise-rms', type=float,
                        help='RMS per measured phase advance in turns (default 1e-4, or saved value; 0 disables)')
    parser.add_argument('--phase-noise-seed', type=int,
                        help='Start a new phase-measurement random stream with this seed')
    args = parser.parse_args()
    if not 0 < args.min_reduction <= args.initial_reduction <= args.max_reduction < 1:
        parser.error('Require 0 < min-reduction <= initial-reduction <= max-reduction < 1')
    if args.max_iterations < 1:
        parser.error('max-iterations must be positive')
    if args.polish_max_iterations < 1:
        parser.error('polish-max-iterations must be positive')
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
    if args.max_position is None:
        args.max_position = len(offsets)-1.
    if not 0 < args.max_position <= len(offsets)-1:
        raise ValueError('Invalid final optics position')
    log('Loading corrected large-beta machine and clean reference')
    line = xt.load(args.resume or args.input or HERE / 'analysis/desqueeze/corrected_phase/machine.json')
    if not args.resume and line.metadata.get('phase_correction', {}).get('ready_for_squeeze') is False:
        raise ValueError('Commissioning checkpoint is not ready for squeeze; inspect its failed_criteria')
    if line.element_names[0] != 'septum':
        raise ValueError('Squeeze requires a septum-first commissioning checkpoint')
    if line['on_errors'] != 1. or line['on_nonlinear'] != 1.:
        raise ValueError('Squeeze requires full errors and nonlinear strengths')
    saved_squeeze = line.metadata.get('beta_squeeze', {}) if args.resume else {}
    if args.resume and saved_squeeze.get('step_units') != 'log_beta_factor':
        raise ValueError('Resume requires a checkpoint with logarithmic beta-factor steps')
    if [p['index'] for p in manifest['points']] != list(range(len(offsets))):
        raise ValueError('Optics manifest points are not in index order')
    steps = BetaSqueezeSteps([p['beta_factor'] for p in manifest['points']],
        initial_reduction=args.initial_reduction, max_reduction=args.max_reduction,
        min_reduction=args.min_reduction, log_step=saved_squeeze.get('next_log_step'))
    readiness = CommissioningReadiness()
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
    if args.max_position < program.position:
        raise ValueError('Final position precedes the resumed machine')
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
                    optimizer_settings={'optics': readiness.optics_settings()},
                    initialize=False, log=details)
                correction.commissioning_readiness = readiness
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
    initial_response_position = steps.target(program.position, args.max_position)
    correction, orbit = build_responses(initial_response_position)
    attempts = previous.get('attempts', []).copy()
    accepted = [row for row in previous.get('accepted', [])
                if row['position'] < program.position]
    failure = None

    def state_record():
        tw = correction.last_accepted_twiss
        return dict(position=program.position,
                    beta_factor=steps.factor_at(program.position),
                    betx_ip={ip: float(tw['betx', ip]) for ip in correction.ip_names},
                    bety_ip={ip: float(tw['bety', ip]) for ip in correction.ip_names},
                    metrics=correction.compute_metrics(tw),
                    original_optics_goal_diagnostic=bool(corr_optics.goal(correction.optimizers.optics, tw)),
                    goals=correction.goal_status(tw),
                    max_orbit_kicks={p: float(np.max(np.abs(line.get(circuits['orbit'][p]['knobs'])))) for p in 'xy'})

    def save_report(status):
        report = dict(status=status, failure_reason=failure, optics_observables=args.optics_observables,
                      elapsed_seconds=previous.get('elapsed_seconds', 0.)+perf_counter()-started,
                      on_errors=float(line['on_errors']), on_nonlinear=float(line['on_nonlinear']),
                      readiness_settings=readiness.settings(),
                      polishing=getattr(correction, 'polishing_report', None),
                      settings=dict(max_iterations=args.max_iterations,
                                    polish_max_iterations=args.polish_max_iterations,
                                    initial_reduction=args.initial_reduction,
                                    max_reduction=args.max_reduction, min_reduction=args.min_reduction,
                                    step_units='log_beta_factor', next_log_step=steps.log_step,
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
            step_units='log_beta_factor', next_log_step=steps.log_step,
            polishing=getattr(correction, 'polishing_report', None),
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
    refreshed_at = initial_response_position
    save_report('running')
    try:
        while program.position < args.max_position - 1e-10:
            start_position = program.position
            target = steps.target(start_position, args.max_position)
            attempted_log_step = steps.attempted_log_step(start_position, target)
            # Use the response for the destination optics before the first trial.
            if abs(target-refreshed_at) > 1e-10:
                # Keep accepted state/diagnostics for failure checkpointing, but
                # never hold two generations of dense matrices/SVDs together.
                correction.release_responses(orbit)
                correction, orbit = build_responses(target, correction.last_accepted_twiss)
                refreshed_at = target
            log(f'Trying {start_position:.6f} -> {target:.6f}; '
                f'beta factor {steps.factor_at(target):.6f}; '
                f'reduction {-np.expm1(-attempted_log_step)*100:.3f}%')
            start = perf_counter()
            reason = None
            correction.fixed_strength_iterations = 0
            correction.last_orbit_recovery_budget = None
            try:
                reference = reference_at(target)
                with redirect_stdout(detail), redirect_stderr(detail):
                    success = trial_squeeze_step(correction, program, target, reference,
                        lambda c: correct_from_threading(c, max_iterations=args.max_iterations,
                            orbit_corrections=orbit, startup_iterations=0))
                if not success:
                    reason = correction.failure_reason
            except correction.correction_errors as err:
                success = False
                reason = f'{type(err).__name__}: {err}'
            iterations = correction.fixed_strength_iterations
            attempts.append(dict(start=start_position, target=target, success=success, iterations=iterations,
                                 seconds=perf_counter()-start, reason=reason,
                                 orbit_recovery_budget=correction.last_orbit_recovery_budget,
                                 log_step=attempted_log_step,
                                 beta_reduction=float(-np.expm1(-attempted_log_step))))
            if success:
                record = state_record()
                accepted.append(record)
                log(f'Accepted {target:.6f} in {iterations} iterations; '
                    f'beta_y(IPD)={record["bety_ip"]["ipd"]*1e3:.6f} mm; '
                    f'max kicks x/y={record["max_orbit_kicks"]["x"]*1e6:.2f}/'
                    f'{record["max_orbit_kicks"]["y"]*1e6:.2f} urad')
                steps.accept(iterations)
                # Overwrite one restart checkpoint; retain no per-step machines.
                checkpoint('checkpoint.json')
            else:
                log(f'Rejected {target:.6f}: {reason}; restored position {program.position:.6f}')
                if not steps.reject(start_position, target):
                    failure = (f'Minimum beta reduction {args.min_reduction*100:g}% '
                               f'reached at position {program.position:.6f}: {reason}')
                    break
            save_report('running')
        complete = program.position >= args.max_position - 1e-10
        if complete and program.position >= len(offsets)-1-1e-10:
            log('Polishing final optics: coupling target 3e-4; other readiness limits unchanged')
            with redirect_stdout(detail), redirect_stderr(detail):
                polish_final_optics(correction, orbit,
                                    max_iterations=args.polish_max_iterations, log=details)
            log('Polishing:', correction.polishing_report['status'],
                f'|C-|={correction.polishing_report["after_c_minus"]:.6g}')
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
