"""Post-polishing df1001/ddelta correction with eight arc circuits.

Run after 104. Input is never overwritten. Progress and detailed refinement logs
are saved alongside the output machine. This stage uses simulated model truth.
"""

import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import xtrack as xt

from corr_chromatic_coupling import (ArcChromaticCouplingKnobs,
                                    DirectArcChromaticCouplingKnobs,
                                    install_arc_skew_sextupoles, correct_chromatic_coupling)
from corr_orbit import RegularizedOrbitCorrection
from corr_phase import configure_phase_measurements
from correction_workflow import FCCeeCorrection, prepare_reference
from commissioning_readiness import CommissioningReadiness
from correction_from_threading import correct_from_threading
from correction_squeeze import polish_final_optics

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE / 'analysis/desqueeze/squeezed_phase/machine.json')
    parser.add_argument('--output', type=Path, default=HERE / 'analysis/desqueeze/chromatic_coupling')
    parser.add_argument('--max-iterations', type=int, default=10)
    parser.add_argument('--refinement-iterations', type=int, default=10)
    parser.add_argument('--polish-iterations', type=int, default=40)
    parser.add_argument('--tolerance', type=float, default=5e-2)
    parser.add_argument('--min-step', type=float, default=1/16)
    parser.add_argument('--observable', choices=['source', 'derivative'], default='derivative',
                        help='Direct off-momentum Twiss derivative (default), or source approximation')
    parser.add_argument('--delta-step', type=float, default=1e-4)
    parser.add_argument('--rdt-target', choices=['both', 'f1001'], default=None,
                        help='Default: f1001 for direct mode, both for source mode; monitor both')
    parser.add_argument('--circuit-step', type=float, default=1e-2,
                        help='Central response probe in k2sL [m^-2 per magnet]')
    args = parser.parse_args()
    if args.rdt_target is None:
        args.rdt_target = 'f1001' if args.observable == 'derivative' else 'both'
    if args.observable != 'derivative' and args.rdt_target != 'both':
        parser.error('--rdt-target f1001 requires --observable derivative')
    if min(args.max_iterations, args.refinement_iterations, args.polish_iterations) < 1:
        parser.error('Iteration budgets must be positive')
    if args.tolerance <= 0 or not 0 < args.min_step <= 1:
        parser.error('Require tolerance > 0 and 0 < min-step <= 1')
    if not 0 < args.delta_step < float('inf') or not 0 < args.circuit_step < float('inf'):
        parser.error('Finite positive delta and circuit steps required')
    if args.input.resolve() == (args.output / 'machine.json').resolve():
        parser.error('Output machine must differ from input')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'progress.log').open('w', buffering=1) as progress, \
            (args.output / 'correction.log').open('w', buffering=1) as detail:
        def log(*parts):
            message = (f'[{datetime.now(ZoneInfo("Europe/Zurich")).isoformat(timespec="seconds")}] '
                       + ' '.join(map(str, parts)))
            print(message, flush=True)
            print(message, file=progress, flush=True)

        def details(*parts):
            print(*parts, file=detail, flush=True)

        started = perf_counter()
        log('Loading', args.input)
        line = xt.load(args.input)
        if line.element_names[0] != 'septum' or line['on_errors'] != 1 or line['on_nonlinear'] != 1:
            raise ValueError('Expected septum-first machine with full errors/nonlinear strengths')
        squeeze = line.metadata.get('beta_squeeze', {})
        if (squeeze.get('polishing') is None
                or abs(squeeze.get('record', {}).get('beta_factor', 0.) - 1.) > 1e-10):
            raise ValueError('Run final squeeze and polishing before this stage')
        line.configure_radiation(model=None)
        installed = install_arc_skew_sextupoles(line)
        log('Installed ideal thin skew sextupoles:',
            sum(map(len, installed['magnet_groups'])), 'magnets on eight arc circuits')
        configure_phase_measurements(line)
        readiness = CommissioningReadiness()
        circuits = line.metadata['correction_knobs']
        controls = circuits['orbit']['x']['knobs'] + circuits['orbit']['y']['knobs']
        for kind in ('coupling', 'optics', 'tunes', 'chromaticity', 'chromatic_coupling'):
            controls += circuits.get(kind, {}).get('knobs', [])
        saved = {k: float(line[k]) for k in controls + ['on_errors', 'on_nonlinear']}
        log('Building clean-model responses for on-momentum refinement; '
            'chromatic targets at septum, no IR knobs')
        try:
            with redirect_stdout(detail), redirect_stderr(detail):
                reference = prepare_reference(line)
                correction = FCCeeCorrection(line, reference_twiss=reference,
                    optics_observables='phase', precompute_orbit_svd=False, initialize=False,
                    optimizer_settings={'optics': readiness.optics_settings()}, log=details)
                correction.commissioning_readiness = readiness
                orbit = [RegularizedOrbitCorrection(line, reference, plane=p) for p in 'xy']
                if args.observable == 'source':
                    knobs = ArcChromaticCouplingKnobs(line, reference)
        finally:
            line.set(saved)
        correction.last_accepted_twiss = correction.twiss(
            co_guess=line.metadata['orbit_guesses']['septum'], chrom=True)
        if args.observable == 'derivative':
            log('Building direct df/delta response on the corrected machine; '
                'all other controls fixed, no noise on this observable')
            knobs = DirectArcChromaticCouplingKnobs(line, correction.last_accepted_twiss,
                delta_step=args.delta_step, knob_step=args.circuit_step,
                steps_r_matrix=correction.steps_r_matrix, targets=args.rdt_target, log=log)
        log(f'Responses ready in {perf_counter()-started:.1f}s; {len(knobs.knobs)} skew-sextupole trims')
        for item in knobs.layout:
            log(item)
        log('Global response:', knobs.response_info)

        def refine(c, event):
            start = perf_counter()
            with redirect_stdout(detail), redirect_stderr(detail):
                ready = correct_from_threading(c, max_iterations=args.refinement_iterations,
                                               orbit_corrections=orbit, startup_iterations=0)
                event['refinement_ready'] = ready
                event['refinement_iterations'] = c.fixed_strength_iterations
                if ready:
                    polish_final_optics(c, orbit, max_iterations=args.polish_iterations, log=details)
                    event['polishing'] = c.polishing_report
            event['refinement_seconds'] = perf_counter() - start
            log(f'Refinement: ready={ready}, {event["refinement_seconds"]:.1f}s; '
                f'|C-|={abs(c.last_accepted_twiss.c_minus):.6g}')
            return ready

        try:
            correct_chromatic_coupling(correction, knobs, refine,
                max_iterations=args.max_iterations, tolerance=args.tolerance,
                min_step=args.min_step, log=log)
        finally:
            report = getattr(correction, 'chromatic_coupling_report', None)
            if report is not None:
                report.update(input=str(args.input.resolve()), elapsed_seconds=perf_counter()-started,
                              refinement_iterations=args.refinement_iterations,
                              polish_iterations=args.polish_iterations)
                line.metadata['chromatic_coupling_correction'] = report
                tw = correction.last_accepted_twiss
                line.metadata['orbit_guesses'] = {
                    n: {k: float(tw[k, n]) for k in ('x', 'px', 'y', 'py', 'zeta', 'delta')}
                    for n in ('septum', 'ipd')}
                line.twiss_default['co_guess'] = line.metadata['orbit_guesses']['septum'].copy()
                assert line['on_errors'] == line['on_nonlinear'] == 1.
                filename = 'partial.json' if report['status'] == 'interrupted' else 'machine.json'
                temporary = args.output / 'machine.tmp.json'
                line.to_json(temporary, indent=None)
                temporary.replace(args.output / filename)
                (args.output / 'report.json').write_text(
                    json.dumps(report, indent=2, default=lambda x: x.tolist()) + '\n')
                log(report['status'], f'peak {report["before_peak"]:.6g} -> {report["after_peak"]:.6g}',
                    'saved', filename)


if __name__ == '__main__':
    main()
