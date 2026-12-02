"""Thread, check the closed orbit, and clean it using the specified corrector strength weight search."""

import argparse
from copy import copy
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt

from commissioning_io import save_threading, save_orbit_cleanup
from corr_orbit import OrbitMeasurement
from corr_threading import thread_trajectory, close_trajectory
from orbit_cleanup import DEFAULT_ORBIT_CLEANUP_SETTINGS, OrbitCleanup


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'experiments' / 'commissioning' / 'prepared.json'
OUTPUT_DIR = HERE / 'experiments' / 'commissioning'
SECTION_LENGTH = 2000.
BPM_TOL = 50e-6
MAX_ITERATIONS = 5
MAX_BACKTRACKS = 4
BOUNDARY_WINDOW = 2000.
BOUNDARY_MAX_ITERATIONS = 30
BOUNDARY_MAX_BACKTRACKS = 10
BOUNDARY_RCOND = 1e-10
CLEANUP_SETTINGS = copy(DEFAULT_ORBIT_CLEANUP_SETTINGS)


def run(input_file=INPUT, output_dir=OUTPUT_DIR, *, resume_threaded=False,
        show_plots=True):
    """Run the staged example, or resume cleanup from its threading checkpoint.

    Parameters
    ----------
    input_file : path-like, optional
        Prepared machine from ``100_prepare_machine.py``. Ignored on resume.
    output_dir : path-like, optional
        Experiment folder containing ``threading/`` and ``orbit_cleanup/``.
    resume_threaded : bool, optional
        Load output_dir/threading/threaded.json and skip both threading stages.
    show_plots : bool, optional
        Display saved diagnostic figures at the end.

    Returns
    -------
    result : types.SimpleNamespace
        Machine, clean reference, cleanup result and separate full-Twiss result.
        A not-ready cleanup still saves its selected state and stops here.
    """
    output_dir = Path(output_dir)
    threading_dir = output_dir / 'threading'
    cleanup_dir = output_dir / 'orbit_cleanup'
    output_dir.mkdir(parents=True, exist_ok=True)
    source = threading_dir / 'threaded.json' if resume_threaded else Path(input_file)
    line = xt.load(source)
    line.build_tracker()
    stage = 'reference'
    try:
        # Model preparation only. On resume the retained threading trims are
        # nonzero, so disable their switch as well as the error switch.
        switches = {name: float(line[name]) for name in ('on_errors', 'on_orbit_corr')}
        try:
            line.set(dict.fromkeys(switches, 0.))
            reference = line.twiss4d(chrom=False)
        finally:
            line.set(switches)

        if not resume_threaded:
            stage = 'local_threading'
            local = thread_trajectory(
                line, reference, section_length=SECTION_LENGTH, bpm_tol=BPM_TOL,
                max_iterations=MAX_ITERATIONS, max_backtracks=MAX_BACKTRACKS)
            stage = 'turn_boundary'
            closure = close_trajectory(
                line, reference, window_length=BOUNDARY_WINDOW, bpm_tol=BPM_TOL,
                max_iterations=BOUNDARY_MAX_ITERATIONS, max_backtracks=BOUNDARY_MAX_BACKTRACKS,
                rcond=BOUNDARY_RCOND, enable_apertures=True)
            # Save before any closed-orbit or optics search can fail.
            save_threading(line, reference, local, closure, threading_dir)
            del local, closure

        stage = 'closed_orbit_check'
        print('Checking the closed orbit with only_orbit=True, chrom=False', flush=True)
        orbit_twiss = line.twiss4d(only_orbit=True, chrom=False)
        orbit_twiss.particle_on_co.to_json(threading_dir / 'orbit_guess.json')
        measurement = OrbitMeasurement(line)
        orbit = measurement.from_twiss(orbit_twiss)
        del orbit_twiss

        stage = 'orbit_cleanup'
        cleanup = OrbitCleanup(line, reference, settings=CLEANUP_SETTINGS,
                               measurement=measurement, orbit=orbit).run()

        stage = 'full_twiss_diagnostic'
        twiss = None
        try:
            twiss = line.twiss4d(chrom=False, co_guess=cleanup.orbit.particle_on_co)
            diagnostic = dict(valid=True, qx=float(twiss.qx), qy=float(twiss.qy))
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
            diagnostic = dict(valid=False, error=str(error))
        print('Separate full-Twiss diagnostic:', diagnostic, flush=True)

        stage = 'save_cleanup'
        save_orbit_cleanup(line, reference, cleanup, diagnostic, cleanup_dir)
        summary = dict(status=cleanup.report['status'], ready_for_optics=cleanup.report['ready_for_optics'],
            source=str(source), resumed_threading=resume_threaded,
            threading_checkpoint=str(threading_dir / 'threaded.json'),
            cleanup_summary=str(cleanup_dir / 'summary.json'), full_twiss=diagnostic)
        (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        if not cleanup.report['ready_for_optics']:
            print('Orbit is outside the cleanup bounds; saved not-ready checkpoint. Stop here.', flush=True)
    except Exception as error:
        circuits = line.metadata['correction_knobs']['orbit']
        knobs = circuits['x']['knobs'] + circuits['y']['knobs']
        np.savez_compressed(output_dir / 'partial_correctors.npz',
            corrector_knobs=np.array(knobs), corrector_values=line.get(knobs))
        summary = dict(status='failed', stage=stage, error=str(error), source=str(source),
                       corrector_file='partial_correctors.npz')
        (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        raise
    if show_plots:
        plt.show()
    else:
        plt.close('all')
    return SimpleNamespace(line=line, reference=reference, cleanup=cleanup, twiss=twiss,
                           diagnostic=diagnostic)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT, help='Prepared machine from 100')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR, help='Experiment output folder')
    parser.add_argument('--resume-threaded', action='store_true', help='Load the threading checkpoint and run cleanup')
    parser.add_argument('--no-show', action='store_true', help='Save plots without displaying them')
    args = parser.parse_args()
    result = run(args.input, args.output_dir, resume_threaded=args.resume_threaded,
                 show_plots=not args.no_show)
