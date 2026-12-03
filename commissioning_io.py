"""Checkpoint and plot output for the staged commissioning example."""

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np


def save_threading(line, reference, local, closure, directory):
    """Save a restartable machine and the local/boundary threading diagnostics.

    Parameters
    ----------
    line : xtrack.Line
        Machine with the retained threading and boundary trims installed.
    reference : xtrack.TwissTable
        Clean optics, used for longitudinal positions only.
    local, closure : types.SimpleNamespace
        Results of ``thread_trajectory`` and ``close_trajectory``.
    directory : path-like
        Destination for the machine, summary, arrays and plots.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    line.metadata.setdefault('commissioning', {})['stage'] = 'threaded'
    line.to_json(directory / 'threaded.json')
    boundary = closure.trajectory
    trajectory = boundary.rows[boundary.turn == 0]
    circuits = line.metadata['correction_knobs']['orbit']
    knobs = circuits['x']['knobs'] + circuits['y']['knobs']
    np.savez_compressed(directory / 'trajectory.npz', name=trajectory.name.astype(str),
        s=trajectory.s, x=trajectory.x, y=trajectory.y, bx=trajectory.bx, by=trajectory.by,
        valid=trajectory.valid, before_local_bx=local.before_bx, before_local_by=local.before_by,
        correctable_x=local.mask_correctable['x'], correctable_y=local.mask_correctable['y'],
        corrector_knobs=np.array(knobs), corrector_values=line.get(knobs))
    np.savez_compressed(directory / 'turn_boundary.npz', name=boundary.name.astype(str),
        turn=boundary.turn, s=boundary.s, bx=boundary.bx, by=boundary.by,
        initial_bx=closure.initial_trajectory.bx, initial_by=closure.initial_trajectory.by,
        valid=boundary.valid, target_mask=closure.target_mask,
        state=boundary.particle.state, at_turn=boundary.particle.at_turn,
        at_element=boundary.particle.at_element)
    summary = dict(status='threaded', local_goals_met=local.converged,
        closure_goals_met=closure.converged, sections=local.sections,
        closure=dict(status=closure.status, iterations=closure.iterations,
                     window_rms=closure.window_rms.tolist(), history=closure.history))
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout='constrained')
    for ax, plane, before in zip(axes, 'xy', (local.before_bx, local.before_by)):
        ax.plot(trajectory.s, 1e3 * before, '.-', label='Before local section correction')
        ax.plot(trajectory.s, 1e3 * trajectory['b' + plane], '.-', label='After turn-boundary correction')
        ax.set_ylabel(f'{plane} [mm]')
        ax.grid()
        ax.legend()
    axes[-1].set_xlabel('Distance from septum [m]')
    fig.suptitle('Threading and turn-boundary correction')
    fig.savefig(directory / 'trajectory.png')
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout='constrained')
    mask = closure.target_mask
    distance = boundary.s[mask] - reference.s[-1]
    for ax, plane in zip(axes, 'xy'):
        ax.plot(distance, 1e3 * closure.initial_trajectory['b' + plane][mask], '.-', label='Before closure')
        ax.plot(distance, 1e3 * boundary['b' + plane][mask], '.-', label='After closure')
        ax.axvline(0., color='grey', linestyle='--')
        ax.set_ylabel(f'{plane} [mm]')
        ax.grid()
        ax.legend()
    axes[-1].set_xlabel('Distance from turn boundary [m]')
    fig.suptitle(f'Turn-boundary correction — {closure.status}')
    fig.savefig(directory / 'turn_boundary.png')


def save_orbit_cleanup(line, reference, cleanup, diagnostic, directory):
    """Save the selected cleanup state, readiness report and before/after BPMs.

    Parameters
    ----------
    line : xtrack.Line
        Selected machine, already restored by the cleanup workflow.
    reference : xtrack.TwissTable
        Clean optics providing BPM positions.
    cleanup : types.SimpleNamespace
        Result of ``OrbitCleanup.run``.
    diagnostic : dict or None
        Separate full-Twiss success/failure and tunes if available.
    directory : path-like
        Destination for ``orbit_cleaned.json`` or ``not_ready.json`` and diagnostics.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ready = cleanup.report['ready_for_optics']
    line.metadata.setdefault('commissioning', {})['stage'] = (
        'orbit_cleaned' if ready else 'orbit_cleanup_not_ready')
    line.metadata['commissioning']['orbit_cleanup_weight'] = (
        cleanup.report['selected_state']['corrector_strength_weight'])
    machine_file = 'orbit_cleaned.json' if ready else 'not_ready.json'
    line.to_json(directory / machine_file)
    report = dict(cleanup.report, full_twiss=diagnostic, machine_file=machine_file)
    (directory / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    orbit = cleanup.orbit
    orbit.particle_on_co.to_json(directory / 'orbit_guess.json')
    s = reference.s[reference.rows.indices[list(orbit.name)]]
    np.savez_compressed(directory / 'bpm_readings.npz', name=orbit.name.astype(str), s=s,
        before_bx=cleanup.initial_orbit.bx, before_by=cleanup.initial_orbit.by,
        bx=orbit.bx, by=orbit.by)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout='constrained')
    for ax, plane in zip(axes, 'xy'):
        ax.plot(s, 1e3 * cleanup.initial_orbit['b' + plane], '.', label='Before cleanup')
        ax.plot(s, 1e3 * orbit['b' + plane], '.', label='Selected cleanup state')
        ax.set_ylabel(f'BPM {plane} [mm]')
        ax.grid()
        ax.legend()
    axes[-1].set_xlabel('Distance from septum [m]')
    fig.suptitle(f'Orbit cleanup — {cleanup.report["status"]}')
    fig.savefig(directory / 'bpm_readings.png')


def save_initial_coupling(line, reference, coupling, result, directory):
    """Save the retained machine, stage report and BPM coupling/dispersion arrays."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ready = result.report['ready_for_optics']
    metadata = line.metadata.setdefault('commissioning', {})
    metadata.update(stage='coupling_corrected' if ready else 'coupling_not_ready',
                    orbit_recovery_weight=result.report['orbit_corrector_strength_weight'])
    machine_file = 'coupling_corrected.json' if ready else 'not_ready.json'
    line.to_json(directory / machine_file)
    result.twiss.particle_on_co.to_json(directory / 'orbit_guess.json')
    report = dict(result.report, machine_file=machine_file)
    (directory / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    indices = coupling.coupling_indices
    arrays = dict(name=reference.name[indices].astype(str), s=reference.s[indices])
    for label, twiss in [('before', result.initial_twiss), ('after', result.twiss)]:
        for key in ('f1001', 'f1010', 'dy'):
            arrays[f'{label}_{key}'] = (twiss[key] - reference[key])[indices]
    np.savez_compressed(directory / 'coupling.npz', **arrays)


def save_combined_correction(line, optics, result, directory):
    """Save the combined state and the actual noisy before/after phase snapshots."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    met = result.report['optics_target_met']
    ready = result.report['on_momentum_ready']
    machine_file = 'corrected.json' if ready else 'partial.json'
    metadata = line.metadata.setdefault('commissioning', {})
    metadata.update(stage='on_momentum_corrected' if ready else 'correction_partial',
        ready_for_squeeze=False, on_momentum_ready=ready, optics_target_met=met,
        orbit_recovery_weight=result.report['orbit_corrector_strength_weight'],
        phase_rng_state=optics.measurement.rng.bit_generator.state)
    line.to_json(directory / machine_file)
    result.twiss.particle_on_co.to_json(directory / 'orbit_guess.json')
    report = dict(result.report, machine_file=machine_file, ready_for_squeeze=False)
    (directory / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    arrays = dict(name=np.array(optics.measurement.bpm_names),
                  s=optics.reference.s[optics.measurement.indices])
    for label, measured in [('before', result.initial_measurement), ('after', result.measurement)]:
        for key in ('dmux', 'dmuy', 'dx', 'qx', 'qy'):
            arrays[f'{label}_{key}'] = measured[key] - optics.reference_measurement[key]
    np.savez_compressed(directory / 'phase_optics.npz', **arrays)


def save_initial_twiss(result, directory):
    """Record the startup full-Twiss check or tune rescue, including failed scans."""
    (Path(directory) / 'initial_twiss.json').write_text(json.dumps(result.report, indent=2) + '\n')


def save_commissioning_checkpoint(workflow):
    """Save only an accepted optics point, including the state needed to resume."""
    line = workflow.line
    metadata = line.metadata.setdefault('commissioning', {})
    metadata.update(stage='squeeze_without_chromaticity', ready_for_squeeze=False,
        on_momentum_ready=workflow.metrics['on_momentum_ready'], chromaticity_checked=False,
        phase_rng_state=workflow.phase_rng.bit_generator.state)
    line.metadata['squeeze'] = dict(beta_factor=workflow.beta_star_scale, next_log_step=workflow.next_log_beta_step,
        orbit_corrector_strength_weight=workflow.correction_settings['orbit_corrector_strength_weight'])
    temporary = workflow.output_dir / 'checkpoint.tmp.json'
    line.to_json(temporary)
    temporary.replace(workflow.output_dir / 'checkpoint.json')
    workflow.twiss.particle_on_co.to_json(workflow.output_dir / 'orbit_guess.json')


def save_commissioning_report(workflow, *, elapsed):
    """Assemble the scalar run report separately from correction decisions."""
    workflow.report.update(status=workflow.status, beta_factor=workflow.beta_star_scale,
        next_log_step=workflow.next_log_beta_step, metrics=workflow.metrics, total_seconds=elapsed,
        nominal_reached=workflow.beta_star_scale == 1. and workflow.accepted_values is not None,
        chromaticity_checked=False, ready_for_squeeze=False,
        accepted_steps=sum(trial['accepted'] for trial in workflow.history),
        initial_max_iterations=workflow.initial_max_iterations, max_iterations=workflow.max_iterations,
        tune_scan_step=workflow.tune_scan_step, correction_settings=workflow.correction_settings,
        model_settings={key: vars(value) if isinstance(value, SimpleNamespace) else value
                        for key, value in workflow.model_settings.items()})
    (workflow.output_dir / 'summary.json').write_text(json.dumps(workflow.report, indent=2) + '\n')
