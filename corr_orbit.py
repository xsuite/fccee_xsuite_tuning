"""Orbit correction, including live BPM alignment and orbit metrics."""

from copy import copy
from types import SimpleNamespace
import numpy as np
import xtrack as xt

from bpm_readout import alignment_refs, aligned_positions
from correction_optimizer import CorrectionOptimizer
from response_builders import orbit_response
from error_recipe import get_bpm_alignment


DEFAULT_ORBIT_CORR_SETTINGS = SimpleNamespace(
    orbit_tol=1e-5,
    rcond=1e-6,
    corrector_weight=0.,  # metres/radian; zero disables the strength penalty.
)


class OrbitMeasurement(xt.Action):
    """Acquire noise-free closed-orbit BPM readings and correction trims.

    Parameters
    ----------
    line : xtrack.Line
        Machine with installed orbit knobs and BPM alignment metadata.
    **twiss_kwargs
        Additional Twiss options, such as ``co_guess`` or aperture settings.
        Measurement always uses 4D, ``only_orbit=True`` and ``chrom=False``.

    Notes
    -----
    Both correction planes can share this action. Alignment references are
    resolved once, but their values remain live during an error ramp. Offsets
    and rolls belong only to the simulated readout, never to the response model.
    Rebuild after changing BPM names, correction knobs or alignment metadata.
    """

    def __init__(self, line, **twiss_kwargs):
        self.line = line
        circuits = line.metadata['correction_knobs']['orbit']
        self.bpm_names = list(dict.fromkeys(
            circuits['x']['monitors'] + circuits['y']['monitors']))
        self.knob_names = list(dict.fromkeys(
            circuits['x']['knobs'] + circuits['y']['knobs']))
        self.alignment_refs = alignment_refs(line, self.bpm_names)
        self.knob_refs = [line.vars[name].xdeps for name in self.knob_names]
        self.twiss_kwargs = dict(twiss_kwargs, only_orbit=True, chrom=False)

    def run(self, allow_failure=False, *, co_guess=None):
        """Find the closed orbit and return BPM readings and trim readbacks.

        Parameters
        ----------
        allow_failure : bool, optional
            Accepted for action-interface compatibility. Failures propagate.
        co_guess : xtrack.Particles, optional
            Initial guess from the last accepted orbit. The search is rerun;
            supplying a guess does not freeze the closed orbit.

        Returns
        -------
        orbit : xtrack.Table
            Fresh ``name``, ``bx`` and ``by`` columns (metres), with each
            correction knob stored as a scalar entry (radians).
        """
        kwargs = self.twiss_kwargs.copy()
        if co_guess is not None:
            kwargs['co_guess'] = co_guess
        return self.from_twiss(self.line.twiss4d(**kwargs))

    def from_twiss(self, twiss):
        """Convert an existing orbit into BPM readings without tracking.

        Parameters
        ----------
        twiss : xtrack.TwissTable
            Current machine's orbit or full optics. BPM alignment values and
            trim readbacks must still correspond to this acquisition.

        Returns
        -------
        orbit : xtrack.Table
            Independent readings and trim readbacks, in the same format as
            ``run()``. Subsequent machine changes do not alter this snapshot.

        Raises
        ------
        ValueError
            If any BPM reading or correction trim is non-finite.
        """
        indices = twiss.rows.indices[self.bpm_names]
        positions = SimpleNamespace(x=twiss.x[indices], y=twiss.y[indices])
        bx, by = aligned_positions(positions, self.alignment_refs)
        values = [ref.value for ref in self.knob_refs]
        if not (np.all(np.isfinite(bx)) and np.all(np.isfinite(by))
                and np.all(np.isfinite(values))):
            raise ValueError('Non-finite closed-orbit BPM reading or correction trim')
        data = dict(name=np.array(self.bpm_names), bx=bx, by=by)
        data.update(zip(self.knob_names, values))
        if 'particle_on_co' in twiss:
            data['particle_on_co'] = twiss.particle_on_co
        return xt.Table(data, col_names=['name', 'bx', 'by'])


def build_orbit_corr_optimizer(line, reference, *, plane, settings=None,
                               measurement=None, orbit=None, **twiss_kwargs):
    """Build a fixed-response BPM correction with optional strength penalty.

    Parameters
    ----------
    line : xtrack.Line
        Machine with installed orbit knobs.
    reference : xtrack.TwissTable
        Clean periodic optics used only to build the analytical response.
    plane : {'x', 'y'}
        Correction plane.
    settings : types.SimpleNamespace, optional
        ``orbit_tol`` in metres RMS, SVD ``rcond`` and ``corrector_weight``
        in metres/radian. A zero weight disables the strength penalty.
    measurement : OrbitMeasurement, optional
        Shared action for both planes. Constructed here if omitted.
    orbit : xtrack.Table, optional
        Initial measurement result. If omitted, convert ``reference`` using
        current BPM alignment and trims for optimizer initialization only.
        Construction does not track or change the machine.
    **twiss_kwargs
        Passed to a newly created measurement. Supply measurement-specific
        options when creating a shared action instead.

    Returns
    -------
    optimizer : CorrectionOptimizer
        Ordinary optimizer with ``measurement``, diagnostics and cached SVD.
        Use ``run_lstsq(action_results={measurement: orbit})`` to apply a
        direction without tracking; the workflow evaluates and accepts trials.

    Notes
    -----
    The objective is mean(b**2) + corrector_weight**2 * mean(theta**2),
    where theta denotes the total installed correction trims, including any
    threading corrections. Strength targets have an identity response block.
    All target weights are outside the raw response; its BPM block contains
    no installed alignment information or cross-plane terms. The RMS goal
    remains a BPM-only criterion, independent of the strength penalty.
    """
    if plane not in ('x', 'y'):
        raise ValueError('Orbit plane must be x or y')
    if settings is None:
        settings = copy(DEFAULT_ORBIT_CORR_SETTINGS)
    if not np.isfinite(settings.orbit_tol) or settings.orbit_tol <= 0:
        raise ValueError('orbit_tol must be finite and positive')
    if not np.isfinite(settings.corrector_weight) or settings.corrector_weight < 0:
        raise ValueError('corrector_weight must be finite and nonnegative')
    if measurement is None:
        measurement = OrbitMeasurement(line, **twiss_kwargs)
    elif measurement.line is not line or twiss_kwargs:
        raise ValueError('Use a measurement for this line and set Twiss options on that action')
    if orbit is None:
        orbit = measurement.from_twiss(reference)
    circuits = line.metadata['correction_knobs']['orbit'][plane]
    monitors, knobs = circuits['monitors'], circuits['knobs']
    if not monitors or not knobs:
        raise ValueError('Orbit correction needs BPMs and correctors')
    targets = [measurement.target('b' + plane, at=name, value=0.,
               tol=settings.orbit_tol, weight=1 / np.sqrt(len(monitors)),
               tag=f'b{plane}@{name}') for name in monitors]
    response = orbit_response(reference, monitors, circuits['correctors'], plane)
    if settings.corrector_weight > 0:
        targets += [measurement.target(knob, value=0., tol=1e-15,
                    weight=settings.corrector_weight / np.sqrt(len(knobs)),
                    tag=f'strength@{knob}') for knob in knobs]
        response = np.vstack([response, np.eye(len(knobs))])
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        action_results={measurement: orbit},
        compute_metrics=compute_metrics, goal=goal, print_metrics=print_metrics,
        name=f'orbit {plane}',
        vary=[xt.Vary(knob, step=1e-7) for knob in knobs], targets=targets)
    optimizer.plane = plane
    optimizer.measurement = measurement
    optimizer.monitor_names = list(monitors)
    optimizer.monitor_indices = orbit.rows.indices[monitors]
    optimizer.knob_names = list(knobs)
    optimizer.rcond = settings.rcond
    optimizer.corrector_weight = settings.corrector_weight
    optimizer.orbit_tol = settings.orbit_tol
    optimizer.set_response(response)
    return optimizer


def install_orbit_knobs(line):
    """Install zero-valued orbit trims and record correctors and BPMs by plane.

    Complete the layout with horizontal and vertical correctors at every
    quadrupole entrance, preserving existing correctors and their expressions.
    The trims represent kicks in radians: -knl[0] for x and +ksl[0] for y.
    """
    env = line.env
    # Complete the presentation's corrector-in-every-quadrupole layout. Existing
    # correctors are preserved; missing zero-length trims go at the quad entrance.
    added_correctors = []
    placements = []
    layout = line.get_table()
    for name in dict.fromkeys(layout.rows.match(element_type='Quadrupole').env_name):
        for prefix in ('hcor_', 'vcor_'):
            corrector = prefix + name
            if corrector not in line.element_dict:
                placements.append(
                    env.new(corrector, xt.Multipole, knl=[0], ksl=[0], at=name + '@start')
                )
                added_correctors.append(corrector)
    if placements:
        line.insert(placements)
    print(
        'Added', len(added_correctors), 'H/V correctors to complete the quadrupole layout'
    )
    monitor_names = list(get_bpm_alignment(line))
    corrector_names = [
        [n for n in line.element_names if n.startswith(prefix)]
        for prefix in ('hcor_', 'vcor_')
    ]
    orbit_knobs = [f'orbit_corr_{name}_{plane}'
                   for plane, names in zip('xy', corrector_names) for name in names]
    assert all(knob not in line.vars for knob in orbit_knobs), 'Orbit correction knobs already exist'
    line['on_orbit_corr'] = 1.0
    for plane, names, field, sign in zip('xy', corrector_names, ('knl', 'ksl'), (-1, 1)):
        for name in names:
            knob = f'orbit_corr_{name}_{plane}'
            line[knob] = 0.0
            getattr(line.ref[name], field)[0] += (
                sign * line.ref['on_orbit_corr'] * line.ref[knob]
            )
    line.steering_monitors_x = line.steering_monitors_y = monitor_names
    line.steering_correctors_x, line.steering_correctors_y = corrector_names
    print('BPMs:', len(monitor_names), 'H/V correctors:', [len(n) for n in corrector_names])

    circuits = line.metadata.setdefault('correction_knobs', {})
    circuits['orbit'] = {
        plane: dict(
            knobs=[f'orbit_corr_{name}_{plane}' for name in names],
            correctors=names, monitors=monitor_names, units='rad')
        for plane, names in zip('xy', corrector_names)
    }
    circuits.setdefault('switches', {})['orbit'] = 'on_orbit_corr'
    circuits['added_correctors'] = added_correctors
    return orbit_knobs


def compute_metrics(optimizer, orbit):
    """Compute BPM RMS, corrector RMS/max and the weighted objective.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        Optimizer defining the BPM selection, knobs and penalty weight.
    orbit : xtrack.Table
        Already acquired BPM readings and trim readbacks. No tracking or live
        machine access is performed here.

    Returns
    -------
    metrics : dict
        Plane-prefixed BPM RMS in metres, corrector RMS/max in radians and
        objective in metres squared. Non-finite readings fail the RMS goal.
    """
    plane = optimizer.plane
    readings = orbit['b' + plane][optimizer.monitor_indices]
    strengths = np.array([orbit[name] for name in optimizer.knob_names])
    valid = np.all(np.isfinite(orbit.bx)) and np.all(np.isfinite(orbit.by))
    rms = float(np.sqrt(np.mean(readings**2))) if valid else np.inf
    strength_rms = float(np.sqrt(np.mean(strengths**2)))
    return {f'orbit_{plane}_rms': rms,
            f'orbit_{plane}_corrector_rms': strength_rms,
            f'orbit_{plane}_corrector_max': float(np.max(np.abs(strengths))),
            f'orbit_{plane}_objective': rms**2 + (optimizer.corrector_weight * strength_rms)**2}


def goal(optimizer, orbit):
    """Check the BPM RMS goal using the supplied measurement.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        Optimizer with the orbit tolerance in metres.
    orbit : xtrack.Table
        Already acquired readings.

    Returns
    -------
    passed : bool
        Whether the selected plane meets its BPM RMS tolerance.
    """
    return optimizer.compute_metrics(orbit)[f'orbit_{optimizer.plane}_rms'] <= optimizer.orbit_tol


def print_metrics(optimizer, orbit, *, log=print):
    """Report BPM and corrector RMS without a new measurement.

    Parameters
    ----------
    optimizer : CorrectionOptimizer
        Orbit correction optimizer.
    orbit : xtrack.Table
        Already acquired readings and trim readbacks.
    log : callable, optional
        Receives the formatted message.
    """
    metrics = optimizer.compute_metrics(orbit)
    rms = metrics[f'orbit_{optimizer.plane}_rms']
    strength_rms = metrics[f'orbit_{optimizer.plane}_corrector_rms']
    log(f'Orbit {optimizer.plane}: RMS {1e6 * rms:.3f} um '
        f'(goal {1e6 * optimizer.orbit_tol:.3f} um), '
        f'corrector RMS {1e6 * strength_rms:.3f} urad')
