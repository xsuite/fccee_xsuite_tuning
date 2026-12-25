"""Orbit correction, including live BPM alignment and orbit metrics."""

from copy import copy
from types import SimpleNamespace
import numpy as np
import xtrack as xt

from bpm_readout import alignment_refs, aligned_positions
from measurement import Measurement
from correction_optimizer import CorrectionOptimizer
from response_builders import orbit_response
from machine_layout import bpm_names


DEFAULT_ORBIT_CORR_SETTINGS = SimpleNamespace(
    orbit_tol=1e-5,
    rcond=1e-6,
    corrector_weight=0.,  # metres/radian; zero disables the strength penalty.
)


class OrbitMeasurement(Measurement):
    """Acquire closed-orbit BPM readings with optional Gaussian noise and correction trims.

    Parameters
    ----------
    line : xtrack.Line
        Machine with installed orbit knobs and optional BPM alignment errors.
    observation_names : sequence of str, optional
        Read only these BPMs without collecting correction trims.
    apply_alignment : bool, optional
        Apply the installed BPM offsets and rolls. Defaults to True.
    noise_std : float, optional
        Independent Gaussian RMS per BPM and plane, in metres. Default is zero.
    rng : numpy.random.Generator, optional
        Persistent readout stream, required when noise_std is nonzero.
    **twiss_kwargs
        Additional Twiss options, such as ``co_guess`` or aperture settings.
        Use the 5D orbit with radiation, or 4D when radiation is off.

    Notes
    -----
    Both correction planes can share this action. Alignment references are
    resolved once, but their values remain live during an error ramp. Offsets
    and rolls belong only to the simulated readout, never to the response model.
    Rebuild after changing BPM names, correction knobs or alignment metadata.
    """

    def __init__(self, line, *, noise_std=0., rng=None, observation_names=None,
                 apply_alignment=True, **twiss_kwargs):
        super().__init__(line, rng=rng, **dict(twiss_kwargs, only_orbit=True))
        self.noise_std = noise_std
        if observation_names is None:
            circuits = line.metadata['correction_knobs']['orbit']
            self.bpm_names = list(dict.fromkeys(
                circuits['x']['monitors'] + circuits['y']['monitors']))
            self.knob_names = list(dict.fromkeys(
                circuits['x']['knobs'] + circuits['y']['knobs']))
        else:
            self.bpm_names = list(observation_names)
            self.knob_names = []
        self.alignment_refs = alignment_refs(line, self.bpm_names) if apply_alignment else None
        self.knob_refs = [line.vars[name].xdeps for name in self.knob_names]

    def _extract(self, acquisition):
        twiss = acquisition.twiss
        indices = twiss.rows.indices[self.bpm_names]
        data = dict(name=np.array(self.bpm_names), bx=twiss.x[indices].copy(),
                    by=twiss.y[indices].copy())
        data.update(zip(self.knob_names, [ref.value for ref in self.knob_refs]))
        if 'particle_on_co' in twiss:
            data['particle_on_co'] = twiss.particle_on_co
        return data, ['name', 'bx', 'by']

    def _apply_systematics(self, data, twiss):
        positions = SimpleNamespace(x=data['bx'], y=data['by'])
        data['bx'], data['by'] = aligned_positions(positions, self.alignment_refs)

    def _apply_noise(self, data):
        if self.noise_std:
            noise = self.rng.normal(scale=self.noise_std, size=(2, len(self.bpm_names)))
            data['bx'] += noise[0]
            data['by'] += noise[1]
        data['uncertainty'] = dict(bx=self.noise_std, by=self.noise_std)

    def _validate(self, data):
        if not (np.all(np.isfinite([data['bx'], data['by']]))
                and np.all(np.isfinite([data[name] for name in self.knob_names]))):
            raise ValueError('Non-finite closed-orbit BPM reading or correction trim')


def build_orbit_vary(circuits, kick_weight):
    return [xt.Vary(name, step=1e-7, weight=kick_weight) for name in circuits['knobs']]


def build_orbit_targets(measurement, plane, monitors, vary, settings, target_orbit, bpm_weight):
    """Match the incoming BPM readings or zero, optionally penalizing total kicks."""
    key = 'b' + plane
    if bpm_weight is None:
        bpm_weight = 1 / np.sqrt(len(monitors))
    desired = (np.zeros(len(monitors)) if target_orbit is None else
               target_orbit[key][target_orbit.rows.indices[monitors]])
    targets = [measurement.target(key, at=name, value=value, tol=settings.orbit_tol,
                                  weight=bpm_weight, tag=f'{key}@{name}')
               for name, value in zip(monitors, desired, strict=True)]
    if settings.corrector_weight > 0:
        targets += [measurement.target(v.name, value=0., tol=1e-15,
                    weight=settings.corrector_weight / np.sqrt(len(vary)),
                    tag=f'strength@{v.name}') for v in vary]
    return targets


def orbit_fit_response(optimizer):
    """Select physical kicks by Vary name and place BPM and trim rows in Target order."""
    circuits = optimizer.measurement.line.metadata['correction_knobs']['orbit'][optimizer.plane]
    magnets = dict(zip(circuits['knobs'], circuits['correctors'], strict=True))
    correctors = [magnets[name] for name in optimizer.knob_names]
    bpm = orbit_response(optimizer.reference, optimizer.monitor_names, correctors, optimizer.plane)
    if len(bpm) == len(optimizer.targets):
        return bpm
    matrix = np.zeros((len(optimizer.targets), len(correctors)))
    matrix[optimizer.bpm_rows] = bpm
    columns = {name: i for i, name in enumerate(optimizer.knob_names)}
    for i, target in enumerate(optimizer.targets):
        if isinstance(target.tar, str):
            matrix[i, columns[target.tar]] = 1.
    return matrix


def build_orbit_corr_optimizer(line, reference, *, plane, settings=None,
                               measurement=None, orbit=None, target_orbit=None, response=None,
                               bpm_weight=None, kick_weight=1., use_response_weights=False, **twiss_kwargs):
    """Build a fixed-response BPM correction with optional strength penalty.

    A raw matrix or exported Xdeps response covers all rows, including any
    strength targets. IP feedback uses the cached weights for each row and
    column with its own incoming orbit as the target. Global correction
    checks the cached weights against the current declarations.

    By default the cost is mean((b - target)**2) + corrector_weight**2
    * mean(theta**2), where theta includes any existing threading trims.
    The RMS goal uses only BPMs. Both planes can share a measurement.
    Supply measurement options when constructing the shared action.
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
    measurement.reference_twiss = reference
    if orbit is None:
        orbit = measurement.from_twiss(reference)
    circuits = line.metadata['correction_knobs']['orbit'][plane]
    vary = build_orbit_vary(circuits, kick_weight)
    if not circuits['monitors'] or not vary:
        raise ValueError('Orbit correction needs BPMs and correctors')
    targets = build_orbit_targets(measurement, plane, circuits['monitors'], vary,
                                  settings, target_orbit, bpm_weight)
    if use_response_weights:
        layout = response['layout']
        for t, weight in zip(targets, layout['target_weights'], strict=True):
            t.weight = weight
        for v, weight in zip(vary, layout['knob_weights'], strict=True):
            v.weight = weight
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        action_results={measurement: orbit},
        compute_metrics=compute_metrics, goal=goal, print_metrics=print_metrics,
        name=f'orbit {plane}',
        vary=vary, targets=targets)
    optimizer.plane = plane
    optimizer.measurement = measurement
    optimizer.knob_names = [v.name for v in optimizer.vary]
    optimizer.bpm_rows = []
    for i, target in enumerate(optimizer.targets):
        key = target.tar
        if target.optimize_log:
            raise ValueError(f'Analytical orbit response requires a linear target: {key}')
        if isinstance(key, tuple) and key[0] == 'b' + plane:
            optimizer.bpm_rows.append(i)
        elif not isinstance(key, str) or key not in optimizer.knob_names:
            raise ValueError(f'Unsupported analytical orbit target: {key}')
    if not optimizer.bpm_rows:
        raise ValueError('Orbit correction needs at least one BPM target')
    bpms = [optimizer.targets[i] for i in optimizer.bpm_rows]
    optimizer.monitor_names = [t.tar[1] for t in bpms]
    optimizer.monitor_indices = orbit.rows.indices[optimizer.monitor_names]
    optimizer.bpm_weights = np.array([t.weight for t in bpms])
    optimizer.kick_scales = np.array([v.weight for v in optimizer.vary])
    optimizer.rcond = settings.rcond
    optimizer.corrector_weight = settings.corrector_weight
    optimizer.orbit_tol = settings.orbit_tol
    optimizer.set_response(orbit_fit_response(optimizer) if response is None else response)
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
    monitor_names = bpm_names(layout)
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


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def bpm_targets(optimizer):
    """Select only BPM rows, wherever the strength targets appear."""
    return np.array([optimizer.targets[i].value for i in optimizer.bpm_rows])


def plane_values(optimizer, orbit, *, target=None):
    """Select BPMs and trim readbacks in optimizer order. A target is in the same BPM order."""
    readings = orbit['b' + optimizer.plane][optimizer.monitor_indices]
    if target is not None:
        readings = readings - target
    strengths = np.array([orbit[name] for name in optimizer.knob_names])
    return readings, strengths


def plane_metrics(readings, strengths):
    """Report one plane's BPM errors in metres and installed kicks in radians."""
    return dict(bpm_rms=rms(readings), bpm_max=float(np.max(np.abs(readings))),
                kick_rms=rms(strengths), kick_max=float(np.max(np.abs(strengths))))


def within_bpm_bounds(rms, peak, settings):
    """Both limits are inclusive. The preferred cleanup target can be tighter."""
    return bool(np.isfinite(rms) and np.isfinite(peak)
                and rms <= settings.max_bpm_rms and peak <= settings.max_bpm_abs)


def full_orbit_ready(orbit, settings):
    """Global optics requires both coordinates at every BPM, including unselected monitors."""
    return all(within_bpm_bounds(rms(values), np.max(np.abs(values)), settings)
               for values in (orbit.bx, orbit.by))


def compute_metrics(optimizer, orbit):
    """Score the declared BPM targets and the total trim penalty for one plane."""
    plane = optimizer.plane
    readings, strengths = plane_values(optimizer, orbit, target=bpm_targets(optimizer))
    metrics = plane_metrics(readings, strengths)
    valid = np.all(np.isfinite(orbit.bx)) and np.all(np.isfinite(orbit.by))
    bpm_rms = metrics['bpm_rms'] if valid else np.inf
    objective = optimizer.objective(orbit, knob_values=strengths) if valid else np.inf
    return {f'orbit_{plane}_rms': bpm_rms,
            f'orbit_{plane}_corrector_rms': metrics['kick_rms'],
            f'orbit_{plane}_corrector_max': metrics['kick_max'],
            f'orbit_{plane}_objective': objective}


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
