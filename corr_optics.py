"""Normal optics: optimizer, response, metrics, goals and reporting."""

from copy import copy
from functools import partial
from types import SimpleNamespace
import numpy as np
import xtrack as xt

from correction_optimizer import CorrectionOptimizer
from correction_with_orbit import CorrectionWithOrbit
from response_builders import normal_quadrupole_response
import corr_tune


DEFAULT_OPTICS_CORR_SETTINGS = SimpleNamespace(
    beta_err_rms_tol=0.03,
    beta_err_max_tol=0.5,
    tune_tol=1e-5,
    alpha_weight=0.1,
    alpha_ip_weight=10.,
    alpha_ip_tol=1e-3,
    ir_beta_weight=5.,
    ir_half_length=500.,
    horizontal_dispersion_rms_tol=0.001,
    horizontal_dispersion_ip_tol=0.0001,
    intermediate_horizontal_dispersion_rms_tol=0.005,
    intermediate_horizontal_dispersion_ip_tol=0.0005,
    rcond=1e-5,
)


class PhaseOpticsMeasurement(xt.Action):
    """Acquire adjacent-BPM phases, Dx and tunes at a fixed lattice layout.

    Supply the noise standard deviation in turns and a caller-owned RNG. Each
    from_twiss call creates one snapshot; reuse it for every evaluation of that
    acquisition. Noise is independent per pair/plane, including the closing
    pair. Tunes and dispersion stay noise-free. Rollback never resets the RNG.
    """

    def __init__(self, line, reference, *, observation_names, noise_std, rng):
        self.line = line
        self.indices = np.sort(reference.rows.indices[list(observation_names)])
        self.bpm_names = list(reference.name[self.indices])
        self.noise_std = noise_std
        self.rng = rng

    def run(self, allow_failure=False, *, co_guess=None):
        return self.from_twiss(self.line.twiss4d(chrom=False, co_guess=co_guess))

    def from_twiss(self, twiss, *, add_noise=True):
        """Convert once per acquisition; add_noise=False is for clean targets."""
        advances = []
        for plane in 'xy':
            mu = twiss['mu' + plane][self.indices]
            advances.append(np.diff(np.r_[mu, mu[0] + twiss['q' + plane]]))
        advances = np.array(advances)
        sigma = self.noise_std if add_noise else 0.
        if sigma:
            advances += self.rng.normal(scale=sigma, size=advances.shape)
        return xt.Table(dict(name=np.array(self.bpm_names),
            dmux=advances[0], dmuy=advances[1], dx=twiss.dx[self.indices].copy(),
            qx=float(twiss.qx), qy=float(twiss.qy), noise_std=sigma, twiss=twiss),
            col_names=['name', 'dmux', 'dmuy', 'dx'])


def build_phase_optics_corr_optimizer(line, reference, *, measurement,
                                      interaction_points, settings):
    """Build phase/Dx/tune correction for the installed individual k1 trims.

    Settings and noise configuration belong to the workflow. Model preparation
    uses analytic thick-quadrupole responses, without tracking, knob probes or
    noise draws. All evaluations take a retained measurement snapshot.
    """
    names = measurement.bpm_names
    target_values = measurement.from_twiss(reference, add_noise=False)
    start_s = reference.s[measurement.indices]
    end_s = np.roll(start_s, -1).copy()
    end_s[-1] += reference.line_length
    ip_s = reference['s', list(interaction_points)]
    distance = np.abs(start_s[:, None] - ip_s[None, :])
    near_ip = np.any(np.minimum(distance, reference.line_length - distance)
                     < settings.ir_half_length, axis=1)
    spans_ip = np.any((ip_s[None, :] - start_s[:, None]) % reference.line_length
                      < (end_s - start_s)[:, None], axis=1)
    pair_weights = np.where(near_ip | spans_ip, settings.ir_phase_weight, 1.)
    targets = []
    for quantity in ('dmux', 'dmuy', 'dx'):
        weights = (pair_weights / settings.phase_scale if quantity != 'dx'
                   else np.full(len(names), settings.dispersion_weight)) / np.sqrt(len(names))
        targets.extend(measurement.target(quantity, at=name, value=target_values[quantity, name],
            weight=weight, tol=1e-15, tag=f'{quantity}@{name}')
            for name, weight in zip(names, weights))
    targets.extend(measurement.target(key, value=target_values[key],
        weight=1 / settings.tune_tol, tol=1e-15, tag=key) for key in ('qx', 'qy'))
    circuits = line.metadata['correction_knobs']['optics']
    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        action_results={measurement: target_values},
        compute_metrics=phase_metrics, goal=phase_goal, print_metrics=print_phase_metrics,
        name='phase advances, horizontal dispersion and tunes',
        vary=[xt.Vary(knob, step=1e-7, weight=1.) for knob in circuits['knobs']], targets=targets)
    optimizer.measurement = measurement
    optimizer.reference_measurement = target_values
    response, _ = normal_quadrupole_response(
        line, reference, circuits['quadrupoles'], [], [], names, phase_at=names)
    optimizer.rcond = settings.rcond
    optimizer.set_response(response)
    optimizer.correction_direction = partial(phase_correction_direction, optimizer)
    return optimizer


def phase_metrics(optimizer, measured):
    """Evaluate the fixed snapshot, including J and its estimated noise variance."""
    target = optimizer.reference_measurement
    phase_error = np.array([measured[key] - target[key] for key in ('dmux', 'dmuy')])
    dx_error = measured.dx - target.dx
    tune_error = np.array([measured[key] - target[key] for key in ('qx', 'qy')])
    residual = np.r_[phase_error.ravel(), dx_error, tune_error]
    weights = np.array([target.weight for target in optimizer.targets])
    phase_weights = weights[:phase_error.size].reshape(phase_error.shape)
    sigma = measured.noise_std
    variance = (4 * sigma**2 * max(np.sum(phase_weights**4 * (phase_error**2 - sigma**2)), 0.)
                + 2 * sigma**4 * np.sum(phase_weights**4))
    return dict(phase_rms=np.sqrt(np.mean(phase_error**2, axis=1)),
        phase_max=np.max(np.abs(phase_error), axis=1),
        dx_rms=float(np.sqrt(np.mean(dx_error**2))), tune_error=tune_error,
        objective=float(np.sum((weights * residual)**2)), objective_variance=float(variance))


def phase_goal(optimizer, measured):
    metrics = optimizer.compute_metrics(measured)
    settings = optimizer.settings
    return bool(np.all(metrics['phase_rms'] < settings.phase_rms_tol)
                and np.all(metrics['phase_max'] < settings.phase_max_tol)
                and metrics['dx_rms'] < settings.horizontal_dispersion_rms_tol
                and np.all(np.abs(metrics['tune_error']) < settings.tune_tol))


def print_phase_metrics(optimizer, measured, *, log=print):
    metrics = optimizer.compute_metrics(measured)
    log('Optics: phase RMS/max [turns]', metrics['phase_rms'], metrics['phase_max'],
        'Dx RMS [mm]', 1e3 * metrics['dx_rms'], 'tune errors', metrics['tune_error'])


def phase_correction_direction(optimizer, measured):
    """Return physical dk1 increments, scaling the whole direction to its bound."""
    reference = optimizer.reference_measurement
    residual = np.concatenate([np.atleast_1d(measured[key] - reference[key])
                               for key in ('dmux', 'dmuy', 'dx', 'qx', 'qy')])
    weights = np.array([target.weight for target in optimizer.targets])
    scales = np.array([vary.weight for vary in optimizer.vary])
    outputs = np.array([target.active for target in optimizer.targets])
    inputs = np.array([vary.active for vary in optimizer.vary])
    direction = np.zeros(len(optimizer.vary))
    direction[inputs] = -scales[inputs] * optimizer.response.svd.lstsq(
        (weights * residual)[outputs], rcond=optimizer.rcond)
    largest = np.max(np.abs(direction))
    if largest > optimizer.settings.max_trim_change:
        direction *= optimizer.settings.max_trim_change / largest
    return direction


def build_opt_corr_optimizer(line, reference, *, knobs, observation_names,
                             interaction_points, ip_names, settings=None, **twiss_kwargs):
    """Build a correction optimizer with local targets, response and diagnostics."""
    if settings is None:
        settings = copy(DEFAULT_OPTICS_CORR_SETTINGS)
    ip_indices = reference.rows.indices[ip_names]
    ip_names = set(ip_names)
    ip_s = reference['s', interaction_points]

    targets = []
    for name in observation_names:
        distance = np.abs(reference['s', name] - ip_s)
        near_ip = np.any(np.minimum(distance, reference.line_length - distance)
                         < settings.ir_half_length)
        weight = 1 / np.sqrt(len(observation_names))
        if near_ip:
            weight *= settings.ir_beta_weight

        # Normalize by the reference beta for a relative-beta objective.
        betx = reference['betx', name]
        target = xt.Target('betx', at=name, value=betx,
                           weight=weight / betx, tol=1e-15 * betx,
                           tag=f'betx@{name}')
        targets.append(target)

        bety = reference['bety', name]
        target = xt.Target('bety', at=name, value=bety,
                           weight=weight / bety, tol=1e-15 * bety,
                           tag=f'bety@{name}')
        targets.append(target)

        weight = settings.alpha_weight / np.sqrt(len(observation_names))
        if name in ip_names:
            # Keep the four waist constraints significant independently of the
            # number of BPMs; the ordinary alpha targets still constrain shape.
            weight = settings.alpha_ip_weight / np.sqrt(len(ip_names))
        target = xt.Target('alfx', at=name, value=reference['alfx', name],
                           weight=weight, tol=1e-15,
                           tag=f'alfx@{name}')
        targets.append(target)

        target = xt.Target('alfy', at=name, value=reference['alfy', name],
                           weight=weight, tol=1e-15,
                           tag=f'alfy@{name}')
        targets.append(target)

        weight = settings.beta_err_rms_tol / settings.horizontal_dispersion_rms_tol
        weight /= np.sqrt(len(observation_names))
        if name in ip_names:
            weight *= (settings.ir_beta_weight * settings.horizontal_dispersion_rms_tol
                       / settings.horizontal_dispersion_ip_tol)
        target = xt.Target('dx', at=name, value=reference['dx', name],
                           weight=weight, tol=1e-15,
                           tag=f'dx@{name}')
        targets.append(target)

    target = xt.Target('qx', value=reference.qx,
                       weight=1000., tol=1e-15, tag='qx')
    targets.append(target)
    target = xt.Target('qy', value=reference.qy,
                       weight=1000., tol=1e-15, tag='qy')
    targets.append(target)

    optimizer = CorrectionOptimizer(
        line=line, reference_twiss=reference, settings=settings,
        method='4d', delta0=0., chrom=False, radiation_integrals=False,
        allow_twiss_failure=False,
        co_guess=dict(x=0, px=0, y=0, py=0, zeta=0, delta=0),
        **twiss_kwargs,
        compute_metrics=compute_metrics, goal=goal,
        print_metrics=print_metrics,
        name='normal optics and horizontal dispersion',
        vary=[xt.Vary(knob, step=1e-7, max_step=0.5, weight=1.) for knob in knobs],
        targets=targets,
    )
    optimizer.observation_names = list(observation_names)
    optimizer.dispersion_indices = reference.rows.indices[observation_names]
    optimizer.ip_indices = ip_indices
    response = build_normal_quad_optics_response_matrix(optimizer, reference)
    optimizer.rcond = settings.rcond
    optimizer.set_response(response)

    optimizer.beta_err_rms_tol = settings.beta_err_rms_tol
    optimizer.beta_err_max_tol = settings.beta_err_max_tol
    optimizer.tune_tol = settings.tune_tol
    optimizer.alpha_ip_tol = settings.alpha_ip_tol
    optimizer.dx_err_rms_tol = settings.intermediate_horizontal_dispersion_rms_tol
    optimizer.dx_err_ip_tol = settings.intermediate_horizontal_dispersion_ip_tol

    return optimizer


def install_optics_knobs(line):
    """Install new optics trims initialized to zero, preserving k1 family expressions."""
    table = line.get_table()
    quadrupoles = list(dict.fromkeys(table.rows.match(element_type='Quadrupole').env_name))
    knobs = [f'dk1_corr_optimics_{name}' for name in quadrupoles]
    switch = 'on_corr_optics'
    assert all(knob not in line.vars for knob in knobs), 'Optics correction knobs already exist'
    line[switch] = 1.
    for name, knob in zip(quadrupoles, knobs):
        line[knob] = 0.
        line.ref[name].k1 += line.ref[switch] * line.ref[knob]

    line.metadata.setdefault('correction_knobs', {})['optics'] = dict(
        knobs=knobs, quadrupoles=quadrupoles, units='m^-2')
    return knobs


def compute_metrics(optimizer, tw):
    """Beta beating, IP waist errors and horizontal dispersion errors."""
    reference = optimizer.reference
    dispersion_indices = optimizer.dispersion_indices
    ip_indices = optimizer.ip_indices
    beta_x_error = tw.betx / reference.betx - 1
    beta_y_error = tw.bety / reference.bety - 1
    dx_error = tw.dx - reference.dx
    return dict(
        beta_err_rms=np.array([np.sqrt(np.mean(beta_x_error**2)),
                           np.sqrt(np.mean(beta_y_error**2))]),
        beta_err_max=np.array([np.max(np.abs(beta_x_error)), np.max(np.abs(beta_y_error))]),
        alpha_err_ip=np.array([
            np.max(np.abs((tw.alfx - reference.alfx)[ip_indices])),
            np.max(np.abs((tw.alfy - reference.alfy)[ip_indices]))]),
        dx_err_rms=float(np.sqrt(np.mean(dx_error[dispersion_indices]**2))),
        dx_err_ip=float(np.max(np.abs(dx_error[ip_indices]))),
    )


def goal(optimizer, tw):
    m = optimizer.compute_metrics(tw)
    return bool(np.all(m['beta_err_rms'] < optimizer.beta_err_rms_tol)
                and np.all(m['beta_err_max'] < optimizer.beta_err_max_tol)
                and np.all(m['alpha_err_ip'] < optimizer.alpha_ip_tol)
                and m['dx_err_rms'] < optimizer.dx_err_rms_tol
                and m['dx_err_ip'] < optimizer.dx_err_ip_tol
                and corr_tune.tune_goal(tw, optimizer.reference, tolerance=optimizer.tune_tol))


def print_metrics(optimizer, tw, *, log=print):
    m = optimizer.compute_metrics(tw)
    log('Optics: beta error RMS/max [%]', 100 * m['beta_err_rms'], 100 * m['beta_err_max'],
        'Dx error RMS/IP [mm]', 1e3 * m['dx_err_rms'], 1e3 * m['dx_err_ip'],
        'IP alpha max error [x,y]', m['alpha_err_ip'])


def build_normal_quad_optics_response_matrix(optimizer, reference):
    """Build an unweighted physical response in the optimizer's target/vary order.

    Supports ordinary betx/bety, alfx/alfy, dx and qx/qy targets on one line.
    The supplied periodic, uncoupled Twiss must describe the current line.
    Varies must be independent line variables controlling normal strengths of
    unsliced thick Quadrupoles, with fixed lengths. Total integrated strength
    changes (including knl[1]) are treated as distributed over each quadrupole.

    Discover affected elements through xdeps, probe their get_total_knl_ksl()
    at +/- Vary.step, and restore each knob even if a probe fails. No actions or
    Twiss are run. Target/Vary weights and activation flags are not applied.
    """
    line = optimizer.line
    observations = {'betx': [], 'bety': [], 'alfx': [], 'alfy': [], 'dx': []}
    for target in optimizer.targets:
        if (target.optimize_log or type(target) is not xt.Target
                or hasattr(target.value, 'auxtarget') or target.line is not None):
            raise ValueError('Only ordinary, single-line optics targets are supported')
        if isinstance(target.tar, tuple) and target.tar[0] in observations:
            observations[target.tar[0]].append(target.tar[1])
        elif not isinstance(target.tar, str) or target.tar not in ('qx', 'qy'):
            raise ValueError(f'Unsupported optics target: {target.tar!r}')

    beta_at = list(dict.fromkeys(observations['betx'] + observations['bety']))
    alpha_at = list(dict.fromkeys(observations['alfx'] + observations['alfy']))
    dispersion_at = list(dict.fromkeys(observations['dx']))
    quad_refs = {}
    for name in line.element_names:
        if isinstance(line.get(name), xt.Quadrupole):
            quad_refs.setdefault(line.ref[name], []).append(name)

    knob_quads = []
    for vary in optimizer.vary:
        if vary.container is not line.vars:
            raise ValueError("Varies must use this line's variable container")
        if vary.step is None or not np.isfinite(vary.step) or vary.step <= 0:
            raise ValueError(f'A positive finite probe step is required for {vary.name}')
        ref = line.ref[vary.name]
        if ref.xdeps.expr is not None:
            raise ValueError(f'Vary {vary.name} must be an independent variable')
        names = []
        for controlled in ref.xdeps.controlled_targets:
            names.extend(quad_refs.get(controlled, []))
        knob_quads.append(names)
    quadrupoles = list(dict.fromkeys(name for names in knob_quads for name in names))
    matrix = np.zeros((len(optimizer.targets), len(optimizer.vary)))
    if not quadrupoles:
        return matrix
    lengths = np.array([line.get(name).length for name in quadrupoles])
    if np.any(lengths <= 0):
        raise ValueError('The thick-quadrupole response requires positive lengths')

    # Get physical target derivatives per distributed dk1 and order the rows.
    response, _ = normal_quadrupole_response(
        line, reference, quadrupoles, beta_at, alpha_at, dispersion_at)
    row_keys = ([(quantity, name) for quantity in ('betx', 'bety') for name in beta_at]
                + [(quantity, name) for quantity in ('alfx', 'alfy') for name in alpha_at]
                + [('dx', name) for name in dispersion_at] + ['qx', 'qy'])
    row_indices = {key: i for i, key in enumerate(row_keys)}
    response = response[[row_indices[target.tar] for target in optimizer.targets]]
    response /= lengths[None, :]  # Derivatives per integrated normal strength.
    quad_indices = {name: i for i, name in enumerate(quadrupoles)}

    for column, (vary, names) in enumerate(zip(optimizer.vary, knob_quads)):
        elements = [line.get(name) for name in names]
        value = vary.get_value()
        try:
            vary.container[vary.name] = value + vary.step
            plus = np.array([element.get_total_knl_ksl()[0][1] for element in elements])
            vary.container[vary.name] = value - vary.step
            minus = np.array([element.get_total_knl_ksl()[0][1] for element in elements])
        finally:
            vary.container[vary.name] = value
        slopes = (plus - minus) / (2 * vary.step)
        for name, slope in zip(names, slopes):
            matrix[:, column] += response[:, quad_indices[name]] * slope
    return matrix


class OpticsCorrection(CorrectionWithOrbit):
    """Correct phase/Dx/tunes with optional orbit cleanup and family retuning."""

    def __init__(self, line, *, optics_optimizer, tune_optimizer=None, orbit_correction=None, log=print):
        self.tune_optimizer = tune_optimizer
        self.tune_knobs = [vary.name for vary in tune_optimizer.vary] if tune_optimizer is not None else []
        super().__init__(line, optimizer=optics_optimizer, orbit_correction=orbit_correction,
                         extra_knobs=self.tune_knobs, log=log)
        self.optics_optimizer = optics_optimizer

    def correct(self, *, measured, max_iterations, gains, noise_margin_sigma,
                tune_gains=None, alternate_orbit=False, orbit_corrector_strength_weight=None):
        """Accept noise-significant improvements; retuning defaults to the same gains."""
        self.tune_gains = gains if tune_gains is None else tune_gains
        self.noise_margin_sigma = noise_margin_sigma
        result = super().correct(measured=measured, max_iterations=max_iterations, gains=gains,
            alternate_orbit=alternate_orbit, orbit_corrector_strength_weight=orbit_corrector_strength_weight)
        result.report['optics_target_met'] = result.report['target_met']
        return result

    def _twiss(self, measured):
        return measured.twiss

    def _measure(self, *, co_guess):
        return self.optics_optimizer.measurement.run(co_guess=co_guess)

    def _validate_input(self, measured):
        self._validate(measured)

    def _accept(self, before, after):
        margin = self.noise_margin_sigma * np.sqrt(
            before['objective_variance'] + after['objective_variance'])
        return dict(noise_margin=float(margin), accepted=bool(np.isfinite(margin)
            and before['objective'] - after['objective'] > margin))

    def _finish_trial(self, measured):
        if self.tune_optimizer is None:
            return measured, {}
        measured, report = self._retune(measured, gains=self.tune_gains)
        return measured, dict(tunes=report)

    def _retune(self, measured, *, gains):
        """One tune direction with backtracking, without phase or orbit gates."""
        report = dict(status='not_needed', trials=[])
        if self.tune_optimizer.goal(measured.twiss):
            return measured, report
        values = np.array(self.line.get(self.tune_knobs))
        direction = self.tune_optimizer.correction_direction(measured.twiss)
        if not np.all(np.isfinite(direction)):
            raise ValueError('Non-finite tune direction')
        objective = np.sum(self.tune_optimizer.compute_metrics(measured.twiss)['tune_error']**2)
        try:
            for gain in gains:
                trial = dict(gain=float(gain), objective_before=float(objective), accepted=False)
                try:
                    self.line.set(self.tune_knobs, values + gain * direction)
                    candidate_measurement = self.optics_optimizer.measurement.run(co_guess=measured.twiss.particle_on_co)
                    after = np.sum(self.tune_optimizer.compute_metrics(candidate_measurement.twiss)['tune_error']**2)
                    trial.update(objective_after=float(after),
                                 accepted=bool(np.isfinite(after) and after < objective))
                    if trial['accepted']:
                        values = np.array(self.line.get(self.tune_knobs))
                        measured = candidate_measurement
                        report['status'] = 'accepted'
                except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as error:
                    trial['error'] = str(error)
                finally:
                    self.line.set(self.tune_knobs, values)
                report['trials'].append(trial)
                if trial['accepted']:
                    return measured, report
        finally:
            self.line.set(self.tune_knobs, values)
        report['status'] = 'stalled'
        return measured, report
