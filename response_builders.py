"""Analytical response builders used by the FCC-ee correction workflow.

These functions do not change the line. Matrices are derivatives of unweighted
residuals with respect to physical correction knobs; weights/scales belong to
Target/Vary. The approximations and signs match the original 001 script.
"""

import numpy as np


def orbit_response(reference, monitors, correctors, plane):
    """Closed-orbit displacement per positive physical kick, in the lab frame."""
    monitors = reference.rows.indices[monitors]
    correctors = reference.rows.indices[correctors]
    beta = reference['bet' + plane]
    mu = reference['mu' + plane]
    q = reference['q' + plane]
    return (
        np.sqrt(beta[monitors, None] * beta[None, correctors])
        / (2 * np.sin(np.pi * q))
        * np.cos(
            np.pi * q - 2 * np.pi * np.abs(mu[monitors, None] - mu[None, correctors])
        )
    )


def trajectory_response(reference, monitors, correctors, plane, *, turns=None):
    """Build the first- and second-turn response to physical corrector kicks.

    Parameters
    ----------
    reference : xtrack.TwissTable
        Clean, uncoupled reference optics in tracking order, starting at the
        injection point. Phase advances ``mux`` and ``muy`` are in turns.
        Open-line or periodic optics can be used.
    monitors : sequence of str
        BPM names in the desired row order.
    correctors : sequence of str
        Thin corrector names in the desired column order.
    plane : {'x', 'y'}
        Transverse plane.
    turns : array_like of int, optional
        Zero-based observation turn (0 or 1) for each row. Default is all zero.
        Second-turn rows require periodic reference optics and tunes.

    Returns
    -------
    response : numpy.ndarray
        Matrix of shape ``(len(monitors), len(correctors))`` in metres per
        radian. Columns correspond to positive physical kicks: ``-knl[0]``
        horizontally and ``+ksl[0]`` vertically, as for installed orbit trims.

    Notes
    -----
    For a downstream BPM, the response is
    ``sqrt(beta_bpm * beta_cor) * sin(2*pi*(mu_bpm - mu_cor))``.
    Causality follows element order, including elements sharing the same s.
    A BPM at or before the corrector entrance has zero same-pass response.
    On turn two, add ``sqrt(beta_bpm*beta_cor)*sin(2*pi*(mu_bpm+Q-mu_cor))``
    for the kick on turn one. The same-pass contribution remains present if
    the corrector has already been passed again. Injection coordinates stay fixed.

    This is a lab-frame model response with no BPM offsets, rolls or coupling.
    Like ``orbit_response``, it contains no target weights, knob scales or SVD
    truncation; these belong to the correction optimizer.
    """
    if plane not in ('x', 'y'):
        raise ValueError('Trajectory plane must be x or y')
    if turns is None:
        turns = np.zeros(len(monitors), dtype=int)
    turns = np.asarray(turns)
    if turns.shape != (len(monitors),) or not np.all(np.isin(turns, [0, 1])):
        raise ValueError('turns must contain one zero or one per monitor row')
    monitors = reference.rows.indices[list(monitors)]
    correctors = reference.rows.indices[list(correctors)]
    beta = reference['bet' + plane]
    mu = reference['mu' + plane]
    response = (
        np.sqrt(beta[monitors, None] * beta[None, correctors])
        * np.sin(2 * np.pi * (mu[monitors, None] - mu[None, correctors]))
    )
    response = np.where(monitors[:, None] > correctors[None, :], response, 0.)
    if np.any(turns == 1):
        if not reference.periodic:
            raise ValueError('Second-turn response requires periodic reference optics')
        previous_pass = (
            np.sqrt(beta[monitors, None] * beta[None, correctors])
            * np.sin(2 * np.pi * (mu[monitors, None] + reference['q' + plane]
                                  - mu[None, correctors]))
        )
        response += (turns == 1)[:, None] * previous_pass
    return response


def normal_quadrupole_response(
    line, reference, quadrupoles, beta_at=(), alpha_at=(), dispersion_at=(), *,
    phase_at=(), targets=None
):
    """Return beta/alpha/phase-advance/Dx/tune derivatives and knob scales.

    Columns are distributed dk1 [m^-2], one per named thick quadrupole.
    With targets, select unweighted derivatives by Target.tar in fit order.
    Otherwise return betx, bety, alfx, alfy, dmux, dmuy, Dx, Qx, Qy.
    phase_at lists BPMs in ring order; each phase row starts at that BPM and
    ends at the next, including the last-to-first pair. Phases are in turns.
    Uses the four-point Gauss integration of the original FCC tuning example.
    """
    if targets is not None:
        locations = {}
        for target in targets:
            if target.optimize_log:
                raise ValueError(f'Analytical quadrupole response requires a linear target: {target.tar}')
            if isinstance(target.tar, tuple):
                key, at = target.tar
                locations.setdefault(key, []).append(at)
        beta_at = list(dict.fromkeys(locations.get('betx', []) + locations.get('bety', [])))
        alpha_at = list(dict.fromkeys(locations.get('alfx', []) + locations.get('alfy', [])))
        dispersion_at = list(dict.fromkeys(locations.get('dx', [])))
        # A selected phase row always ends at the next BPM in the measurement.
        if 'dmux' not in locations and 'dmuy' not in locations:
            phase_at = ()
    quad_indices = reference.rows.indices[quadrupoles]
    lengths = np.array([line[name].length for name in quadrupoles])
    obs_indices = reference.rows.indices[list(beta_at)]
    alpha_indices = reference.rows.indices[list(alpha_at)]
    dispersion_indices = reference.rows.indices[list(dispersion_at)]
    phase_indices = reference.rows.indices[list(phase_at)]

    def quad_samples(tw, plane):
        # A distributed dk1 acts all along the quadrupole. Its response is the
        # integral of thin-kick responses, whose beta, phase and dispersion vary
        # with the source position inside the magnet. We sample that integrand
        # at four Gauss-Legendre points, rather than replace the whole magnet by
        # one kick or average its entrance and exit values.
        #
        # leggauss(4) supplies nodes and weights on [-1, 1]. Map the nodes to
        # distances ell in [0, L] and multiply the weights by L/2, so that
        # integral_0^L f(s) ds ~= sum_j weights[j] * f(ell[j]). The mapped
        # weights have units of length and sum to L. This rule integrates
        # polynomials through degree seven exactly; the actual response is
        # not polynomial, so this remains an approximation to its integral.
        #
        # Starting from the entrance Twiss, propagate to each sample using the
        # uncoupled, constant-gradient quadrupole matrix: a = M11, b = M12.
        # Focusing uses sin/cos, defocusing uses sinh/cosh, and zero gradient
        # uses the drift limit. The factors of 1 + delta account for momentum.
        # From a and b we obtain local beta, phase advance (in turns), and
        # dispersion without tracking or another Twiss calculation.
        #
        # Arrays have shape (quadrupoles, four samples). The response functions
        # below evaluate their kernels at these samples and sum with the same
        # length weights, giving derivatives per distributed dk1 [m^-2].
        nodes, weights = np.polynomial.legendre.leggauss(4)
        ell = lengths[:, None] * (nodes + 1)[None, :] / 2
        weights = lengths[:, None] * weights[None, :] / 2
        sign = 1 if plane == 'x' else -1
        k1 = np.array([line[name].k1 for name in quadrupoles])
        momentum = 1 + tw.delta[quad_indices]
        k = sign * k1 / momentum
        root = np.sqrt(np.abs(k))[:, None]
        phase = root * ell
        a = np.where(k[:, None] >= 0, np.cos(phase), np.cosh(phase))
        safe = np.where(root > 0, root, 1)
        b = np.where(k[:, None] >= 0, np.sin(phase), np.sinh(phase)) / safe
        b = np.where(root > 0, b, ell) / momentum[:, None]
        beta = tw['bet' + plane][quad_indices, None]
        alpha = tw['alf' + plane][quad_indices, None]
        gamma = (1 + alpha**2) / beta
        beta_at = a * a * beta - 2 * a * b * alpha + b * b * gamma
        dmu = np.arctan2(b, a * beta - b * alpha) / (2 * np.pi)
        mu_at = tw['mu' + plane][quad_indices, None] + dmu
        dispersion_at = (
            a * tw['d' + plane][quad_indices, None]
            + b * tw['dp' + plane][quad_indices, None]
        )
        return beta_at, mu_at, weights, dispersion_at

    def beta_tune_response(tw):
        """Derivatives of beta_x, beta_y, Qx and Qy versus each dk1."""
        blocks = []
        tune_rows = []
        for plane, sign in [('x', 1), ('y', -1)]:
            beta, mu, weights, _ = quad_samples(tw, plane)
            tune = tw['q' + plane]
            response = np.zeros((len(obs_indices), len(quadrupoles)))
            for j in range(beta.shape[1]):
                diff = np.abs(tw['mu' + plane][obs_indices, None] - mu[None, :, j])
                response += (
                    -sign
                    * tw['bet' + plane][obs_indices, None]
                    * beta[None, :, j]
                    * weights[None, :, j]
                    * np.cos(4 * np.pi * diff - 2 * np.pi * tune)
                    / (2 * np.sin(2 * np.pi * tune))
                )
            blocks.append(response)
            tune_rows.append(sign * np.sum(beta * weights, axis=1) / (4 * np.pi))
        return blocks, tune_rows

    def alpha_response(tw):
        """Derivatives of alpha_x and alpha_y versus each dk1."""
        rows = []
        for plane, sign in [('x', 1), ('y', -1)]:
            beta, mu, weights, _ = quad_samples(tw, plane)
            response = np.zeros((len(alpha_indices), len(quadrupoles)))
            for j in range(beta.shape[1]):
                diff = tw['mu' + plane][alpha_indices, None] - mu[None, :, j]
                phase = 4 * np.pi * np.abs(diff) - 2 * np.pi * tw['q' + plane]
                response += (
                    -sign
                    * beta[None, :, j]
                    * weights[None, :, j]
                    * (np.sin(phase) * np.sign(diff)
                       + tw['alf' + plane][alpha_indices, None] * np.cos(phase))
                    / (2 * np.sin(2 * np.pi * tw['q' + plane]))
                )
            rows.append(response)
        return rows

    def phase_response(tw):
        """Integrate the thin-lens phase-advance derivative through each quad."""
        if not len(phase_indices):
            return [np.empty((0, len(quadrupoles))) for _ in 'xy']
        start_s = tw.s[phase_indices]
        end_s = np.roll(start_s, -1).copy()
        end_s[-1] += tw.line_length
        nodes, _ = np.polynomial.legendre.leggauss(4)
        source_s = tw.s[quad_indices, None] + lengths[:, None] * (nodes + 1) / 2
        rows = []
        for plane, sign in [('x', 1), ('y', -1)]:
            beta, mu, weights, _ = quad_samples(tw, plane)
            tune = tw['q' + plane]
            response = np.zeros((len(phase_indices), len(quadrupoles)))
            for j in range(beta.shape[1]):
                # Source-to-BPM phase, wrapped by one full tune across ring start.
                advance = (tw['mu' + plane][phase_indices, None] - mu[None, :, j]
                           + (start_s[:, None] < source_s[None, :, j]) * tune)
                sine = np.sin(4 * np.pi * advance - 2 * np.pi * tune)
                between = ((source_s[None, :, j] - start_s[:, None]) % tw.line_length
                           < (end_s - start_s)[:, None])
                response += sign * beta[None, :, j] * weights[None, :, j] / (4 * np.pi) * (
                    between + (np.roll(sine, -1, axis=0) - sine) / (2 * np.sin(2 * np.pi * tune)))
            rows.append(response)
        return rows

    def horizontal_dispersion_response(tw):
        """Integrate -Gx(s, source)*Dx(source) through each normal quadrupole.

        A normal trim gives delta(px) = -dk1*x*ds; differentiating with respect
        to delta gives the dispersion kick -dk1*Dx*ds on the clean orbit.
        Use the same Gauss nodes and exact quadrupole transport as beta/alpha.
        """
        beta, mu, weights, dx = quad_samples(tw, 'x')
        response = np.zeros((len(dispersion_indices), len(quadrupoles)))
        for j in range(beta.shape[1]):
            diff = np.abs(tw.mux[dispersion_indices, None] - mu[None, :, j])
            green = (
                np.sqrt(tw.betx[dispersion_indices, None] * beta[None, :, j])
                * np.cos(2 * np.pi * diff - np.pi * tw.qx)
                / (2 * np.sin(np.pi * tw.qx))
            )
            response -= green * dx[None, :, j] * weights[None, :, j]
        return response

    beta, tunes = beta_tune_response(reference)
    alpha = alpha_response(reference)
    phase = phase_response(reference)
    dx = horizontal_dispersion_response(reference)
    if targets is None:
        matrix = np.vstack([*beta, *alpha, *phase, dx, *tunes])
    else:
        rows = dict(qx=tunes[0], qy=tunes[1])
        for key, names, block in [
            ('betx', beta_at, beta[0]), ('bety', beta_at, beta[1]),
            ('alfx', alpha_at, alpha[0]), ('alfy', alpha_at, alpha[1]),
            ('dmux', phase_at, phase[0]), ('dmuy', phase_at, phase[1]),
            ('dx', dispersion_at, dx),
        ]:
            for name, row in zip(names, block, strict=True):
                rows[key, name] = row
        try:
            matrix = np.vstack([rows[t.tar] for t in targets])
        except KeyError as exc:
            raise ValueError(f'No analytical quadrupole response for {exc}') from exc
    bx, _, weights, _ = quad_samples(reference, 'x')
    by, _, _, _ = quad_samples(reference, 'y')
    scales = 1 / np.maximum(np.sum(bx * weights, axis=1), np.sum(by * weights, axis=1))
    return matrix, scales


def skew_quadrupole_optics(line, reference, groups):
    """Midpoint optics and trim scales for physical sextupoles, including split magnets."""
    skew_indices = reference.rows.indices[[names[0] for names in groups]]
    ell = np.array([sum(line.get(n).length for n in names) for names in groups]) / 2
    optics = dict(s=reference.s[skew_indices] + ell,
                  dx=reference.dx[skew_indices] + ell * reference.dpx[skew_indices])
    for plane in 'xy':
        beta = reference['bet' + plane][skew_indices]
        alpha = reference['alf' + plane][skew_indices]
        optics['bet' + plane] = beta - 2 * alpha * ell + (1 + alpha**2) / beta * ell**2
        optics['mu' + plane] = reference['mu' + plane][skew_indices] + np.arctan2(
            ell, beta - alpha * ell
        ) / (2 * np.pi)
    optics['scale'] = 1 / np.sqrt(optics['betx'] * optics['bety'])
    return optics


def skew_quadrupole_derivatives(reference, optics, observations):
    """Return each BPM observable's derivative per integrated skew strength [m^-1]."""
    indices = reference.rows.indices[observations]
    wrap = optics['s'][None, :] > reference.s[indices, None]
    dmu = {
        plane: reference['mu' + plane][indices, None]
        - optics['mu' + plane][None, :]
        + wrap * reference['q' + plane]
        for plane in 'xy'
    }
    derivatives = {}
    for key, sign in [('f1001', -1), ('f1010', 1)]:
        response = (
            np.sqrt(optics['betx'] * optics['bety'])[None, :]
            * np.exp(2j * np.pi * (dmu['x'] + sign * dmu['y']))
            / (4 * (1 - np.exp(2j * np.pi * (reference.qx + sign * reference.qy))))
        )
        derivatives[key + '.real'] = response.real
        derivatives[key + '.imag'] = response.imag
    # A thin skew quad gives delta(py) = delta(ksl[1])*x. Differentiating
    # with respect to delta gives a vertical kick Dx*delta(ksl[1]). In the
    # clean straight sextupole, propagate Dx to the same midpoint as beta/mu.
    derivatives['dy'] = (
        np.sqrt(reference.bety[indices, None] * optics['bety'][None, :])
        * np.cos(2 * np.pi * dmu['y'] - np.pi * reference.qy)
        / (2 * np.sin(np.pi * reference.qy))
        * optics['dx'][None, :]
    )
    return derivatives


def skew_quadrupole_response(line, reference, groups, observations):
    """Standalone matrix in Re/Im f1001, Re/Im f1010, Dy block order and knob scales."""
    optics = skew_quadrupole_optics(line, reference, groups)
    derivatives = skew_quadrupole_derivatives(reference, optics, observations)
    return np.vstack(list(derivatives.values())), optics['scale']
