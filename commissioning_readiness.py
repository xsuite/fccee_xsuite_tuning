"""Shared readiness criteria for commissioning and accepted squeeze points."""

from dataclasses import asdict, dataclass

import numpy as np

from corr_orbit import orbit_error


@dataclass(frozen=True)
class CommissioningReadiness:
    orbit_rms: float = 100e-6
    orbit_peak: float = 2e-3
    c_minus: float = 3e-3
    dy_rms: float = 3e-3
    phase_max: float = 2e-3

    def settings(self):
        return asdict(self)

    def optics_settings(self):
        from copy import copy
        from corr_phase import DEFAULT_PHASE_CORR_SETTINGS
        settings = copy(DEFAULT_PHASE_CORR_SETTINGS)
        settings.phase_max_tol = self.phase_max
        return settings

    def coupling_goals(self, optimizer, tw):
        metrics = optimizer.compute_metrics(tw)
        return dict(
            coupling_c_minus=bool(abs(metrics['c_minus']) < self.c_minus),
            vertical_dispersion=bool(metrics['dy_rms'] < self.dy_rms))

    def coupling_goal(self, optimizer, tw):
        return all(self.coupling_goals(optimizer, tw).values())

    def goals(self, correction, tw, *, chrom=True):
        opts = correction.optimizers
        goals = {}
        for plane in 'xy':
            readings = orbit_error(getattr(opts, 'orbit_' + plane), tw)
            finite = bool(len(readings) and np.all(np.isfinite(readings)))
            goals['orbit_' + plane + '_rms'] = bool(
                finite and np.sqrt(np.mean(readings**2)) <= self.orbit_rms)
            goals['orbit_' + plane + '_peak'] = bool(
                finite and np.max(np.abs(readings)) <= self.orbit_peak)
        goals.update(self.coupling_goals(opts.coupling, tw))
        goals.update(optics=bool(opts.optics.goal(tw)), tunes=bool(opts.tunes.goal(tw)))
        if chrom:
            goals['chromaticity'] = bool(opts.chromaticity.goal(tw))
        return goals
