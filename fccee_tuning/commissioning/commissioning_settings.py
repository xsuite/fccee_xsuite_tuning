"""Shared settings for response preparation, commissioning and the error ramp."""

from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from fccee_tuning.corrections import corr_coupling
from fccee_tuning.corrections.corr_orbit import DEFAULT_ORBIT_CLEANUP_SETTINGS
from fccee_tuning.corrections.orbit_tune_feedback import FeedbackSettings, IPFeedbackSettings


def make_measurement_rngs(settings):
    """Keep independent readout streams across all stages and optics points."""
    return SimpleNamespace(
        orbit=np.random.default_rng(settings.orbit.noise_seed),
        coupling=np.random.default_rng(settings.coupling.rdt_noise_seed),
        phase=np.random.default_rng(settings.optics.phase_noise_seed))


def make_commissioning_settings():
    """Return independent settings; callers may override them before use."""
    # Orbit, coupling, optics and tune correction settings.
    settings = SimpleNamespace(
        orbit=copy(DEFAULT_ORBIT_CLEANUP_SETTINGS),
        coupling=copy(corr_coupling.DEFAULT_COUPLING_CORR_SETTINGS),
        optics=SimpleNamespace(
            phase_scale=1e-4, dispersion_weight=3e3, tune_tol=1e-5,
            ir_phase_weight=5., ir_half_length=500., rcond=1e-5, max_trim_change=0.5,
            phase_rms_tol=3e-4, phase_max_tol=1e-2, horizontal_dispersion_rms_tol=1e-3,
            interaction_points=('ipa', 'ipd', 'ipg', 'ipj'),
            phase_noise_std=1e-4, phase_noise_seed=12346,  # turns per BPM pair and plane
            gains=tuple(2.**-i for i in range(9)), noise_margin_sigma=3.),
        tunes=SimpleNamespace(tune_tol=1e-5, scan_step=.05,
            gains=tuple(2.**-i for i in range(9))),
        alternate_tunes=True, feedback=FeedbackSettings(max_tune_steps=1),
        initial_max_iterations=40, max_iterations=10,
        polishing=SimpleNamespace(c_minus_tol=3e-4, max_iterations=40),
        chromaticity=SimpleNamespace(chromaticity_tol=.1, response_step=1e-4,
            delta_chrom=2e-4, rcond=1e-8, gains=tuple(2.**-i for i in range(9))),
        max_orbit_failures=6, max_consecutive_orbit_failures=3,  # Squeeze destinations only.
        initial_reduction=.30, max_reduction=.50)
    settings.orbit.corrector_strength_weight = 1e-3  # Fallback before initial cleanup selects a weight.
    settings.orbit.relative_tolerance = 1e-2  # Stop on orbit-objective changes below 1%.
    settings.orbit.noise_std = 1e-6  # metres RMS per BPM and plane, including threading.
    settings.orbit.noise_seed = 12347
    settings.coupling.rdt_noise_std = 1.25e-3  # RMS magnitude of each complex on-momentum RDT error.
    settings.coupling.rdt_noise_seed = 12348
    settings.coupling.dispersion_weight = 10.  # m^-1
    settings.coupling.c_minus_tol = 0.003
    settings.coupling.dispersion_rms_tol = 0.003
    settings.coupling.gains = tuple(2.**-i for i in range(1, 10))
    settings.coupling.rescale_tunes = True
    return settings


@dataclass(frozen=True)
class IPSettings:
    max_iterations: int = 12
    minimum_relative_improvement: float = 1e-4
    # Live feedback only. Nominal calibration uses the fixed IPFeedbackSettings defaults.
    waist_feedback: IPFeedbackSettings = IPFeedbackSettings()
    waist_alpha_tolerance: float = .01
    waist_beta_relative_tolerance: float = .005

    c_minus_tolerance: float = 3e-4
    ip_rdt_tolerance: float = 3e-4
    ip_dy_tolerance: float = 1e-6
    momentum_offsets: tuple = (-.003, .003, -.006, .006)
    vertical_reference_emittance: float = 2.842828e-12
    off_coupling_growth: float = 1.2
    off_beta_rms_tolerance: float = .01
    response_workers: int = 3

    def targets_met(self, stage, metrics):
        if stage == 'waist':
            return (metrics['max_ip_alpha'] <= self.waist_alpha_tolerance
                    and metrics['max_ip_beta_relative_error'] <= self.waist_beta_relative_tolerance)
        return all(np.isfinite(metrics[key]) and metrics[key] <= limit * (1 + 1e-7)
                   for key, limit in self.limits().items())

    def limits(self):
        return dict(max_ip_alpha=self.waist_alpha_tolerance,
            max_ip_beta_relative_error=self.waist_beta_relative_tolerance,
            c_minus=self.c_minus_tolerance, max_ip_f1001=self.ip_rdt_tolerance,
            max_ip_f1010=self.ip_rdt_tolerance, max_ip_dy_m=self.ip_dy_tolerance)

    def off_c_minus_limit(self, incoming):
        return max(self.c_minus_tolerance, self.off_coupling_growth * incoming)


def commissioning_ip_settings():
    return IPSettings(waist_alpha_tolerance=.03, c_minus_tolerance=5e-4)


def commissioning_skew_settings(settings):
    from fccee_tuning.corrections.corr_chromatic_dy_and_coupling import ChromaticDyAndCouplingSettings
    return ChromaticDyAndCouplingSettings(dy_limit_m=settings.coupling.dispersion_rms_tol)
