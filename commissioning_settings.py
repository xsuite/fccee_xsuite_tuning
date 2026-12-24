"""Shared configuration for response preparation (100b) and correction (101)."""

from copy import copy
from types import SimpleNamespace

import corr_coupling
from orbit_cleanup import DEFAULT_ORBIT_CLEANUP_SETTINGS
from orbit_tune_feedback import FeedbackSettings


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
        initial_reduction=.30, max_reduction=.50, min_reduction=.01)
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
