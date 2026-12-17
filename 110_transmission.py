"""Run one injection configuration. Edit constants here; no command-line arguments.

off_momentum: zero betatron amplitude, solve energy offset for the clearance.
betatron: zero energy offset, solve transverse displacement for the clearance.
hybrid: fixed betatron amplitude, solve energy offset for the remaining gap.
Use an existing lattice element for INJECTION_ELEMENT; the optics are measured
there, including the local radiation sawtooth. This does not rematch the ring.
"""
from pathlib import Path
from transmission import TransmissionSettings, run_transmission

HERE = Path(__file__).resolve().parent
MACHINE = HERE / 'experiments/commissioning_132504/final_machine.json.gz'
NOMINAL_REFERENCE = HERE / 'experiments/minimal_reference/optics/fccee_z_lcc_nominal.json'
OUTPUT_DIR = HERE / 'experiments/transmission_132504_hybrid_n050'
SCHEME = 'hybrid'                       # 'off_momentum', 'betatron', 'hybrid'
INJECTION_ELEMENT = 'septum.p'          # e.g. 'inj_kick1.1.p' for service-straight betatron injection
MONITOR_IP = 'ipa'
HYBRID_BETATRON_SIGMAS = 3.             # Stored clean-reference equilibrium betatron sigma
CIRCULATING_CLEARANCE_SIGMAS = 4.
INJECTED_CLEARANCE_SIGMAS = 2.5
SEPTUM_GAP_M = 2.8e-3                   # Gap between the two selected Gaussian envelopes
INJECTED_DISPERSION = 'zero'            # 'zero' or 'matched'
MOMENTUM_SIGN = None                    # Automatic sign giving positive x separation, or +/-1
MAXIMUM_MOMENTUM_OFFSET = .02

BEAM_BEAM = True
BEAMSTRAHLUNG = 'quantum'               # 'off' or 'quantum'; requires BB for quantum
MACHINE_HAS_ERRORS = True
LABEL = 'Seed 132504, minimal correction, 50% intensity'
# Prescribed strong bunch and circulating SR+BS spread for clearance.
# These are the explored 50% values; changing population does NOT silently
# rescale length/spread. Set all three for the physical scenario being studied.
STRONG_POPULATION = 1.069006e11
STRONG_GEMITT_X = 1.162497e-9
STRONG_GEMITT_Y = 2.842828e-12
STRONG_SIGMA_DELTA = .0011731206690887767  # Fractional RMS: 0.1173%, total SR + BS
STRONG_SIGMA_ZETA = .007583838745409716    # Metres: 7.584 mm RMS

INJECTED_GEMITT_X = .12e-9
INJECTED_GEMITT_Y = 10e-12
INJECTED_SIGMA_DELTA = .00038
INJECTED_SIGMA_ZETA = .00243
BUNCH_SEED = 1131977
RADIATION_SEED = 1141977
NUM_PARTICLES = 50
NUM_TURNS = 6000
BLOCK_TURNS = 50
PLOT_EVERY = 100
FINAL_PROFILE_TURNS = 500               # Equal weight per nonempty IP passage/turn
TRACKING_THREADS = 4
APERTURE_RADIUS = .025
RESUME = False                         # Set True and increase NUM_TURNS to extend a finished batch
VALIDATE_CHECKPOINT_RESUME = True

if __name__ == '__main__':
    result = run_transmission(TransmissionSettings(
        machine=MACHINE, nominal_reference=NOMINAL_REFERENCE, output_dir=OUTPUT_DIR,
        scheme=SCHEME, start=INJECTION_ELEMENT, monitor_ip=MONITOR_IP,
        hybrid_betatron_sigmas=HYBRID_BETATRON_SIGMAS,
        clearance=(CIRCULATING_CLEARANCE_SIGMAS,INJECTED_CLEARANCE_SIGMAS,SEPTUM_GAP_M),
        injected_dispersion=INJECTED_DISPERSION, momentum_sign=MOMENTUM_SIGN,
        maximum_momentum_offset=MAXIMUM_MOMENTUM_OFFSET,
        beam_beam=BEAM_BEAM, beamstrahlung=BEAMSTRAHLUNG, errors=MACHINE_HAS_ERRORS, label=LABEL,
        strong=dict(population=STRONG_POPULATION,gemitt_x=STRONG_GEMITT_X,gemitt_y=STRONG_GEMITT_Y,
                    sigma_delta=STRONG_SIGMA_DELTA,sigma_zeta=STRONG_SIGMA_ZETA),
        bunch=dict(gemitt_x=INJECTED_GEMITT_X,gemitt_y=INJECTED_GEMITT_Y,
                   sigma_delta=INJECTED_SIGMA_DELTA,sigma_zeta=INJECTED_SIGMA_ZETA,
                   bunch_seed=BUNCH_SEED,radiation_seed=RADIATION_SEED),
        num_particles=NUM_PARTICLES,turns=NUM_TURNS,block_turns=BLOCK_TURNS,plot_every=PLOT_EVERY,
        final_profile_turns=FINAL_PROFILE_TURNS,threads=TRACKING_THREADS,aperture_radius=APERTURE_RADIUS,
        resume=RESUME,validate_checkpoint_resume=VALIDATE_CHECKPOINT_RESUME))
