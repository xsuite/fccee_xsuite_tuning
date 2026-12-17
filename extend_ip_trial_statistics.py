"""Independent second batch for the two joint-corrected 132601 launches."""
from pathlib import Path
import hashlib
import json

from transmission import TransmissionSettings,run_transmission

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'experiments/ip_dispersion_guard_20261217'
BUNCH_SEED=1131978
RADIATION_SEED=1141978
TURNS=6000


def run_batch(mode):
    original=BASE/f'transmission_132601_joint_{mode}'
    config=json.loads((original/'configuration.json').read_text())['settings']
    summary=json.loads((original/'bb_on/summary.json').read_text())
    machine=Path(config['machine'])
    if hashlib.sha256(machine.read_bytes()).hexdigest()!=summary['input_sha256']:
        raise ValueError('Original joint-corrected machine has changed')
    config['bunch']=dict(config['bunch'],bunch_seed=BUNCH_SEED,radiation_seed=RADIATION_SEED)
    config.update(machine=machine,nominal_reference=Path(config['nominal_reference']),
        output_dir=BASE/f'transmission_132601_joint_{mode}_batch2',resume=False,
        num_particles=50,turns=TURNS,label=f'132601 joint correction · {mode} · independent batch 2')
    return run_transmission(TransmissionSettings(**config))
