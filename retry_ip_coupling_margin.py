"""Resume seed 132601 with an explicit post-IP global coupling margin."""
from pathlib import Path
import logging
from corr_ip import IPSettings,run_ip_correction,plan_ip_correction
from commissioning_settings import make_commissioning_settings
from progress_log import start_progress_log

ROOT=Path(__file__).resolve().parent
INPUT=ROOT/'experiments/cached_ip_validation_20261217/seed_132601/ip/correction/corrected_machine.json.gz'
OUTPUT=ROOT/'experiments/cached_ip_validation_20261217/seed_132601_margin5e4/ip'
REFERENCE=ROOT/'experiments/minimal_reference'
SETTINGS=IPSettings(c_minus_tolerance=5e-4,check_directions=0,allow_measured_fallback=False)

if __name__=='__main__':
    if (OUTPUT/'correction/progress.json').exists():raise FileExistsError(OUTPUT)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s: %(message)s')
    logging.getLogger('xdeps').setLevel(logging.WARNING)
    handler=start_progress_log(OUTPUT/'progress.jsonl',workflow='Cached IP: 5e-4 final coupling ceiling',
        settings=make_commissioning_settings(),input_file=INPUT)
    try:
        plan_ip_correction(SETTINGS)
        run_ip_correction(INPUT,OUTPUT/'correction',REFERENCE,settings=SETTINGS)
    finally:
        logging.getLogger().removeHandler(handler);handler.close()
