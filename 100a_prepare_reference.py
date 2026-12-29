"""Prepare the clean reference at the desired bare working point. Edit constants."""
from pathlib import Path
from fccee_tuning.machine.optics import prepare_reference

HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE / 'large_beta_optics' / 'optics'
REFERENCE_DIR = HERE / 'experiments' / 'minimal_reference'
QX_OVER_QS = 2.2  # Fractional Qx = this times abs(Qs); retain original bare Qy.

if __name__ == '__main__':
    prepare_reference(SOURCE_DIR, REFERENCE_DIR, qx_over_qs=QX_OVER_QS)
