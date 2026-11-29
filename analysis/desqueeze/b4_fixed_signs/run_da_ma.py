"""DA/initial-delta survival maps for the corrected machine with fixed b4 signs."""
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent/'da_ma_300_turns'
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('b4_fixed_signs_da_ma',ROOT/'111_da_ma.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.INPUT=module.CLEAN_INPUT=OUT.parent/'squeezed/machine.json'
module.OUTPUT_DIR=OUT
module.SHOW_PLOTS=False
module.NUM_TURNS=300
original_prepare=module.prepare_machine

def prepare(clean):
    line,tw,info=original_prepare(clean)
    assert float(line['on_error_field_k3'])==1.
    assert line.metadata['tuning_errors']['systematic_sign_convention']=='aperture_parity_v1'
    assert float(line['on_errors'])==(0. if clean else 1.)
    assert float(line['on_nonlinear'])==1.
    for record in line.metadata['tuning_errors']['magnets'].values():
        if 'b4' in record['field_units']:
            assert all((float(line[name].knl_rel[3])==0.) == clean for name in record['names'])
    info.update(normal_octupole_error_switch=float(line['on_error_field_k3']),
                systematic_sign_convention=line.metadata['tuning_errors']['systematic_sign_convention'])
    return line,tw,info
module.prepare_machine=prepare
original_plot=module.plot_results

def plot(results):
    # Keep the existing plotting convention, with an explicit label for this input.
    module.SHOW_PLOTS=True
    try:
        original_plot(results)
    finally:
        module.SHOW_PLOTS=False
    for scan in ('da','ma'):
        fig=module.plt.figure(f'FCC-ee {module.TWISS_METHOD} {scan.upper()}')
        fig.axes[0].set_title('Clean — no radiation')
        fig.axes[1].set_title('Corrected, fixed b4 signs — no radiation')
        for suffix in ('png','pdf'):
            fig.savefig(OUT/f'{scan}_comparison.{suffix}',dpi=180)
        module.plt.close(fig)
module.plot_results=plot

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'summary.json').exists():
        raise RuntimeError('DA/MA output already exists; preserve it and choose another directory')
    print('Started',datetime.now(ZoneInfo('Europe/Zurich')).isoformat(timespec='seconds'),flush=True)
    print('Input:',module.INPUT,flush=True)
    print('All b4 errors enabled with fixed aperture parity; nominal octupoles retained.',flush=True)
    module.main()
