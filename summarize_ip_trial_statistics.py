"""Live comparison of the two independent 50-particle batches."""
from pathlib import Path
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from radiation_tools import save_json

ROOT=Path(__file__).resolve().parent/'experiments/ip_dispersion_guard_20261217'
OUTPUT=ROOT/'comparison'
MODES=('off_momentum','hybrid')


def summarize():
    OUTPUT.mkdir(exist_ok=True)
    reports={};rows=[];complete=True
    for mode in MODES:
        reports[mode]=[]
        for suffix in ('','_batch2'):
            path=ROOT/f'transmission_132601_joint_{mode}{suffix}/bb_on/summary.json'
            if not path.exists():return False
            summary=json.loads(path.read_text())
            reports[mode].append(summary)
            complete &= summary['status']=='complete'
    common=min(s['tracked_turns'] for cases in reports.values() for s in cases)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True,layout='constrained')
    grid=np.arange(common+1)
    for axis,mode in zip(axes,MODES):
        survivors=[];batch_rows=[]
        for index,summary in enumerate(reports[mode]):
            # Loss at turn t means no longer present after completing t+1 turns.
            losses=np.sort([loss['turn'] for loss in summary['losses']])
            count=summary['num_particles']-np.searchsorted(losses,grid,side='left')
            survivors.append(count)
            axis.step(grid,100*count/summary['num_particles'],where='post',alpha=.65,
                      label=f'Batch {index+1}: {count[-1]}/50')
            batch_rows.append(dict(batch=index+1,survivors_at_common_turn=int(count[-1]),
                                   tracked_turns=summary['tracked_turns']))
        combined=sum(survivors)
        axis.step(grid,combined,where='post',color='#172e40',lw=2,label=f'Combined: {combined[-1]}/100')
        rows.append(dict(scheme=mode,turns=common,survivors=int(combined[-1]),particles=100,batches=batch_rows))
        axis.set(title=mode.replace('_',' ').capitalize(),xlabel='Completed turns',ylim=(65,101),xlim=(0,max(common,1)))
        axis.grid(alpha=.25);axis.legend(fontsize=9)
    axes[0].set_ylabel('Survival [%]')
    fig.suptitle(f'132601 · joint correction · 50% intensity · matched comparison at {common:,} turns')
    fig.savefig(OUTPUT/'two_batch_survival.png',dpi=160)
    if complete:fig.savefig(OUTPUT/'two_batch_survival.pdf')
    plt.close(fig)
    save_json(OUTPUT/'two_batch_survival.json',dict(status='complete' if complete else 'running',rows=rows))
    return complete


if __name__=='__main__':
    while not summarize():time.sleep(30)
