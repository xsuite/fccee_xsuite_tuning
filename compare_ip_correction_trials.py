"""Compare existing 132601 trials without rerunning or changing machines."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from radiation_tools import save_json

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'experiments/ip_dispersion_guard_20261217/comparison'
VARIANTS=('original','guard','joint')
MODES=('off_momentum','hybrid')
LABELS={'original':'Original','guard':'Dispersion only','joint':'Joint coupling + dispersion'}
COLORS={'original':'#777777','guard':'#d89012','joint':'#008577'}


def run():
    OUTPUT.mkdir(exist_ok=True)
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True,layout='constrained')
    rows=[]
    for column,mode in enumerate(MODES):
        for variant in VARIANTS:
            directory=(ROOT/f'experiments/transmission_132601_{mode}_n050/bb_on' if variant=='original'
                else ROOT/f'experiments/ip_dispersion_guard_20261217/transmission_132601_{variant}_{mode}/bb_on')
            summary=json.loads((directory/'summary.json').read_text())
            norm=json.loads((directory/'ip_normalization.json').read_text())
            checkpoint=json.loads((directory/'checkpoint.json').read_text())
            with np.load(directory/'ip_stats.npz') as data:
                stats={key:data[key].copy() for key in data.files}
            losses=[]
            for loss in summary['losses']:
                i=checkpoint['particle_id'].index(loss['particle_id'])
                x,y=checkpoint['x'][i],checkpoint['y'][i]
                losses.append(dict(loss,terminal_x_mm=1000*x if np.isfinite(x) else None,terminal_y_mm=1000*y if np.isfinite(y) else None,
                    vertical_radius_fraction=y*y/(x*x+y*y) if np.isfinite(x*x+y*y) and x*x+y*y else None))
            row=dict(variant=variant,mode=mode,turns=summary['tracked_turns'],
                survivors=summary['surviving_particles'],energy_offset=summary['energy_offset'],
                betatron_sigmas=summary['betatron_amplitude_sigmas'],losses=losses)
            rows.append(row)
            turns=np.r_[0,sorted(loss['turn'] for loss in losses),summary['tracked_turns']]
            survival=np.r_[50,50-np.arange(1,len(losses)+1),summary['surviving_particles']]*2
            axes[0,column].step(turns,survival,where='post',color=COLORS[variant],label=LABELS[variant])
            starts=np.arange(0,len(stats['turns']),100)
            for axis,key in zip(axes[1:,column],('x','y')):
                medians=[np.median(stats['sigma_'+key][i:i+100])/norm['sigma_'+key+'_m'] for i in starts]
                axis.plot(starts+50,medians,color=COLORS[variant])
        axes[0,column].set_title(mode.replace('_',' ').capitalize())
        axes[0,column].legend(fontsize=9)
        axes[0,column].set_ylim(65,101)
        axes[-1,column].set_xlabel('Turn')
        for ax in axes[:,column]:ax.grid(alpha=.25);ax.set_xlim(0,6000)
    for axis,label in zip(axes[:,0],('Survival [%]','IP RMS x [nominal betatron σ]','IP RMS y [nominal betatron σ]')):
        axis.set_ylabel(label)
    fig.suptitle('132601 · half intensity · same clearance, initial draws and radiation seeds\nSizes: 100-turn medians; surviving population only')
    for ext in ('png','pdf'):fig.savefig(OUTPUT/f'correction_comparison.{ext}',dpi=160)
    plt.close(fig)
    save_json(OUTPUT/'comparison.json',rows)
    for row in rows:
        fractions=[loss['vertical_radius_fraction'] for loss in row['losses'] if loss['vertical_radius_fraction'] is not None]
        print(row['variant'],row['mode'],row['survivors'],'vertical-dominated terminal positions',sum(v>.5 for v in fractions),'of',len(fractions))


if __name__=='__main__':run()
