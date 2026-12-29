"""Plot turn-by-turn BeamStatsMonitor output at the injection experiment's IP."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.ticker import MultipleLocator


def _ip_average_label(values, counts, unit):
    """Give each nonempty turn in the last 100 passes equal weight."""
    window = values[-100:]
    valid = (counts[-100:] > 0) & np.isfinite(window)
    average = f'{window[valid].mean():.4g} {unit}' if valid.any() else '—'
    return f'Average over last {len(window)} turns · {average}'


def plot_ip_stats(out, *, pdf_pages=None, page_label=None, save_individual=True):
    out=Path(out)
    report=json.loads((out/'summary.json').read_text())
    info=report['ip_monitor']
    normalization=json.loads((out/'ip_normalization.json').read_text())
    with np.load(out/'ip_stats.npz') as f:data={k:f[k].copy() for k in f.files}
    turn=data['turns'];counts=data['num_particles']
    fig=plt.figure(figsize=(12,13),layout='constrained');grid=fig.add_gridspec(5,2)
    top=fig.add_subplot(grid[0,:]);top.step(turn,counts/report['num_particles']*100,where='post',color='#008678')
    top.set(ylabel='Survival at IP [%]',ylim=(-2,105),title=f'{counts[-1]:g}/{report["num_particles"]} particles at IP on pass {int(turn[-1])+1}')
    axes=[top]
    for i,(key,label,scale,unit) in enumerate([('x','x',1e6,'µm'),('y','y',1e6,'µm'),('zeta','ζ',1e3,'mm'),('delta','δ',100,'%')]):
        if key in ('x','y'):
            scale=1/normalization[f'sigma_{key}_m'];unit=f'σ{key},β,nom'
        for j,stat in enumerate(['mean','sigma']):
            value=data[f'{stat}_{key}'].copy()
            if stat=='mean':value-=info['closed_orbit'][key]
            value*=scale
            ax=fig.add_subplot(grid[i+1,j]);ax.plot(turn,value,color='#008678',lw=.65)
            ylabel=f'Centroid {label} − {label}CO [{unit}]' if stat=='mean' else f'RMS {label} [{unit}]'
            ax.set(ylabel=ylabel,title=_ip_average_label(value, counts, unit))
            if key=='y' and stat=='sigma':
                ax.set_ylim(0,30)
                ax.yaxis.set_major_locator(MultipleLocator(5))
                if np.any(value>30):
                    ax.text(.98,.96,'Spikes above 30σ clipped',transform=ax.transAxes,
                            ha='right',va='top',fontsize=9,color='#666')
            if stat=='mean':ax.axhline(0,color='#888888',ls='--',lw=.7)
            axes.append(ax)
    for ax in axes:
        ax.grid(alpha=.25);ax.set(xlabel='Turn index (0 = first IP passage)',xlim=(0,max(turn[-1],1)))
        ax.xaxis.set_major_locator(MultipleLocator(max(50,50*np.ceil((turn[-1]+1)/500))))
    dispersion='zero injected D/Dpx'
    hybrid=f' {report["hybrid_betatron_sigmas"]:+.3f} betatron σ'
    machine_label=report['machine_label']
    title=f'{machine_label} · {info["element"]} · Δδ = {report["energy_offset"]*100:+g}%{hybrid} · {dispersion}\nBeamStatsMonitor: instantaneous moments of particles reaching the IP; local 6D closed-orbit reference'
    if page_label:title=page_label+'\n'+title
    fig.suptitle(title)
    stem='ip_centroids_and_sizes_sigmas'
    fig.supxlabel(f'Fixed betatron reference: σx = {normalization["sigma_x_m"]*1e6:.4g} µm; σy = {normalization["sigma_y_m"]*1e9:.4g} nm. Dispersion excluded.\n'+normalization['description'],fontsize=10)
    if save_individual:
        for ext in ['png','pdf']:fig.savefig(out/f'{stem}.{ext}',dpi=140)
    if pdf_pages is not None:pdf_pages.savefig(fig,dpi=140)
    plt.close(fig)
    return dict(turns=int(turn[-1])+1,surviving_particles=float(counts[-1]),ip=info['element'])


def plot_profile(directory):
    """Equal-turn-average transverse density from individual IP particle records."""
    out=Path(directory)
    report=json.loads((out/'summary.json').read_text())
    norm=json.loads((out/'ip_normalization.json').read_text())
    with np.load(out/'ip_final_particles.npz') as z:data={k:z[k].copy() for k in z.files}
    live=data['state']>0
    counts=live.sum(axis=0);nonempty=counts>0
    info=dict(turn_start=int(data['turns'][0]),turn_stop_exclusive=int(data['turns'][-1])+1,
              recorded_turns=len(counts),nonempty_turns=int(nonempty.sum()),
              particle_passages=int(live.sum()),min_particles=int(counts.min()),max_particles=int(counts.max()),
              final_survivors=report['surviving_particles'],
              reference='Fixed local synchronous closed orbit, nominal betatron sigmas; no per-turn recentering',
              weighting='Each nonempty turn has equal weight; within a turn all surviving particles have equal weight. Not independent particle samples.')
    if not live.any():
        fig,ax=plt.subplots(figsize=(9,4));ax.axis('off')
        ax.text(.5,.5,'No particles reach the IP in the final recording window.',ha='center')
        for ext in ['png','pdf']:fig.savefig(out/f'final_transverse_profile.{ext}',dpi=150)
        plt.close(fig)
        (out/'final_transverse_profile.json').write_text(json.dumps(info,indent=2)+'\n')
        return info
    weights=np.broadcast_to(1/np.maximum(counts,1)/nonempty.sum(),live.shape)[live]
    values={k:(data[k][live]-report['ip_monitor']['closed_orbit'][k])/norm[f'sigma_{k}_m'] for k in ['x','y']}
    histograms={}
    for key,v in values.items():
        mean=float(np.sum(weights*v));rms=float(np.sqrt(np.sum(weights*(v-mean)**2)))
        info[key]=dict(centroid_nominal_sigma=mean,rms_nominal_sigma=rms,rms_m=rms*norm[f'sigma_{key}_m'])
    clearance=report['clearance_envelopes']
    case_label=f' · {clearance["stored_sigmas"]:g}σ circulating'
    machine_label=report['machine_label']
    title=(f'{machine_label} · {report["ip_monitor"]["element"]} · Δδ = {report["energy_offset"]*100:+g}%{case_label}\n'
           f'Transverse profiles averaged over turns {info["turn_start"]}–{info["turn_stop_exclusive"]-1} · '
           f'{info["final_survivors"]}/{report["num_particles"]} final survivors')
    footer=(f'{len(counts)} recorded turns; {info["particle_passages"]} particle passages. Equal weight per nonempty turn; repeated samples of the same particles.\n'
            'Fixed closed-orbit reference includes centroid motion. Density normalized to surviving particles, not injected charge.\n'
            'Nominal betatron scales use the ideal SR equilibrium εx and εy = 2 pm.')
    with PdfPages(out/'final_transverse_profile.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        for col,key in enumerate(['x','y']):
            v=values[key]
            extent=max(abs(v).max()*1.03,4.)
            limits=(-extent,extent)
            bins=np.linspace(*limits,121)
            hist,_=np.histogram(v,bins=bins,weights=weights)
            density=hist/np.diff(bins)
            histograms[key+'_edges']=bins;histograms[key+'_density']=density
            g=np.linspace(*limits,1500)
            for row in range(2):
                ax=axes[row,col];ax.stairs(density,bins,color='#008678',lw=1.5,label='500-turn average' if len(counts)==500 else 'Recorded-turn average')
                if key == 'y':
                    ax.plot(g, np.exp(-g*g/2)/np.sqrt(2*np.pi), color='#15212e',
                            label='Gaussian εy = 2 pm')
                ax.set(xlabel=f'({key} − {key}CO) / σ{key},β,nom',ylabel='Probability density',xlim=limits)
                ax.grid(alpha=.2)
                if row:
                    ax.set_yscale('log')
                    positive=density[density>0]
                    ax.set_ylim(max(positive.min()/3,1e-8),max(density.max(),.4)*2)
                else:
                    ax.set_title(f'{key}: centroid {info[key]["centroid_nominal_sigma"]:.3f}σ; RMS {info[key]["rms_nominal_sigma"]:.3f}σ')
                    ax.legend(fontsize=9)
        fig.suptitle(title,fontsize=13);fig.supxlabel(footer,fontsize=9)
        fig.savefig(out/'final_transverse_profile.png',dpi=155);pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,7),layout='constrained')
        h=ax.hist2d(values['x'],values['y'],bins=[histograms['x_edges'],histograms['y_edges']],weights=weights,density=True,norm=LogNorm(),cmap='viridis')
        fig.colorbar(h[3],ax=ax,label='Probability density')
        ax.set(xlabel='(x − xCO) / σx,β,nom',ylabel='(y − yCO) / σy,β,nom')
        fig.suptitle(title,fontsize=12);fig.supxlabel(footer,fontsize=9)
        fig.savefig(out/'final_transverse_profile_xy.png',dpi=155);pdf.savefig(fig);plt.close(fig)
    np.savez_compressed(out/'final_transverse_profile_histograms.npz',**histograms)
    (out/'final_transverse_profile.json').write_text(json.dumps(info,indent=2)+'\n')
    return info
