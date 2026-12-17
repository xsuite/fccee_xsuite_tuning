"""Read-only diagnostics of the stopped December transmission campaign.

Recompute mean-radiation optics on private lattice reloads without beam-beam.
Never change the correction results or resume the campaign.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from radiation_tools import prepare_radiating_line, STEPS_R_MATRIX, save_json, COORDINATES

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'experiments/transmission_diagnosis_20261217'
SEEDS = (132504, 132601, 132602)
MODES = ('hybrid', 'off_momentum', 'betatron')
OFFSETS = np.arange(-18, 19) * .0005
NOMINAL = ROOT / 'experiments/minimal_reference/optics/fccee_z_lcc_nominal.json'


def analyse_tracking():
    rows = []
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex='col', layout='constrained')
    for col, mode in enumerate(MODES):
        for seed in SEEDS:
            directory = ROOT / f'experiments/transmission_{seed}_{mode}_n050/bb_on'
            report = json.loads((directory/'summary.json').read_text())
            norm = json.loads((directory/'ip_normalization.json').read_text())
            with np.load(directory/'ip_stats.npz') as data:
                a = {k: data[k].copy() for k in data.files}
            with np.load(directory/'tracking.npz') as data:
                t = {k: data[k].copy() for k in data.files}
            checkpoint = json.loads((directory/'checkpoint.json').read_text())
            losses = []
            for loss in report['losses']:
                pid = loss['particle_id']
                j = checkpoint['particle_id'].index(pid)
                i = int(np.flatnonzero(t['particle_id'][:, 0] == pid)[0])
                valid = np.flatnonzero(t['state'][i] > 0)
                last = int(valid[-1]) if len(valid) else 0
                x, y = checkpoint['x'][j], checkpoint['y'][j]
                losses.append(dict(loss, terminal_x_m=x, terminal_y_m=y,
                    terminal_delta=checkpoint['delta'][j],
                    terminal_y_radius_fraction=y*y/(x*x+y*y) if x*x+y*y else None,
                    last_live_start_turn=last,
                    last_live_start={k:float(t[k][i,last]) for k in ('x','px','y','py','delta','zeta')}))
            row = dict(seed=seed, mode=mode, tracked_turns=report['tracked_turns'],
                survivors=report['surviving_particles'], energy_offset=report['energy_offset'],
                betatron_sigmas=report['betatron_amplitude_sigmas'], losses=losses,
                first_3000_median_ip_size_sigmas={k:float(np.median(a['sigma_'+k][:3000]/norm['sigma_'+k+'_m'])) for k in ('x','y')})
            rows.append(row)
            turns=np.arange(t['state'].shape[1])
            axes[0,col].plot(turns,100*np.sum(t['state']>0,axis=0)/50,label=str(seed))
            for axis, k in zip(axes[1:,col], ('x','y')):
                # Non-overlapping 100-turn medians suppress isolated spikes;
                # these are moments of the surviving population, not emittances.
                starts=np.arange(0,len(a['turns']),100)
                axis.plot(starts+50,[np.median(a['sigma_'+k][i:i+100])/norm['sigma_'+k+'_m'] for i in starts])
        axes[0,col].set_title(mode.replace('_',' '))
        axes[0,col].set_ylim(0,103)
        axes[0,col].legend()
        axes[2,col].set_xlabel('Turn')
        for axis in axes[:,col]: axis.grid(alpha=.25)
    for ax,label in zip(axes[:,0],('Survival [%]','IP RMS x [nominal betatron σ]','IP RMS y [nominal betatron σ]')):ax.set_ylabel(label)
    fig.suptitle('Same bunch draws and radiation seeds; BB + quantum SR/BS\nIP sizes: 100-turn medians of instantaneous RMS; surviving particles only')
    for ext in ('png','pdf'):fig.savefig(OUT/f'tracking_comparison.{ext}',dpi=160)
    plt.close(fig)
    save_json(OUT/'tracking_analysis.json',rows)
    # Individual trajectories: normalize coordinates at each launch by its
    # own initial rms. Absolute mm avoids interpreting coupled motion as actions.
    fig,axes=plt.subplots(3,3,figsize=(15,10),layout='constrained')
    cases=((132601,'hybrid'),(132601,'off_momentum'),(132602,'betatron'))
    for col,(seed,mode) in enumerate(cases):
        p=ROOT/f'experiments/transmission_{seed}_{mode}_n050/bb_on'
        with np.load(p/'tracking.npz') as d: t={k:d[k].copy() for k in d.files}
        s=json.loads((p/'summary.json').read_text())
        co=dict(zip(COORDINATES,s['synchronous_orbit']))
        for i in range(50):
            live=t['state'][i]>0
            lost=t['state'][i,-1]<=0
            for row,key in enumerate(('x','y','delta')):
                scale=100 if key=='delta' else 1e3
                axes[row,col].plot(np.flatnonzero(live),scale*(t[key][i,live]-co[key]),
                    color='#d55e00' if lost else '#0072b2',alpha=.5 if lost else .12,lw=.7)
        axes[0,col].set_title(f'{seed}: {mode}\nOrange: lost; blue: surviving at stop')
        for ax in axes[:,col]: ax.grid(alpha=.2)
        axes[2,col].set_xlabel('Turn at injection point')
    for ax,label in zip(axes[:,0],('x − synchronous orbit [mm]','y − synchronous orbit [mm]','δ − synchronous momentum [%]')):ax.set_ylabel(label)
    for ext in ('png','pdf'):fig.savefig(OUT/f'particle_motion.{ext}',dpi=160)
    plt.close(fig)


def scan_optics(paths=None, plot_name='off_momentum_optics', offsets=OFFSETS):
    paths=paths or {'nominal':NOMINAL,**{str(s):ROOT/f'experiments/commissioning_{s}/final_machine.json.gz' for s in SEEDS}}
    results={}
    for label,path in paths.items():
        destination=OUT/f'optics_{label}.json'
        if destination.exists():
            results[label]=json.loads(destination.read_text());continue
        print('Loading',label,flush=True)
        line,sync=prepare_radiating_line(path,start='septum.p')
        names=np.array(sync.name)
        mask=np.array([n.startswith('bpm') or n in ('ipa','ipd','ipg','ipj','septum.p','inj_kick1.1.p') for n in names])
        selected=names[mask]
        ip=np.array([list(selected).index(n) for n in ('ipa','ipd','ipg','ipj')])
        records=[]; arrays={}; cache={0.:sync}
        sequence=[0.]+list(offsets[offsets<0][::-1])+list(offsets[offsets>0])
        for offset in sequence:
            nearest=min(cache,key=lambda d:abs(d-offset))
            try:
                tw=line.twiss(method='5d',delta0=float(sync.delta[0])+offset,
                    co_guess=cache[nearest].particle_on_co,radiation_method='full',chrom=False,
                    coupling_edw_teng=True,steps_R_matrix=STEPS_R_MATRIX)
                cache[offset]=tw
                data={k:np.asarray(tw[k])[mask].copy() for k in ('betx','bety','alfx','alfy','dx','dy','x','y','f1001','f1010')}
                arrays[f'{offset:+.5f}']=data
                np.savez_compressed(OUT/f'optics_{label}_{offset:+.5f}.npz',name=selected,**data)
                row=dict(offset=float(offset),status='ok',qx=float(tw.qx),qy=float(tw.qy),
                    c_minus=float(tw.c_minus),max_ip_f1001=float(max(abs(data['f1001'][ip]))),
                    max_ip_dy_m=float(max(abs(data['dy'][ip]))),
                    rms_dy_m=float(np.sqrt(np.mean(data['dy']**2))),
                    max_ip_bety_m=float(max(data['bety'][ip])))
                print(label,f'{offset:+.4f}',f'Q={tw.qx:.5f}/{tw.qy:.5f}',f'C-={tw.c_minus:.4g}',flush=True)
            except Exception as e:
                row=dict(offset=float(offset),status='failed',error=f'{type(e).__name__}: {e}')
                print(label,offset,row['error'],flush=True)
            records.append(row)
            save_json(OUT/f'optics_{label}_partial.json',records)
        results[label]=sorted(records,key=lambda r:r['offset'])
        save_json(destination,results[label])
    fig,axes=plt.subplots(3,2,figsize=(12,10),layout='constrained')
    for label,rows in results.items():
        rows=[r for r in rows if r['status']=='ok']; x=[100*r['offset'] for r in rows]
        for ax,key,scale in zip(axes.flat,('qx','qy','c_minus','max_ip_f1001','max_ip_dy_m','rms_dy_m'),(1,1,1,1,1e6,1e3)):
            ax.plot(x,[r[key]*scale for r in rows],label=label)
    for ax,title in zip(axes.flat,('Qx','Qy','C−','Maximum IP |f1001|','Maximum IP |Dy| [µm]','RMS Dy at sampled BPMs/IPs [mm]')):
        ax.set(title=title,xlabel='Momentum offset from local synchronous δ [%]');ax.grid(alpha=.25);ax.legend()
    fig.suptitle('Unmodified corrected lattices: 5D mean-radiation optics, NO beam–beam\nSame momentum offsets, local radiation sawtooth retained')
    for ext in ('png','pdf'):fig.savefig(OUT/f'{plot_name}.{ext}',dpi=160)
    plt.close(fig)


def compare_completed_scans():
    """Compare exactly the same sampled locations and momentum offsets."""
    nominal0=np.load(OUT/'optics_nominal_+0.00000.npz',allow_pickle=True)
    names=list(nominal0['name'])
    ips=np.array([names.index(n) for n in ('ipa','ipd','ipg','ipj')])
    strong_sigma=np.sqrt(nominal0['bety'][ips]*2.842828e-12)
    labels=('132504','132601','132602','132601_global','132601_waist')
    derived={}
    for label in labels:
        rows=json.loads((OUT/f'optics_{label}.json').read_text())
        zero=np.load(OUT/f'optics_{label}_+0.00000.npz',allow_pickle=True)
        assert list(zero['name'])==names
        out=[]
        for row in rows:
            if row['status']!='ok':continue
            d=row['offset']
            a=np.load(OUT/f'optics_{label}_{d:+.5f}.npz')
            ref=np.load(OUT/f'optics_nominal_{d:+.5f}.npz')
            y=a['y'][ips]-zero['y'][ips]
            nonlinear=y-d*zero['dy'][ips]
            out.append(dict(row,ip_y_shift_m=y.tolist(),ip_y_shift_strong_sigmas=(y/strong_sigma).tolist(),
                max_nonlinear_ip_y_m=float(max(abs(nonlinear))),
                beta_rms_error_percent={k:float(100*np.sqrt(np.mean((a[k]/ref[k]-1)**2))) for k in ('betx','bety')}))
        derived[label]=out
    save_json(OUT/'optics_comparison.json',derived)
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    for label in ('132504','132601','132602'):
        rows=derived[label];x=[100*r['offset'] for r in rows]
        axes[0,0].plot(x,[max(abs(np.array(r['ip_y_shift_strong_sigmas']))) for r in rows],label=label)
        axes[0,1].plot(x,[1e3*r['rms_dy_m'] for r in rows],label=label)
    for label,title in (('132601_global','Global correction'),('132601_waist','+ IP waist'),('132601','+ IP skew correction')):
        rows=[r for r in derived[label] if abs(r['offset'])<=.00600001];x=[100*r['offset'] for r in rows]
        axes[1,0].plot(x,[1e9*r['max_nonlinear_ip_y_m'] for r in rows],label=title)
        axes[1,1].plot(x,[1e3*r['rms_dy_m'] for r in rows],label=title)
    titles=('All seeds: max vertical IP orbit shift [strong-beam σy]',
            'All seeds: sampled-ring RMS Dy [mm]',
            '132601 stages: nonlinear IP orbit shift [nm]',
            '132601 stages: sampled-ring RMS Dy [mm]')
    for ax,title in zip(axes.flat,titles):
        ax.set(title=title,xlabel='Momentum offset from synchronous δ [%]');ax.grid(alpha=.25);ax.legend()
    fig.suptitle('No-BB mean-radiation optics: source of the off-momentum vertical error\nNonlinear orbit = y(δ) − y(0) − Dy(0) δ; RMS sampled at BPMs/IPs and injection markers')
    for ext in ('png','pdf'):fig.savefig(OUT/f'vertical_dispersion_diagnosis.{ext}',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    analyse_tracking()
    scan_optics()
