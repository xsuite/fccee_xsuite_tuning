"""Compare the corrected aperture-parity recipe with the previous experiments."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'b4_off_repeat'
variants={}
for key, folder in [('fixed_signs',OUT/'momentum_scan_unwrapped'),
                    ('old_signs_b4_on',OLD/'momentum_scan_b4_on'),
                    ('old_signs_b4_off',OLD/'momentum_scan_b4_off')]:
    with np.load(folder/'momentum_scan.npz',allow_pickle=False) as data:
        variants[key]={n:data[n].copy() for n in ('delta','tunes','clean_tunes','errors')}
    variants[key]['summary']=json.loads((folder/'summary.json').read_text())
fixed=variants['fixed_signs']
fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharex=True,layout='constrained')
for j,(ax,plane) in enumerate(zip(axes,'xy')):
    for key,color,label in [('old_signs_b4_on','C0','Previous signs, b4 on'),
                            ('old_signs_b4_off','0.5','Previous signs, b4 off'),
                            ('fixed_signs','C2','Fixed signs, b4 on')]:
        data=variants[key]
        np.testing.assert_array_equal(data['delta'],fixed['delta'])
        np.testing.assert_allclose(data['clean_tunes'],fixed['clean_tunes'],atol=1e-8,rtol=0,equal_nan=True)
        ax.plot(100*data['delta'],data['tunes'][:,j],'o-',color=color,ms=4,label=label)
        for delta,error in zip(data['delta'],data['errors']):
            if error: ax.axvline(100*delta,color=color,alpha=.2)
    ax.plot(100*fixed['delta'],fixed['clean_tunes'][:,j],'--',color='C1',label='Clean')
    ax.set(xlabel=r'$\Delta\delta$ at start [%]',ylabel=f'Q{plane}',xlim=(-1,1))
    ax.ticklabel_format(axis='y',useOffset=False)
    ax.grid(alpha=.3)
    ax.legend(fontsize=9)
fig.suptitle('Tunes versus momentum after commissioning and beta squeeze\nSame random draws; corrected systematic signs; continuous tune branches; 4D, no radiation')
for suffix in ('png','pdf'): fig.savefig(OUT/f'tunes_vs_delta_comparison.{suffix}',dpi=180)
plt.close(fig)

summary=json.loads((OUT/'da_ma_300_turns/summary.json').read_text())
result=dict(second_order_convention='Q double-prime / 2',
    second_order_chromaticity={k:v['summary']['on_momentum']['second_order_chromaticity'] for k,v in variants.items()},
    failed_scan_points={k:v['summary']['failed_points'] for k,v in variants.items()},
    max_abs_tune_departure_from_clean={k:np.nanmax(np.abs(v['tunes']-v['clean_tunes']),axis=0).tolist() for k,v in variants.items()},
    da={},ma={},settings=summary.get('settings',{}))
for machine in ('clean','corrected'):
    folder=OUT/'da_ma_300_turns'
    with np.load(folder/f'{machine}_None_da.npz') as data:
        result['da'][machine]=dict(survivors=int(data['survived'].sum()),launches=len(data['survived']))
    with np.load(folder/f'{machine}_None_ma.npz') as data:
        survived=data['survived'].reshape(11,13,4)
        amplitudes=np.linspace(-20.,20.,11)
        delta=np.linspace(-1.2,1.2,13)
        intervals={}
        for amp in np.arange(0,21,4):
            indices=np.flatnonzero(np.abs(amplitudes)==amp)
            valid=survived[indices].all(axis=(0,2))
            lo=hi=6
            if not valid[6]:
                intervals[str(amp)]=None
                continue
            while lo>0 and valid[lo-1]: lo-=1
            while hi<12 and valid[hi+1]: hi+=1
            intervals[str(amp)]=[float(delta[lo]),float(delta[hi])]
        result['ma'][machine]=dict(survivors=int(survived.sum()),launches=survived.size,
            sampled_contiguous_delta_percent_all_phases_both_signs=intervals)
(OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
