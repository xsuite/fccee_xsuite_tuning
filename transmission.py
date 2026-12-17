"""Launch geometry and configuration for independent transmission experiments."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
from scipy.optimize import brentq

from radiation_tools import (COORDINATES, STEPS_R_MATRIX, prepare_radiating_line,
    gaussian_launch_map, replace_horizontal_dispersion, save_json)


@dataclass
class TransmissionSettings:
    machine: Path
    nominal_reference: Path
    output_dir: Path
    scheme: str = 'hybrid'  # off_momentum, betatron, hybrid
    start: str = 'septum.p'
    monitor_ip: str = 'ipa'
    hybrid_betatron_sigmas: float = 3.
    clearance: tuple = (4., 2.5, .0028)  # circulating sigmas, injected sigmas, metres
    injected_dispersion: str = 'zero'  # zero or matched to the off-energy ring
    momentum_sign: int | None = None  # None selects the sign giving positive x separation.
    maximum_momentum_offset: float = .02
    num_particles: int = 50
    turns: int = 6000
    block_turns: int = 50
    plot_every: int = 100
    final_profile_turns: int = 500
    threads: int = 4
    aperture_radius: float = .025
    beam_beam: bool = True
    beamstrahlung: str = 'quantum'
    errors: bool = True
    resume: bool = False
    validate_checkpoint_resume: bool = True
    label: str = 'Corrected lattice'
    bunch: dict = field(default_factory=lambda: dict(gemitt_x=.12e-9, gemitt_y=10e-12,
        sigma_delta=.00038, sigma_zeta=.00243, bunch_seed=1131977, radiation_seed=1141977))
    strong: dict = field(default_factory=lambda: dict(population=1.069006e11,
        gemitt_x=1.162497e-9, gemitt_y=2.842828e-12,
        sigma_delta=.0011731206690887767, sigma_zeta=.007583838745409716,
        population_scale=.5))

    def validate(self):
        if self.scheme not in ('off_momentum','hybrid','betatron'):
            raise ValueError('SCHEME must be off_momentum, hybrid or betatron')
        if self.injected_dispersion not in ('zero','matched'):
            raise ValueError('INJECTED_DISPERSION must be zero or matched')
        if self.momentum_sign not in (None,-1,1):
            raise ValueError('MOMENTUM_SIGN must be None, -1 or +1')
        if self.monitor_ip not in ('ipa','ipd','ipg','ipj'):
            raise ValueError('Select one of the four physical IP markers')
        if self.turns <= 0 or self.block_turns <= 0 or self.turns % self.block_turns:
            raise ValueError('Turns must be a positive multiple of BLOCK_TURNS')
        if self.plot_every <= 0 or self.plot_every % self.block_turns:
            raise ValueError('PLOT_EVERY must be a multiple of BLOCK_TURNS')
        if not 0 <= self.final_profile_turns <= self.turns:
            raise ValueError('Final profile window must fit within the run')
        if self.num_particles < 2 or self.threads < 1:
            raise ValueError('Need at least two particles and one tracking thread')
        values=[*self.clearance,self.aperture_radius,self.maximum_momentum_offset]
        if len(self.clearance)!=3 or not np.all(np.isfinite(values)) or min(values)<=0:
            raise ValueError('Clearance, aperture and maximum offset must be finite and positive')
        if not np.isfinite(self.hybrid_betatron_sigmas) or self.hybrid_betatron_sigmas<0:
            raise ValueError('Hybrid betatron amplitude must be finite and nonnegative')
        if self.beamstrahlung not in ('off','quantum'):
            raise ValueError('BEAMSTRAHLUNG must be off or quantum')
        if self.beamstrahlung=='quantum' and (not self.beam_beam or self.strong['population']<=0):
            raise ValueError('Quantum beamstrahlung requires a nonzero beam-beam population')
        for name in ['population','gemitt_x','gemitt_y','sigma_delta','sigma_zeta']:
            value=self.strong[name]
            if not np.isfinite(value) or value<0 or (name!='population' and value==0):
                raise ValueError(f'Invalid strong bunch {name}')
        for name in ['gemitt_x','gemitt_y','sigma_delta','sigma_zeta']:
            value=self.bunch[name]
            if not np.isfinite(value) or value<0:
                raise ValueError(f'Invalid injected bunch {name}')
        for path in [self.machine,self.nominal_reference]:
            if not Path(path).is_file():raise FileNotFoundError(path)


def serializable(settings):
    data=asdict(settings)
    for k in ['machine','nominal_reference','output_dir']:data[k]=str(Path(data[k]).resolve())
    # Match the representation read back from configuration.json on resume
    # (in particular, clearance tuples become JSON arrays).
    return json.loads(json.dumps(data))


def solve_launch(settings):
    """Solve full-beam clearance before inserting BB lenses; retain the sawtooth."""
    line,sync=prepare_radiating_line(settings.machine,start=settings.start)
    kw=dict(method='6d',radiation_method='full',radiation_analysis=True,chrom=False,steps_R_matrix=STEPS_R_MATRIX)
    sync=line.twiss(co_guess=sync.particle_on_co,**kw)
    nominal,nt=prepare_radiating_line(settings.nominal_reference,'Clean launch reference',start=settings.start)
    nt=nominal.twiss(co_guess=nt.particle_on_co,**kw)
    sigma_beta=float(np.sqrt(nt.betx[0]*nt.eq_gemitt_x))
    stored=float(np.hypot(np.sqrt(sync.betx[0]*sync.eq_gemitt_x),sync.dx[0]*settings.strong['sigma_delta']))
    base_map=gaussian_launch_map(nominal,nt,settings.bunch)
    ns,ni,gap=settings.clearance
    amplitude=0. if settings.scheme=='off_momentum' else settings.hybrid_betatron_sigmas*sigma_beta
    cache={0.:sync}
    trials=[]

    def evaluate(offset):
        if offset not in cache:
            nearest=min(cache,key=lambda x:abs(x-offset))
            cache[offset]=line.twiss(method='5d',delta0=float(sync.delta[0])+offset,
                co_guess=cache[nearest].particle_on_co,only_orbit=(settings.injected_dispersion=='zero'),
                radiation_method='full',chrom=False,steps_R_matrix=STEPS_R_MATRIX)
        off=cache[offset]
        if settings.injected_dispersion=='zero':
            dispersion=np.zeros(2)
        elif settings.bunch['sigma_delta']:
            dispersion=gaussian_launch_map(line,off,settings.bunch)[:2,5]/settings.bunch['sigma_delta']
        else:
            dispersion=np.array([off.dx[0],off.dpx[0]])
        launch=replace_horizontal_dispersion(base_map,dispersion,settings.bunch['sigma_delta'])
        injected=float(np.linalg.norm(launch[0]))
        separation=ns*stored+ni*injected+gap
        error=float(off.x[0]-sync.x[0])+amplitude-separation
        trials.append(dict(offset=offset,residual_m=error))
        print(f'Launch solve: delta={100*offset:+.6f}%, residual={1e3*error:+.6f} mm',flush=True)
        return error,separation,injected,off

    if settings.scheme=='betatron':
        offset=0.
        _,separation,injected,off=evaluate(offset)
        amplitude=separation
    else:
        start_error,*_=evaluate(0.)
        if start_error>0:
            raise ValueError('Hybrid betatron amplitude already exceeds the required separation')
        sign=settings.momentum_sign or (1 if sync.dx[0]>0 else -1)
        previous=0.
        for magnitude in np.arange(.0005,settings.maximum_momentum_offset+.00025,.0005):
            edge=float(sign*magnitude)
            if evaluate(edge)[0]>=0:break
            previous=edge
        else:
            raise ValueError('No clearance solution within MAXIMUM_MOMENTUM_OFFSET at this element')
        offset=float(brentq(lambda d:evaluate(d)[0],*sorted([previous,edge]),xtol=1e-11))
        error,separation,injected,off=evaluate(offset)
        if abs(error)>1e-8:raise RuntimeError('Launch clearance solve failed')
    orbit={k:float(off[k][0]) for k in COORDINATES}
    return dict(scheme=settings.scheme,energy_offset=offset,betatron_sigmas=float(amplitude/sigma_beta),
        stored_sigma_x_m=stored,injected_sigma_x_m=injected,sigma_beta_m=sigma_beta,
        separation_m=separation,energy_orbit_m=float(off.x[0]-sync.x[0]),betatron_displacement_m=amplitude,
        gap_m=gap,clearance=list(settings.clearance),start=settings.start,orbit=orbit,
        synchronous_orbit={k:float(sync[k][0]) for k in COORDINATES},trials=trials)


def sketch_launch(geometry, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    stored,injected=np.array([geometry['stored_sigma_x_m'],geometry['injected_sigma_x_m']])*1e3
    separation=geometry['separation_m']*1e3
    ns,ni,gap=geometry['clearance']
    x=np.linspace(-max(6*stored,2),separation+max(6*injected,2),1800)
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    for mean,sigma,n,color,label in [(0,stored,ns,'#277da8','Circulating'),(separation,injected,ni,'#e88a24','Injected')]:
        y=np.exp(-.5*((x-mean)/sigma)**2)
        ax.plot(x,y,color=color);ax.fill_between(x,0,y,color=color,alpha=.2)
        ax.axvspan(mean-n*sigma,mean+n*sigma,color=color,alpha=.1)
        ax.axvline(mean,color=color,ls=':')
        ax.text(mean,1.08,f'{label}: sigma_x={sigma:.3f} mm\n{n:g} sigma envelope',ha='center',color=color)
    left,right=ns*stored,separation-ni*injected
    ax.annotate('',(left,.12),(right,.12),arrowprops=dict(arrowstyle='<->',color='#168367'))
    ax.text((left+right)/2,.2,f'Gap {right-left:.3f} mm',ha='center',color='#168367')
    ax.set(xlabel='Horizontal position relative to the stored orbit [mm]',ylim=(0,1.45),yticks=[],
        title=f'{geometry["scheme"]} at {geometry["start"]}: {100*geometry["energy_offset"]:+.4f}% + {geometry["betatron_sigmas"]:.3f} betatron sigma\nCentre separation {separation:.3f} mm')
    ax.xaxis.set_major_locator(MultipleLocator(1));ax.grid(axis='x',alpha=.2)
    fig.supxlabel('Full RMS sizes. Circulating spread includes prescribed SR + BS. Gaussian bunches are not truncated; septum interception is not simulated.',fontsize=9)
    for ext in ['png','pdf']:fig.savefig(Path(output)/f'launch_sketch.{ext}',dpi=160)
    plt.close(fig)


def run_transmission(settings):
    settings.validate()
    output=Path(settings.output_dir)
    configuration=serializable(settings)
    fingerprints={name:hashlib.sha256(Path(getattr(settings,name)).read_bytes()).hexdigest()
                  for name in ['machine','nominal_reference']}
    if settings.resume:
        previous=json.loads((output/'configuration.json').read_text())
        # Only extend time / change rendering cadence; preserve physics and RNG.
        ignored={'turns','resume','plot_every','validate_checkpoint_resume'}
        if {k:v for k,v in previous['settings'].items() if k not in ignored} != {k:v for k,v in configuration.items() if k not in ignored}:
            raise ValueError('Cannot change launch/physics settings when resuming')
        if previous['input_sha256']!=fingerprints:raise ValueError('Input lattice changed since checkpoint')
        geometry=json.loads((output/'launch_geometry.json').read_text())
    else:
        if output.exists():raise FileExistsError(f'Choose a new OUTPUT_DIR: {output}')
        output.mkdir(parents=True)
        save_json(output/'configuration.json',dict(settings=configuration,input_sha256=fingerprints))
        geometry=solve_launch(settings)
        save_json(output/'launch_geometry.json',geometry)
        sketch_launch(geometry,output)
    args=SimpleNamespace(**asdict(settings),clearance_envelopes=settings.clearance,
        energy_offset=geometry['energy_offset'],betatron_sigmas=geometry['betatron_sigmas'],offenergy_orbit_guess=None)
    for k in ['machine','nominal_reference','output_dir']:setattr(args,k,Path(getattr(args,k)))
    if settings.scheme=='off_momentum' and settings.injected_dispersion=='zero':
        args.offenergy_orbit_guess=output/'offenergy_orbit.json'
        save_json(args.offenergy_orbit_guess,geometry['orbit'])
    from transmission_tracking import track
    return track(args)
