"""Launch geometry and configuration for independent transmission experiments."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import hashlib

import numpy as np
import xtrack as xt
from scipy.optimize import brentq

from fccee_tuning.machine.machine_preparation import prepare_radiating_line
from fccee_tuning.machine.optics import STEPS_R_MATRIX
from fccee_tuning.progress_log import save_json


COORDINATES = ('x', 'px', 'y', 'py', 'zeta', 'delta')
MAX_CONTINUATION_STEP = 5e-4
MIN_CONTINUATION_STEP = 1e-6


@dataclass
class TransmissionSettings:
    machine: Path
    nominal_reference: Path
    output_dir: Path
    start: str = 'septum.p'
    monitor_ip: str = 'ipa'
    hybrid_betatron_sigmas: float = 3.
    clearance: tuple = (4., 2.5, .0028)  # circulating sigmas, injected sigmas, metres
    maximum_momentum_offset: float = .02
    num_particles: int = 50
    turns: int = 6000
    block_turns: int = 50
    plot_every: int = 100
    final_profile_turns: int = 500
    threads: int = 4
    aperture_radius: float = .025
    label: str = 'Corrected lattice'
    bunch: dict = field(default_factory=lambda: dict(gemitt_x=.12e-9, gemitt_y=10e-12,
        sigma_delta=.00038, sigma_zeta=.00243, bunch_seed=1131977, radiation_seed=1141977))
    strong: dict = field(default_factory=lambda: dict(population=1.069006e11,
        gemitt_x=1.162497e-9, gemitt_y=2.842828e-12,
        sigma_delta=.0011731206690887767, sigma_zeta=.007583838745409716,
        population_scale=.5))

    def validate(self):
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
        if self.strong['population'] <= 0:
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
    for key in ('machine', 'nominal_reference', 'output_dir'):
        data[key] = str(Path(data[key]).resolve())
    return data


def injection_optics(line, synchronous_twiss, offset):
    """Continue the radiating orbit to the requested momentum without retuning RF.

    5D optics closes x, px, y, py and delta, allowing zeta to slip per turn.
    It is a launch reference, not a stationary off-energy 6D bunch.
    """
    current = float(synchronous_twiss.delta[0])
    target = current + offset
    twiss = synchronous_twiss
    reached = [current]
    step = min(MAX_CONTINUATION_STEP, abs(offset))
    while abs(target - current) > 1e-14:
        trial = current + np.sign(target - current) * step
        try:
            candidate_twiss = line.twiss(method='5d', delta0=trial,
                co_guess=twiss.particle_on_co, radiation_method='full', chrom=False,
                steps_R_matrix=STEPS_R_MATRIX)
            if not np.all(np.isfinite([candidate_twiss.qx, candidate_twiss.qy, candidate_twiss.qs])):
                raise ValueError('Nonfinite off-energy tunes')
            np.testing.assert_allclose(candidate_twiss.delta[0], trial, atol=1e-10, rtol=0)
        except (ValueError, RuntimeError, xt.twiss.ClosedOrbitSearchError) as err:
            step /= 2
            if step < MIN_CONTINUATION_STEP:
                raise RuntimeError(f'Injection optics failed: target delta={target:+.8f}, '
                                   f'last reached {current:+.8f}') from err
            continue
        twiss, current = candidate_twiss, trial
        reached.append(current)
        print(f'Injection optics: delta={current:+.6f}, '
              f'Qx={twiss.qx:.6f}, Qy={twiss.qy:.6f}', flush=True)
        step = min(MAX_CONTINUATION_STEP, 2 * step, abs(target - current))
    return twiss, np.asarray(reached)


def gaussian_launch_map(line,twiss,settings):
    """Physical response to the six independent unit Gaussian draws."""
    basis=np.concatenate([np.eye(6),-np.eye(6)],axis=1)
    p=line.build_particles(particle_on_co=twiss.particle_on_co,W_matrix=twiss.W_matrix[0],
        gemitt_x=settings['gemitt_x'],gemitt_y=settings['gemitt_y'],
        **dict(zip(('x_norm','px_norm','y_norm','py_norm'),basis[:4])),
        zeta=float(twiss.zeta[0])+settings['sigma_zeta']*basis[4],
        delta=float(twiss.delta[0])+settings['sigma_delta']*basis[5])
    coords=np.array([np.asarray(getattr(p,k)) for k in COORDINATES])
    return (coords[:,:6]-coords[:,6:])/2


def replace_horizontal_dispersion(reference_map,dispersion,sigma_delta):
    result=np.array(reference_map,copy=True)
    result[:2,5]=np.asarray(dispersion)*sigma_delta
    return result


def solve_launch(settings):
    """Solve full-beam clearance before inserting BB lenses; retain the sawtooth."""
    line,synchronous_twiss=prepare_radiating_line(settings.machine,start=settings.start)
    kw=dict(method='6d',radiation_method='full',radiation_analysis=True,chrom=False,steps_R_matrix=STEPS_R_MATRIX)
    synchronous_twiss=line.twiss(co_guess=synchronous_twiss.particle_on_co,**kw)
    nominal,nt=prepare_radiating_line(settings.nominal_reference,start=settings.start)
    nt=nominal.twiss(co_guess=nt.particle_on_co,**kw)
    sigma_beta=float(np.sqrt(nt.betx[0]*nt.eq_gemitt_x))
    stored=float(np.hypot(np.sqrt(synchronous_twiss.betx[0]*synchronous_twiss.eq_gemitt_x),synchronous_twiss.dx[0]*settings.strong['sigma_delta']))
    base_map=gaussian_launch_map(nominal,nt,settings.bunch)
    launch=replace_horizontal_dispersion(base_map,np.zeros(2),settings.bunch['sigma_delta'])
    injected=float(np.linalg.norm(launch[0]))
    ns,ni,gap=settings.clearance
    separation=ns*stored+ni*injected+gap
    amplitude=settings.hybrid_betatron_sigmas*sigma_beta
    cache={0.:synchronous_twiss}
    trials=[]

    def evaluate(offset):
        if offset not in cache:
            nearest=min(cache,key=lambda x:abs(x-offset))
            cache[offset]=line.twiss(method='5d',delta0=float(synchronous_twiss.delta[0])+offset,
                co_guess=cache[nearest].particle_on_co,only_orbit=True,
                radiation_method='full',chrom=False,steps_R_matrix=STEPS_R_MATRIX)
        off_momentum_twiss=cache[offset]
        error=float(off_momentum_twiss.x[0]-synchronous_twiss.x[0])+amplitude-separation
        trials.append(dict(offset=offset,residual_m=error))
        print(f'Launch solve: delta={100*offset:+.6f}%, residual={1e3*error:+.6f} mm',flush=True)
        return error

    if evaluate(0.)>0:
        raise ValueError('Hybrid betatron amplitude already exceeds the required separation')
    sign=1 if synchronous_twiss.dx[0]>0 else -1
    previous=0.
    for magnitude in np.arange(.0005,settings.maximum_momentum_offset+.00025,.0005):
        edge=float(sign*magnitude)
        if evaluate(edge)>=0:break
        previous=edge
    else:
        raise ValueError('No clearance solution within MAXIMUM_MOMENTUM_OFFSET at this element')
    offset=float(brentq(evaluate,*sorted([previous,edge]),xtol=1e-11))
    error=evaluate(offset)
    off_momentum_twiss=cache[offset]
    if abs(error)>1e-8:raise RuntimeError('Launch clearance solve failed')
    orbit={k:float(off_momentum_twiss[k][0]) for k in COORDINATES}
    return dict(scheme="hybrid",energy_offset=offset,betatron_sigmas=float(amplitude/sigma_beta),
        stored_sigma_x_m=stored,injected_sigma_x_m=injected,sigma_beta_m=sigma_beta,
        separation_m=separation,energy_orbit_m=float(off_momentum_twiss.x[0]-synchronous_twiss.x[0]),betatron_displacement_m=amplitude,
        gap_m=gap,clearance=list(settings.clearance),start=settings.start,orbit=orbit,
        synchronous_orbit={k:float(synchronous_twiss[k][0]) for k in COORDINATES},trials=trials)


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
    if output.exists():
        raise FileExistsError(f'Choose a new OUTPUT_DIR: {output}')
    output.mkdir(parents=True)
    save_json(output/'configuration.json',dict(settings=configuration,input_sha256=fingerprints))
    geometry=solve_launch(settings)
    save_json(output/'launch_geometry.json',geometry)
    sketch_launch(geometry,output)
    from fccee_tuning.transmission.transmission_tracking import track
    return track(settings, geometry)
