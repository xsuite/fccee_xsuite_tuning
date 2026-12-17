"""Clearance solves, input validation and preservation of the selected launch."""
from types import SimpleNamespace
import numpy as np
import pytest
import transmission as module


@pytest.mark.parametrize('scheme',['off_momentum','hybrid','betatron'])
@pytest.mark.parametrize('dispersion',[-1.4,1.4])
def test_schemes_keep_full_beam_clearance(monkeypatch,tmp_path,scheme,dispersion):
    class Table(SimpleNamespace):
        def __getitem__(self,key):return getattr(self,key)
    def twiss(delta=0.):
        return Table(x=np.array([dispersion*delta]),px=np.zeros(1),y=np.zeros(1),py=np.zeros(1),
            zeta=np.array([.0002]),delta=np.array([.0001+delta]),dx=np.array([dispersion]),
            betx=np.array([1000.]),eq_gemitt_x=1e-9,particle_on_co=None)
    sync=twiss()
    def measure(**kw):return twiss(kw['delta0']-.0001) if 'delta0' in kw else twiss()
    line=SimpleNamespace(twiss=measure)
    monkeypatch.setattr(module,'prepare_radiating_line',lambda *a,**k:(line,sync))
    launch=np.diag([.00036,1e-6,1e-6,1e-6,.00243,.00038])
    monkeypatch.setattr(module,'gaussian_launch_map',lambda *a:launch.copy())
    settings=module.TransmissionSettings(machine=tmp_path/'a',nominal_reference=tmp_path/'b',output_dir=tmp_path/'out',scheme=scheme)
    result=module.solve_launch(settings)
    expected=4*np.hypot(.001,dispersion*settings.strong['sigma_delta'])+2.5*.00036+.0028
    assert result['separation_m']==pytest.approx(expected)
    assert result['energy_orbit_m']+result['betatron_displacement_m']==pytest.approx(expected,abs=1e-10)
    assert result['orbit']['delta']-.0001==pytest.approx(result['energy_offset'])
    assert result['synchronous_orbit']['zeta']==.0002
    if scheme=='off_momentum':assert result['betatron_sigmas']==0
    elif scheme=='hybrid':assert result['betatron_sigmas']==3
    else:assert result['energy_offset']==0


def test_invalid_and_no_bb_configurations(tmp_path):
    path=tmp_path/'machine.json';path.write_text('{}')
    settings=module.TransmissionSettings(machine=path,nominal_reference=path,output_dir=tmp_path/'output')
    settings.validate()
    settings.beam_beam=False
    with pytest.raises(ValueError,match='requires'):settings.validate()
    settings.beamstrahlung='off';settings.validate()
    settings.turns=100;settings.final_profile_turns=500
    with pytest.raises(ValueError,match='window'):settings.validate()


def test_refuses_to_overwrite_output(tmp_path):
    path=tmp_path/'machine.json';path.write_text('{}')
    output=tmp_path/'output';output.mkdir();(output/'result').write_text('keep')
    settings=module.TransmissionSettings(machine=path,nominal_reference=path,output_dir=output)
    with pytest.raises(FileExistsError):module.run_transmission(settings)
    assert (output/'result').read_text()=='keep'


def test_resume_accepts_json_roundtrip_but_rejects_changed_clearance(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    from types import SimpleNamespace
    path=tmp_path/'machine.json';path.write_text('{}')
    output=tmp_path/'output';output.mkdir()
    settings=module.TransmissionSettings(machine=path,nominal_reference=path,output_dir=output)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    (output/'configuration.json').write_text(json.dumps(dict(
        settings=module.serializable(settings),
        input_sha256=dict(machine=digest,nominal_reference=digest))))
    (output/'launch_geometry.json').write_text(json.dumps(dict(energy_offset=-.003,betatron_sigmas=3.)))
    monkeypatch.setitem(sys.modules,'transmission_tracking',SimpleNamespace(track=lambda args:args))
    settings.resume=True;settings.turns=9000
    resumed=module.run_transmission(settings)
    assert resumed.turns==9000 and resumed.resume
    settings.clearance=(5.,2.5,.0028)
    with pytest.raises(ValueError,match='Cannot change launch/physics'):
        module.run_transmission(settings)
