"""Clearance solves, input validation and preservation of the selected launch."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
from fccee_tuning.transmission import transmission as module


def test_ip_average_label():
    from fccee_tuning.transmission.transmission_plots import _ip_average_label

    values = np.arange(101, dtype=float)
    counts = np.ones(101)
    assert _ip_average_label(values, counts, 'mm') == 'Average over last 100 turns · 50.5 mm'
    counts[-1] = 0
    assert _ip_average_label(values, counts, 'mm') == 'Average over last 100 turns · 50 mm'
    assert _ip_average_label(values[:50], counts[:50], 'mm') == 'Average over last 50 turns · 24.5 mm'
    assert _ip_average_label(values, counts * 0, 'mm') == 'Average over last 100 turns · —'


@pytest.mark.parametrize('dispersion',[-1.4,1.4])
def test_hybrid_keeps_full_beam_clearance(monkeypatch,tmp_path,dispersion):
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
    settings=module.TransmissionSettings(machine=tmp_path/'a',nominal_reference=tmp_path/'b',output_dir=tmp_path/'out')
    result=module.solve_launch(settings)
    expected=4*np.hypot(.001,dispersion*settings.strong['sigma_delta'])+2.5*.00036+.0028
    assert result['separation_m']==pytest.approx(expected)
    assert result['energy_orbit_m']+result['betatron_displacement_m']==pytest.approx(expected,abs=1e-10)
    assert result['orbit']['delta']-.0001==pytest.approx(result['energy_offset'])
    assert result['synchronous_orbit']['zeta']==.0002
    assert result['scheme'] == 'hybrid'
    assert result['betatron_sigmas'] == 3
    assert result['energy_offset'] * dispersion > 0


def test_invalid_population_and_profile_window(tmp_path):
    path=tmp_path/'machine.json';path.write_text('{}')
    settings=module.TransmissionSettings(machine=path,nominal_reference=path,output_dir=tmp_path/'output')
    settings.validate()
    population = settings.strong['population']
    settings.strong['population'] = 0
    with pytest.raises(ValueError,match='requires'):
        settings.validate()
    settings.strong['population'] = population
    settings.turns=100;settings.final_profile_turns=500
    with pytest.raises(ValueError,match='window'):settings.validate()


def test_refuses_to_overwrite_output(tmp_path):
    path=tmp_path/'machine.json';path.write_text('{}')
    output=tmp_path/'output';output.mkdir();(output/'result').write_text('keep')
    settings=module.TransmissionSettings(machine=path,nominal_reference=path,output_dir=output)
    with pytest.raises(FileExistsError):module.run_transmission(settings)
    assert (output/'result').read_text()=='keep'


def test_fresh_hybrid_run_passes_saved_launch_to_tracking(tmp_path, monkeypatch):
    from fccee_tuning.transmission import transmission_tracking

    path = tmp_path/'machine.json'
    path.write_text('{}')
    settings = module.TransmissionSettings(machine=path, nominal_reference=path, output_dir=tmp_path/'run')
    geometry = dict(scheme='hybrid', betatron_sigmas=3., energy_offset=-.003)
    monkeypatch.setattr(module, 'solve_launch', lambda settings: geometry)
    monkeypatch.setattr(module, 'sketch_launch', lambda geometry, output: None)

    def track(config, launch):
        assert config is settings
        assert launch == geometry == json.loads((config.output_dir/'launch_geometry.json').read_text())
        saved = json.loads((config.output_dir/'configuration.json').read_text())
        assert saved['settings']['clearance'] == list(config.clearance)
        assert saved['input_sha256']['machine'] == saved['input_sha256']['nominal_reference']
        return 'tracked'

    monkeypatch.setattr(transmission_tracking, 'track', track)
    assert module.run_transmission(settings) == 'tracked'
