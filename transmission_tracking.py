"""Tracking engine for the constants-configured transmission script.

Four distinct physical IPs, local synchronous-orbit centering, quantum SR/BS,
reproducible Gaussian particles, verified RNG checkpoints and live IP moments.
"""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import numpy as np
import xobjects as xo
import xtrack as xt
import xfields as xf
from matplotlib.backends.backend_pdf import PdfPages
from radiation_tools import (COORDINATES, STEPS_R_MATRIX, prepare_radiating_line,
    injection_optics, gaussian_launch_map, replace_horizontal_dispersion,
    snapshot, save_json, beam_sample)
from tracking_aperture import install_start_aperture
from transmission_plots import plot_ip_stats, plot_profile


def track(args):
    OUT = args.output_dir.resolve()
    if args.resume:
        previous = json.loads((OUT / ('bb_on' if args.beam_beam else 'bb_off') / 'summary.json').read_text())
        assert previous.get('bb_layout_version') == 2, 'Cannot resume legacy runs with duplicated collision points'
        assert previous.get('start') == args.start
        assert previous.get('beamstrahlung', False) == (args.beamstrahlung == 'quantum')
        assert previous['energy_offset'] == args.energy_offset
        assert previous['requested_betatron_sigmas'] == args.betatron_sigmas
        assert previous['match_injected_dispersion'] == (args.injected_dispersion == 'matched')
        assert previous.get('original_113_launch', False) == False
        assert previous.get('injected_horizontal_beta_scale', 1.0) == 1.0
        assert previous['tracked_turns'] < args.turns
        if args.final_profile_turns:
            assert previous['tracked_turns'] <= args.turns - args.final_profile_turns, 'Cannot recover a profile window already partly tracked'
            assert 'final_profile' in previous, 'Keep the same monitor layout across batches'
        else:
            assert 'final_profile' not in previous, 'Keep the same monitor layout across batches'
    OUT.mkdir(parents=True, exist_ok=True)
    TURNS = args.turns
    BLOCK = args.block_turns
    N = args.num_particles
    THREADS = args.threads
    OFFSET = args.energy_offset
    GAP = None if args.betatron_sigmas is not None or args.clearance_envelopes else 0.003
    started = perf_counter()
    reference = dict(args.bunch, start=args.start)
    coords = COORDINATES
    keys = (*coords, 'particle_id', 'state', 'at_turn', 'at_element')
    save = save_json
    plot_ip = plot_ip_stats
    prepare_line = lambda path, label: prepare_radiating_line(path, label, start=args.start)
    machine = Path(args.machine).resolve()
    nominal_reference = Path(args.nominal_reference).resolve()
    machine_label = args.label
    parameters = dict(args.strong)
    parameters.update(description='Prescribed frozen strong bunch; tracked quantum SR and optional beamstrahlung.', beamstrahlung_model=args.beamstrahlung)
    report = dict(status='preparing', input=str(machine), input_sha256=hashlib.sha256(machine.read_bytes()).hexdigest(), errors=args.errors, correction_trims_loaded=args.errors, num_particles=N, num_turns=TURNS, energy_offset=OFFSET, start=args.start, bb_layout_version=2, radiation='quantum', beamstrahlung=args.beamstrahlung == 'quantum', beamstrahlung_model=args.beamstrahlung, bhabha=False, aperture_radius=args.aperture_radius, bunch_seed=reference['bunch_seed'], radiation_seed=reference['radiation_seed'], strong_beam=parameters, requested_betatron_sigmas=args.betatron_sigmas, original_113_launch=False, nominal_reference=str(nominal_reference), strong_beam_centering='Tracked machine synchronous 6D closed orbit at each IP, including local slopes and momentum')
    if args.resume:
        assert previous['input_sha256'] == report['input_sha256']
        assert previous.get('nominal_reference') == report['nominal_reference']
        assert previous['circulating_spread_model'] == 'sr-plus-bs'
        for key in ['population', 'sigma_delta', 'sigma_zeta', 'gemitt_x', 'gemitt_y']:
            assert previous['strong_beam'][key] == parameters[key], key
    save(OUT / 'summary.json', report)
    try:
        print(f'Preparing {machine_label}: {machine}', flush=True)
        line, sync = prepare_line(machine, machine_label)
        report['rf_voltage_MV'] = float(line['rf_v_600.p'])
        assert not any((isinstance(line[name], xf.BeamBeamBiGaussian3D) for name in line.element_names))
        line.discard_tracker()
        install_start_aperture(line, args.aperture_radius, start=reference['start'])
        context = xo.ContextCpu(omp_num_threads=THREADS)
        line.build_tracker(_context=context)
        line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
        line.configure_radiation(model='mean')
        print('Computing synchronous 6D equilibrium and off-energy launch optics.', flush=True)
        sync = line.twiss(method='6d', radiation_method='full', radiation_analysis=True, chrom=False, co_guess=sync.particle_on_co, steps_R_matrix=STEPS_R_MATRIX)
        nominal_sync = None
        if nominal_reference:
            nominal_line, nominal_sync = prepare_line(nominal_reference, 'Clean reference at selected launch')
            nominal_sync = nominal_line.twiss(method='6d', radiation_method='full', radiation_analysis=True, chrom=False, co_guess=nominal_sync.particle_on_co, steps_R_matrix=STEPS_R_MATRIX)
            np.testing.assert_allclose(float(nominal_line['theta_cross.p']), float(line['theta_cross.p']), atol=1e-15, rtol=0)
        if args.offenergy_orbit_guess:
            guess = json.loads(args.offenergy_orbit_guess.read_text())
            particle_guess = sync.particle_on_co.copy()
            for key in coords:
                getattr(particle_guess, key)[:] = guess[key]
            off = line.twiss(method='5d', delta0=float(sync.delta[0]) + OFFSET, co_guess=particle_guess, only_orbit=True, radiation_method='full', chrom=False, steps_R_matrix=STEPS_R_MATRIX)
            np.testing.assert_allclose(off.delta[0], float(sync.delta[0]) + OFFSET, atol=1e-10, rtol=0)
            report.update(offenergy_orbit_only=True, offenergy_optics_available=False, launch_reference_note='Off-energy orbit solved without a normal form; injected ellipse remains nominal on-energy, with zero injected D/Dprime.')
        else:
            off, reached = injection_optics(line, sync, OFFSET, label=machine_label)
        equilibrium = sync.eq_beam_covariance_matrix
        stored_sigma = float(equilibrium.sigma_x[0])
        stored_sigma_sr = stored_sigma
        sigma_beta = float(np.sqrt(sync.betx[0] * sync.eq_gemitt_x))
        machine_sigma_beta = sigma_beta
        stored_sigma = float(np.hypot(sigma_beta, float(sync.dx[0]) * parameters['sigma_delta']))
        report.update(circulating_spread_model='sr-plus-bs', stored_sigma_x_sr_m=stored_sigma_sr, stored_dx_m=float(sync.dx[0]), circulating_sigma_delta_for_clearance=parameters['sigma_delta'], circulating_size_definition='sqrt(beta_x*epsilon_x,SR + Dx^2*sigma_delta,SR+BS^2); fixed transverse emittance')
        draws = np.random.default_rng(reference['bunch_seed']).standard_normal((6, N))
        launch_map = gaussian_launch_map(line, sync, reference)
        if nominal_reference:
            launch_map = gaussian_launch_map(nominal_line, nominal_sync, reference)
            sigma_beta = float(np.sqrt(nominal_sync.betx[0] * nominal_sync.eq_gemitt_x))
        if args.offenergy_orbit_guess:
            ring_dispersion = np.array([None, None], dtype=object)
        else:
            off_map = gaussian_launch_map(line, off, reference)
            ring_dispersion = off_map[:2, 5] / reference['sigma_delta'] if reference['sigma_delta'] else np.array([off.dx[0],off.dpx[0]])
        dispersion = ring_dispersion.copy() if args.injected_dispersion == 'matched' else np.zeros(2)
        launch_map = replace_horizontal_dispersion(launch_map, dispersion, reference['sigma_delta'])
        if args.injected_dispersion == 'zero':
            np.testing.assert_array_equal(launch_map[:2, 5], np.zeros(2))
        injected_sigma = float(np.linalg.norm(launch_map[0]))
        synchronous = np.array([getattr(sync, key)[0] for key in coords])
        orbit = np.array([getattr(off, key)[0] for key in coords])
        if args.clearance_envelopes and args.betatron_sigmas is None:
            ns, ni, gap = args.clearance_envelopes
            separation = ns * stored_sigma + ni * injected_sigma + gap
            A = separation - (orbit[0] - synchronous[0])
            assert A >= 0, 'Requested geometry requires an inward betatron displacement'
            args.betatron_sigmas = A / sigma_beta
            report.update(requested_betatron_sigmas=args.betatron_sigmas, betatron_offset_derived_from_clearance=True)
        elif args.betatron_sigmas is None:
            separation = 5 * (stored_sigma + injected_sigma) + GAP
            A = separation - (orbit[0] - synchronous[0])
        else:
            A = args.betatron_sigmas * sigma_beta
            separation = orbit[0] - synchronous[0] + A
        P = 0.0 if A == 0 else -float(off.alfx[0] / off.betx[0]) * A
        center = orbit.copy()
        center[0] += A
        center[1] += P
        center[4] = synchronous[4]
        center[5] = synchronous[5] + OFFSET
        initial_array = center[:, None] + launch_map @ draws
        initial_array[:2] -= dispersion[:, None] * reference['sigma_delta'] * draws[5].mean()
        initial_array[4] += synchronous[4] - initial_array[4].mean()
        if args.betatron_sigmas is not None:
            covariance_before = np.cov(initial_array, bias=True)
            initial_array += center[:, None] - initial_array.mean(axis=1)[:, None]
            np.testing.assert_allclose(initial_array.mean(axis=1), center, atol=1e-17, rtol=0)
            np.testing.assert_allclose(np.cov(initial_array, bias=True), covariance_before, atol=1e-20, rtol=1e-12)
        initial = dict(zip(coords, initial_array))
        seeds = np.random.default_rng(reference['radiation_seed']).integers(1, 2 ** 32, size=N, dtype=np.uint32)

        def particles(data):
            result = xt.Particles(_context=context, p0c=line.particle_ref.p0c[0], mass0=line.particle_ref.mass0, q0=line.particle_ref.q0, **data)
            result._init_random_number_generator(seeds=seeds[:result._capacity])
            return result
        if GAP is not None:
            np.testing.assert_allclose(center[0] - synchronous[0] - 5 * (stored_sigma + injected_sigma), GAP, atol=1e-16)
        else:
            np.testing.assert_allclose((center[0] - orbit[0]) / sigma_beta, args.betatron_sigmas, atol=1e-14, rtol=0)
            np.testing.assert_allclose(center[1] - orbit[1], P, atol=1e-17, rtol=0)
            np.testing.assert_allclose(center[2:4], orbit[2:4], atol=1e-17, rtol=0)
            np.testing.assert_allclose(center[4], synchronous[4], atol=1e-17, rtol=0)
            np.testing.assert_allclose(center[5] - synchronous[5], OFFSET, atol=1e-17, rtol=0)
        np.testing.assert_allclose(np.mean(initial['zeta']), synchronous[4], atol=1e-17)
        ips = [args.monitor_ip] + [name for name in line.element_names if name in ['ipa', 'ipd', 'ipg', 'ipj'] and name != args.monitor_ip]
        assert len(ips) == 4 and set(ips) == {'ipa', 'ipd', 'ipg', 'ipj'}, ips
        ip_positions = {ip: float(sync.s[list(sync.name).index(ip)]) for ip in ips}
        ip_distances = np.diff(np.r_[sorted(ip_positions.values()), min(ip_positions.values()) + sync.circumference])
        assert np.all(ip_distances > 1000.0), ('Coincident/near-coincident BB locations', ip_positions)
        np.testing.assert_allclose(ip_distances, sync.circumference / 4, rtol=1e-05, atol=0.001)
        print(f'Four distinct collision points: {ip_positions}; cyclic spacings {ip_distances} m', flush=True)
        phi = float(line['theta_cross.p']) / 2
        parameters.update(bb_layout_version=2, collision_positions_m=ip_positions, collision_spacings_m=ip_distances.tolist(), full_crossing_angle_rad=2 * phi, ips=ips, model='frozen weak-strong BeamBeamBiGaussian3D')
        report.update(status='preparing_beambeam', strong_beam=parameters, stored_eq_gemitt_x=float(sync.eq_gemitt_x), stored_eq_gemitt_y=float(sync.eq_gemitt_y), stored_sigma_x_m=stored_sigma, stored_betatron_sigma_x_m=sigma_beta, machine_stored_betatron_sigma_x_m=machine_sigma_beta, betatron_sigma_reference='Nominal ideal lattice' if nominal_reference else 'Tracked machine equilibrium', injection_sigma_x_m=injected_sigma, betatron_amplitude_sigmas=A / sigma_beta, hybrid_betatron_sigmas=A / sigma_beta, betatron_dx_m=float(A), betatron_dpx=float(P), centroid_dx_m=float(separation), design_centroid=center.tolist(), synchronous_orbit=synchronous.tolist(), offenergy_orbit=orbit.tolist(), gaussian_launch_map=launch_map.tolist(), injected_horizontal_dispersion=dispersion.tolist(), match_injected_dispersion=args.injected_dispersion == 'matched', injected_dispersion_mode=args.injected_dispersion, ring_offenergy_horizontal_dispersion=ring_dispersion.tolist(), beta_x_septum=float(sync.betx[0]), tunes_without_bb=[float(sync.qx), float(sync.qy), float(sync.qs)], phase_taper_rad=float(line['rf600.p'].phase_taper))
        report['finite_sample_centering'] = 'All six sample means set to the design centroid' if args.betatron_sigmas is not None else 'Longitudinal position centred; other finite sample means retained'
        if args.clearance_envelopes:
            ns, ni, gap = args.clearance_envelopes
            actual_gap = separation - ns * stored_sigma - ni * injected_sigma
            np.testing.assert_allclose(actual_gap, gap, atol=1e-08, rtol=0)
            report.update(clearance_convention=f'{ns:g} sigma circulating + {ni:g} sigma injected + {gap * 1000.0:g} mm gap; full projected RMS sizes', clearance_envelopes=dict(stored_sigmas=ns, injected_sigmas=ni, requested_gap_m=gap, verified_gap_m=actual_gap))
        save(OUT / 'summary.json', report)
        np.savez_compressed(OUT / 'launch_optics.npz', W=np.full((6, 6), np.nan) if args.offenergy_orbit_guess else off.W_matrix[0], orbit=orbit, synchronous_W=sync.W_matrix[0], synchronous_orbit=synchronous)
        np.savez_compressed(OUT / 'initial.npz', **snapshot(particles(initial)))
        print(f"LAUNCH: beta_x={sync.betx[0]:.6f} m, stored sigma={stored_sigma * 1000.0:.6f} mm, injected sigma={injected_sigma * 1000.0:.6f} mm; A={A / sigma_beta:.6f} sigma ({A * 1000.0:.6f} mm); clearance={report['clearance_convention']}.", flush=True)
        reverse = (nominal_sync if nominal_sync is not None else sync).reverse()
        covariance = reverse.get_beam_covariance(gemitt_x=parameters['gemitt_x'], gemitt_y=parameters['gemitt_y'])
        ip_specs = {}
        for ip in ips:
            index = list(sync.name).index(ip)
            co = particles({key: [float(getattr(sync, key)[index])] for key in coords})
            ip_specs[ip] = dict(index=index, co={key: float(getattr(co, key)[0]) for key in (*coords, 'pzeta')}, sigmas={f'Sigma_{a}{b}': float(covariance[f'Sigma{a}{b}', ip]) for a in range(1, 5) for b in range(a, 5)}, betx=float(sync.betx[index]), bety=float(sync.bety[index]), s_m=float(sync.s[index]))
            print(f'BB centre {ip}: x={co.x[0]:.9g}, y={co.y[0]:.9g}, zeta={co.zeta[0]:.9g}, delta={co.delta[0]:.9g}', flush=True)

        def make_bb(ip, n_slices):
            spec = ip_specs[ip]
            slicer = xf.TempSlicer(n_slices=n_slices, sigma_z=parameters['sigma_zeta'], mode='shatilov')
            bb = xf.BeamBeamBiGaussian3D(_context=context, phi=phi, alpha=0, other_beam_q0=-float(line.particle_ref.q0), min_sigma_diff=1e-28, slices_other_beam_num_particles=parameters['population'] * slicer.bin_weights, slices_other_beam_zeta_center=slicer.bin_centers, slices_other_beam_zeta_bin_width_star_beamstrahlung=slicer.bin_widths_beamstrahlung / np.cos(phi), **{f'slices_other_beam_{key}': value for key, value in spec['sigmas'].items()}, **{f'ref_shift_{key}': spec['co'][key] for key in ['x', 'px', 'y', 'py', 'zeta', 'pzeta']})
            np.testing.assert_allclose(np.sum(bb.slices_other_beam_num_particles), parameters['population'], rtol=1e-12, atol=0)
            return bb
        spec = ip_specs[ips[0]]
        sx = np.sqrt(spec['sigmas']['Sigma_11'])
        sy = np.sqrt(spec['sigmas']['Sigma_33'])
        grid = np.array(np.meshgrid([-5, -1, 0.1, 1, 5], [-5, -1, 0.1, 1, 5], [-0.1, -0.02, 0, 0.02, 0.1], indexing='ij')).reshape(3, -1)
        probe_data = {key: np.full(grid.shape[1], spec['co'][key]) for key in coords}
        probe_data['x'] += sx * grid[0]
        probe_data['y'] += sy * grid[1]
        probe_data['zeta'] += grid[2]

        def kicks(n_slices):
            bb = make_bb(ips[0], n_slices)
            probe = xt.Particles(_context=context, p0c=line.particle_ref.p0c[0], mass0=line.particle_ref.mass0, q0=line.particle_ref.q0, **probe_data)
            before = np.array([np.asarray(getattr(probe, key)).copy() for key in ['px', 'py', 'pzeta']])
            bb.track(probe)
            return np.array([np.asarray(getattr(probe, key)) for key in ['px', 'py', 'pzeta']]) - before
        fine = kicks(501) if parameters['population'] else np.zeros((3, grid.shape[1]))
        coarse = kicks(251) if parameters['population'] else fine.copy()
        error = np.max(np.abs(coarse - fine), axis=1) / np.maximum(np.max(np.abs(fine), axis=1), 1e-20)
        n_slices = 251
        if np.max(error) > 0.005:
            fine2 = kicks(1001)
            error = np.max(np.abs(fine - fine2), axis=1) / np.maximum(np.max(np.abs(fine2), axis=1), 1e-20)
            n_slices = 501
        assert np.max(error) < 0.005, ('Beam-beam slice convergence', error)
        validation = dict(n_slices=n_slices, max_kick_error_normalized_to_peak=error.tolist(), tolerance=0.005, slice_convergence_applicable=parameters['population'] > 0, bb_layout_version=2, distinct_collision_points=ip_positions, cyclic_collision_distances_m=ip_distances.tolist(), launch_start=args.start, launch_angle_verified=True)
        print(f'BB slice convergence: {n_slices} slices, relative peak-kick errors {error}', flush=True)
        line.configure_radiation(model='quantum')
        control = particles(initial)
        line.track(control, num_turns=1)
        expected_first = snapshot(control)
        line.track(control, num_turns=24)
        expected = snapshot(control)
        line.discard_tracker()
        bb_names = []
        original_names = list(line.element_names)
        for ip in ips:
            name = 'injection_bb_' + ip
            bb = make_bb(ip, n_slices)
            spec = ip_specs[ip]
            test = xt.Particles(_context=context, p0c=line.particle_ref.p0c[0], mass0=line.particle_ref.mass0, q0=line.particle_ref.q0, **{key: spec['co'][key] for key in coords})
            bb.track(test)
            for key in ['x', 'px', 'y', 'py', 'zeta', 'pzeta']:
                setattr(bb, 'post_subtract_' + key, float(getattr(test, key)[0]) - spec['co'][key])
            check = xt.Particles(_context=context, p0c=line.particle_ref.p0c[0], mass0=line.particle_ref.mass0, q0=line.particle_ref.q0, **{key: spec['co'][key] for key in coords})
            bb.track(check)
            for key in coords:
                np.testing.assert_allclose(getattr(check, key)[0], spec['co'][key], atol=1e-14, rtol=0)
            bb.scale_strength = 0.0
            line.insert_element(name=name, element=bb, index=line.element_names.index(ip))
            bb_names.append(name)
        stats_names = ['num_particles', *[f'{stat}_{key}' for key in coords for stat in ['mean', 'sigma']], 'gemitt_x', 'gemitt_y']
        monitor = xt.BeamStatsMonitor(_context=context, start_at_turn=0, stop_at_turn=TURNS, stats=stats_names)
        monitor_name = 'injection_ip_beam_stats'
        line.insert_element(name=monitor_name, element=monitor, index=line.element_names.index(bb_names[0]))
        added_monitors = [monitor_name]
        profile_monitor = None
        if args.final_profile_turns:
            profile_start = TURNS - args.final_profile_turns
            profile_monitor = xt.ParticlesMonitor(_context=context, start_at_turn=profile_start, stop_at_turn=TURNS, num_particles=N)
            profile_name = 'injection_ip_final_profile'
            line.insert_element(name=profile_name, element=profile_monitor, index=line.element_names.index(bb_names[0]))
            added_monitors.append(profile_name)
            report['final_profile'] = dict(element=ips[0], start_at_turn=profile_start, stop_at_turn=TURNS, location='Immediately before first IP beam-beam lens', averaging='Equal weight per turn; particles reaching the IP; fixed local synchronous closed-orbit reference')
        assert [name for name in line.element_names if name not in [*bb_names, *added_monitors]] == original_names
        line.build_tracker(_context=context)
        line.tracker.track_flags.XS_FLAG_KILL_CAVITY_KICK = False
        installed = line.get_table()
        installed_positions = {ip: float(installed['s', 'injection_bb_' + ip]) for ip in ips}
        for ip in ips:
            np.testing.assert_allclose(installed_positions[ip], ip_positions[ip], atol=1e-06, rtol=0)
        assert len(set((round(value, 6) for value in installed_positions.values()))) == 4
        validation['installed_lens_positions_m'] = installed_positions
        line.configure_radiation(model='quantum', model_beamstrahlung=None, model_bhabha=None)

        def set_bb(enabled):
            for name in bb_names:
                line[name].scale_strength = float(enabled)
        control = particles(initial)
        line.track(control, num_turns=1)
        actual_first = snapshot(control)
        line.track(control, num_turns=24)
        actual = snapshot(control)
        np.savez_compressed(OUT / 'inactive_lens_replay.npz', **{f'{label}_{key}': value for label, data in [('expected_first', expected_first), ('actual_first', actual_first), ('expected', expected), ('actual', actual)] for key, value in data.items()})
        for key in coords:
            np.testing.assert_allclose(actual_first[key], expected_first[key], atol=2e-11, rtol=1e-08)
        for key in ['state', 'at_turn']:
            np.testing.assert_array_equal(actual_first[key], expected_first[key])
            np.testing.assert_array_equal(actual[key], expected[key])
        alive = actual['state'] > 0
        for key in coords:
            np.testing.assert_allclose(actual[key][alive], expected[key][alive], atol=2e-11, rtol=1e-08)
        validation.update(inactive_lenses_reproduce_first_turn=True, inactive_lenses_reproduce_25_turn_survivors_and_loss_turns=True, inactive_lens_replay_survivors=int(alive.sum()), inactive_lens_replay_note='All first-turn coordinates, final loss states/turns, and 25-turn surviving coordinates checked. Coordinates of already lost particles excluded from the final coordinate comparison.', deterministic_bb_preserves_synchronous_particle=True)
        if args.beamstrahlung == 'quantum':
            line.configure_radiation(model='quantum', model_beamstrahlung='quantum', model_bhabha=None)
            set_bb(True)
            flags = {name: int(line[name].flag_beamstrahlung) for name in bb_names}
            assert len(flags) == 4 and all((flag == 2 for flag in flags.values()))
            assert all((np.all(np.asarray(line[name].slices_other_beam_zeta_bin_width_star_beamstrahlung) > 0) for name in bb_names))
            photon_record = line.start_internal_logging_for_elements_of_type(xf.BeamBeamBiGaussian3D, capacity={'beamstrahlungtable': 100000, 'bhabhatable': 0, 'lumitable': 0})
            bs_probe = particles(initial)
            line.track(bs_probe, num_turns=5)
            line.stop_internal_logging_for_elements_of_type(xf.BeamBeamBiGaussian3D)
            table = photon_record.beamstrahlungtable
            count = int(table._index.num_recorded)
            assert 0 < count < 100000, ('Beamstrahlung photon validation', count)
            energies = np.asarray(table.photon_energy)[:count].copy()
            elements = np.asarray(table.at_element)[:count].copy()
            assert np.all(np.isfinite(energies)) and np.all(energies > 0)
            counts = {name: int(np.count_nonzero(elements == line.element_names.index(name))) for name in bb_names}
            assert sum(counts.values()) == count
            np.savez_compressed(OUT / 'beamstrahlung_validation_photons.npz', photon_energy_eV=energies, at_element=elements, at_turn=np.asarray(table.at_turn)[:count], particle_id=np.asarray(table.particle_id)[:count])
            validation['beamstrahlung'] = dict(model='quantum', flags=flags, probe_turns=5, photon_count=count, photons_per_ip=counts, mean_photon_energy_eV=float(energies.mean()), max_photon_energy_eV=float(energies.max()), production_rng_reset=True)
            print(f'Quantum beamstrahlung validated at four IPs: {count} photons in 5 probe turns; counts={counts}', flush=True)
        if args.validate_checkpoint_resume:
            set_bb(True)
            continuous = particles(initial)
            line.track(continuous, num_turns=6)
            split = particles(initial)
            line.track(split, num_turns=3)
            split.to_json(OUT / 'checkpoint_validation.json', keep_rng_state=True)
            serialized = json.loads((OUT / 'checkpoint_validation.json').read_text())
            restored = xt.Particles.from_dict(serialized, _context=context, load_rng_state=True)
            line.track(restored, num_turns=3)
            expected_split = snapshot(continuous)
            actual_split = snapshot(restored)
            for key in keys:
                np.testing.assert_array_equal(actual_split[key], expected_split[key])
            for key in ['_rng_s1', '_rng_s2', '_rng_s3', '_rng_s4']:
                np.testing.assert_array_equal(np.asarray(getattr(restored, key)), np.asarray(getattr(continuous, key)))
            validation['checkpoint_resume'] = dict(passed=True, uninterrupted_turns=6, split_at_turn=3, exact_particle_state=True, exact_radiation_rng=True, quantum_beamstrahlung=args.beamstrahlung == 'quantum')
            print('CHECKPOINT VALIDATION: continuous 6 turns == 3 + JSON checkpoint/reload + 3, including radiation RNG.', flush=True)
        save(OUT / 'validation.json', validation)
        monitor.clear()
        parameters['n_slices'] = n_slices
        save(OUT / 'beam_beam_parameters.json', dict(**parameters, ip_specs=ip_specs))
        index = ip_specs[ips[0]]['index']
        norm = dict(emittance_x_m=float(sync.eq_gemitt_x), emittance_y_m=2e-12, betx_m=float(sync.betx[index]), bety_m=float(sync.bety[index]), sigma_x_m=float(np.sqrt(sync.betx[index] * sync.eq_gemitt_x)), sigma_y_m=float(np.sqrt(sync.bety[index] * 2e-12)), input_sha256=report['input_sha256'], description=f'εx = ideal SR equilibrium ({sync.eq_gemitt_x * 1000000000.0:.4f} nm), εy = 2 pm; ideal on-momentum β at this IP.', definition='Fixed ideal-lattice betatron reference, no beam-beam; dispersion excluded')
        if nominal_reference:
            ni = list(nominal_sync.name).index(ips[0])
            norm.update(emittance_x_m=float(nominal_sync.eq_gemitt_x), betx_m=float(nominal_sync.betx[ni]), bety_m=float(nominal_sync.bety[ni]), sigma_x_m=float(np.sqrt(nominal_sync.betx[ni] * nominal_sync.eq_gemitt_x)), sigma_y_m=float(np.sqrt(nominal_sync.bety[ni] * 2e-12)), input_sha256=hashlib.sha256(nominal_reference.read_bytes()).hexdigest(), tracked_input_sha256=report['input_sha256'], description=f'εx = ideal SR equilibrium ({nominal_sync.eq_gemitt_x * 1000000000.0:.4f} nm), εy = 2 pm; ideal on-momentum β at {ips[0]}.')
        norm['collision_marker'] = ips[0]
        cases = []
        selected_cases = [(args.beam_beam, 'bb_on' if args.beam_beam else 'bb_off')]
        for enabled, label in selected_cases:
            directory = OUT / label
            directory.mkdir(exist_ok=args.resume)
            case = dict(report, status='ready', beam_beam=enabled, history=[], machine_label=machine_label + ' · BB ' + ('ON' if enabled else 'OFF'), ip_monitor=dict(element=ips[0], s_m=float(sync.s[index]), betx=float(sync.betx[index]), bety=float(sync.bety[index]), closed_orbit={key: float(getattr(sync, key)[index]) for key in coords}, measurement='Moments immediately before the first IP beam-beam lens'))
            if args.resume:
                case = json.loads((directory / 'summary.json').read_text())
                assert case['input_sha256'] == report['input_sha256']
                np.testing.assert_array_equal(case['design_centroid'], report['design_centroid'])
                case.update(num_turns=TURNS, status='ready')
                if profile_monitor is not None:
                    case['final_profile'] = report['final_profile']
            else:
                save(directory / 'summary.json', case)
            save(directory / 'ip_normalization.json', norm)
            part = particles(initial)
            np.savez_compressed(directory / 'initial.npz', **snapshot(part))
            set_bb(enabled)
            probe = part.copy()
            line.track(probe, num_elements=line.element_names.index(monitor_name))
            sample = snapshot(probe)
            cases.append(dict(directory=directory, report=case, particles=part, enabled=enabled, tbt=xt.ParticlesMonitor(_context=context, start_at_turn=0, stop_at_turn=TURNS, num_particles=N), ip_data={name: np.zeros(TURNS) for name in stats_names}, probe=sample))
        start_turn = 0
        if args.resume:
            case = cases[0]
            directory = case['directory']
            start_turn = case['report']['tracked_turns']
            assert start_turn % BLOCK == 0
            checkpoint = json.loads((directory / 'checkpoint.json').read_text())
            case['particles'] = xt.Particles.from_dict(checkpoint, _context=context, load_rng_state=True)
            snap = snapshot(case['particles'])
            with np.load(directory / 'tracking.npz') as history:
                for key in keys:
                    assert history[key].shape == (N, start_turn + 1)
                    np.testing.assert_array_equal(snap[key], history[key][:, -1])
                    np.asarray(getattr(case['tbt'], key))[:, :start_turn] = history[key][:, :start_turn]
            for key in ['_rng_s1', '_rng_s2', '_rng_s3', '_rng_s4']:
                np.testing.assert_array_equal(np.asarray(getattr(case['particles'], key)), checkpoint[key])
            assert np.all(case['particles'].at_turn[case['particles'].state > 0] == start_turn)
            with np.load(directory / 'ip_stats.npz') as history:
                for name in stats_names:
                    assert len(history[name]) == start_turn
                    case['ip_data'][name][:start_turn] = history[name]
            case['report'].pop('error', None)
            print(f'Resuming BB ON at turn {start_turn}, with saved particle coordinates, radiation RNG and monitor history.', flush=True)
        monitor.clear()
        report['status'] = 'tracking'
        save(OUT / 'summary.json', report)
        print(f'Tracking {N} particles per case: ' + ', '.join((case['directory'].name for case in cases)) + f', {machine_label}.', flush=True)
        for completed in range(start_turn + BLOCK, TURNS + 1, BLOCK):
            for case in cases:
                set_bb(case['enabled'])
                monitor.clear()
                part = case['particles']
                directory = case['directory']
                r = case['report']
                line.track(part, num_turns=BLOCK, turn_by_turn_monitor=case['tbt'])
                snap = snapshot(part)
                record = {key: np.concatenate([np.asarray(getattr(case['tbt'], key))[:, :completed], snap[key][:, None]], axis=1) for key in keys}
                np.savez_compressed(directory / 'tracking.tmp.npz', **record)
                (directory / 'tracking.tmp.npz').replace(directory / 'tracking.npz')
                for name in stats_names:
                    case['ip_data'][name][completed - BLOCK:completed] = np.asarray(getattr(monitor, name))[completed - BLOCK:completed]
                data = {name: values[:completed] for name, values in case['ip_data'].items()}
                data['turns'] = np.arange(completed)
                alive = (record['state'] > 0).sum(axis=0)
                assert np.all(data['num_particles'] <= alive[:-1]) and np.all(data['num_particles'] >= alive[1:])
                if completed == BLOCK:
                    live = case['probe']['state'] > 0
                    for key in coords:
                        np.testing.assert_allclose(data['mean_' + key][0], case['probe'][key][live].mean(), rtol=1e-10, atol=1e-14)
                        np.testing.assert_allclose(data['sigma_' + key][0], case['probe'][key][live].std(), rtol=1e-10, atol=1e-14)
                    save(directory / 'ip_monitor_validation.json', dict(first_pass_verified=True))
                np.savez_compressed(directory / 'ip_stats.tmp.npz', **data)
                (directory / 'ip_stats.tmp.npz').replace(directory / 'ip_stats.npz')
                if profile_monitor is not None and completed > profile_start:
                    n_profile = completed - profile_start
                    profile = {key: np.asarray(getattr(profile_monitor, key))[:, :n_profile].copy() for key in keys}
                    live = profile['state'] > 0
                    np.testing.assert_array_equal(live.sum(axis=0), data['num_particles'][profile_start:completed])
                    np.testing.assert_array_equal(profile['at_turn'][live], np.broadcast_to(np.arange(profile_start, completed), live.shape)[live])
                    for key in ['x', 'y']:
                        count = live.sum(axis=0)
                        nonempty = count > 0
                        mean = np.sum(np.where(live, profile[key], 0.0), axis=0) / np.maximum(count, 1)
                        variance = np.sum(np.where(live, (profile[key] - mean[None, :]) ** 2, 0.0), axis=0) / np.maximum(count, 1)
                        np.testing.assert_allclose(mean[nonempty], data['mean_' + key][profile_start:completed][nonempty], atol=1e-14, rtol=1e-09)
                        np.testing.assert_allclose(np.sqrt(variance[nonempty]), data['sigma_' + key][profile_start:completed][nonempty], atol=1e-14, rtol=1e-08)
                    profile['turns'] = np.arange(profile_start, completed)
                    np.savez_compressed(directory / 'ip_final_particles.tmp.npz', **profile)
                    (directory / 'ip_final_particles.tmp.npz').replace(directory / 'ip_final_particles.npz')
                row = beam_sample(part, completed)
                row['elapsed_seconds'] = perf_counter() - started
                r['history'].append(row)
                lost = snap['state'] <= 0
                r.update(status='complete' if completed == TURNS else 'tracking', tracked_turns=completed, surviving_particles=int(alive[-1]), elapsed_seconds=perf_counter() - started, losses=[dict(particle_id=int(snap['particle_id'][i]), turn=int(snap['at_turn'][i]), state=int(snap['state'][i]), element_index=int(snap['at_element'][i])) for i in np.flatnonzero(lost)])
                save(directory / 'summary.json', r)
                part.to_json(directory / 'checkpoint.tmp.json', keep_rng_state=True)
                (directory / 'checkpoint.tmp.json').replace(directory / 'checkpoint.json')
                with (directory / 'progress.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                with (directory / 'ip_progress.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(turn_index=completed - 1, **{name: float(values[-1]) for name, values in data.items() if name != 'turns'})) + '\n')
                if completed % args.plot_every == 0 or completed == TURNS:
                    plot_ip(directory)
                print(f'{directory.name} turn {completed}/{TURNS}: {alive[-1]}/{N} survive; {perf_counter() - started:.1f} s elapsed', flush=True)
            report.update(tracked_turns=completed, cases={case['directory'].name: case['report']['surviving_particles'] for case in cases}, elapsed_seconds=perf_counter() - started)
            save(OUT / 'summary.json', report)
        with PdfPages(OUT / 'transmission_ip_plots.pdf') as pdf:
            label = f'{machine_label}: {OFFSET * 100:+g}% injection' if args.betatron_sigmas is None else f'{machine_label}: {args.betatron_sigmas:g}σ betatron + {OFFSET * 100:+g}% energy offset, no clearance constraint'
            if args.clearance_envelopes:
                label = f"{machine_label}: {report['clearance_convention']}"
            for case in cases:
                plot_ip(case['directory'], pdf_pages=pdf, page_label=label, save_individual=False)
        for case in cases:
            if args.final_profile_turns:
                plot_profile(case['directory'])
        report['status'] = 'complete'
        save(OUT / 'summary.json', report)
        return report
    except BaseException as error:
        report.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=f'{type(error).__name__}: {error}', elapsed_seconds=perf_counter() - started)
        for case in locals().get('cases', []):
            if case['report']['status'] != 'complete':
                case['report'].update(status=report['status'], error=report['error'])
                save(case['directory'] / 'summary.json', case['report'])
        save(OUT / 'summary.json', report)
        raise
