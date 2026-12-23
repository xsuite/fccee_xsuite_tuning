"""One isolated correction or tracking job for the transmission campaign."""
from pathlib import Path
import json
import logging
import os
import time
import traceback


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def run_job(config_path):
    config_path = Path(config_path)
    job = json.loads(config_path.read_text())
    state_path = config_path.with_name('state.json')
    state = dict(kind=job['kind'], seed=job['seed'], status='running',
                 pid=os.getpid(), started=time.time(), output_dir=job['output_dir'])
    write_json(state_path, state)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s: %(message)s',
                        datefmt='%H:%M:%S')
    logging.getLogger('xdeps').setLevel(logging.WARNING)
    try:
        if job['kind'] == 'correction':
            from commissioning_run import CommissioningRunConfig, run_commissioning
            output = Path(job['output_dir'])
            if output.exists():
                raise FileExistsError(f'Refusing to overwrite correction: {output}')
            result = run_commissioning(CommissioningRunConfig(seed=job['seed'],
                reference_dir=Path(job['reference_dir']), output_dir=output,
                use_joint_ip=True, run_chromatic_optics=True, run_checks=False))
            state['global_status'] = result.report['status']
            state['ip_status'] = (result.ip_report or {}).get('status')
            state.update(tracking_ready=result.quality['tracking_ready'],
                         targets_met=result.quality['targets_met'], issues=result.quality['issues'],
                         warnings=result.quality.get('warnings', result.quality['issues']),
                         final_warnings=result.quality.get('final_warnings', []),
                         normal_status=(result.chromatic_optics_report or {}).get('status'))
            if not state['tracking_ready']:
                raise RuntimeError('No usable correction checkpoint for transmission')
            if not (output / 'final_machine.json.gz').is_file():
                raise RuntimeError('Correction did not save a final machine')
            state['ip_metrics'] = result.ip_report['after']
        elif job['kind'] == 'tracking':
            from transmission import TransmissionSettings, run_transmission
            settings = job['settings']
            for key in ['machine', 'nominal_reference', 'output_dir']:
                settings[key] = Path(settings[key])
            result = run_transmission(TransmissionSettings(**settings))
            if result['status'] != 'complete':
                raise RuntimeError('Tracking did not complete')
            state['turns'] = result['tracked_turns']
            state['survivors'] = result['cases']
        else:
            raise ValueError(f"Unknown job kind: {job['kind']}")
        state['status'] = 'completed'
    except BaseException as error:
        if job['kind'] == 'correction':
            state['tracking_ready'] = False
            quality = Path(job['output_dir'])/'correction_quality.json'
            if quality.is_file():
                state['correction_status'] = json.loads(quality.read_text())['status']
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error=f'{type(error).__name__}: {error}')
        traceback.print_exc()
        raise
    finally:
        state.update(updated=time.time(), elapsed_seconds=time.time() - state['started'])
        write_json(state_path, state)
