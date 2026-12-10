"""Continue the active SF experiment from its completed 50k phase to 100k."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from common import HERO, CODE, write
from milestone import MILESTONES, validate as validate_milestone, validate_all

EXPECTED = HERO / 'groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k/training'
MIG_UUID = 'MIG-8ad57bb6-6975-5c1d-a0e2-ea1cfdd2b4b1'
GIB = 2**30


def read(path):
    return json.loads(path.read_text())


def valid_checkpoint(path, expected_step=None):
    try:
        step = expected_step if expected_step is not None else int(path.name.split('-')[-1])
        if (path.is_symlink() or read(path/'complete.json')['step'] != step
                or read(path/'trainer_state.json')['global_step'] != step
                or not (path/'sf_projector.pt').is_file()
                or not (path/'optimizer.pt').is_file()
                or not (path/'scheduler.pt').is_file()):
            return False
        shards = set(read(path/'model.safetensors.index.json')['weight_map'].values())
        return bool(shards) and all((path/name).is_file() for name in shards)
    except (FileNotFoundError, KeyError, ValueError, TypeError, json.JSONDecodeError):
        return False


def prepare_phase2_resume(output, source):
    """Hardlink the 50k bundle, replacing only its tiny scheduler state."""
    target = output/'continuation_resume/checkpoint-50000'
    if target.exists():
        if (not valid_checkpoint(target)
                or read(target/'phase2_schedule.json').get('start_step') != 50000):
            raise RuntimeError('Invalid existing phase-2 resume bundle')
        return target
    if not valid_checkpoint(source) or source.name != 'checkpoint-50000':
        raise RuntimeError('A complete 50k checkpoint is required')
    import torch
    stage = target.with_name('.checkpoint-50000.incomplete')
    target.parent.mkdir(exist_ok=True)
    if stage.exists():
        if stage.is_symlink() or not stage.is_dir():
            raise RuntimeError('Unsafe phase-2 staging directory')
        shutil.rmtree(stage)
    shutil.copytree(source, stage, copy_function=os.link)
    scheduler = stage/'scheduler.pt'
    scheduler.unlink()  # Never modify the original 50k scheduler hardlink.
    state = torch.load(source/'scheduler.pt', map_location='cpu', weights_only=True)
    if state['last_epoch'] < 50000:
        raise RuntimeError('50k scheduler state is not complete')
    state['base_lrs'] = [float(lr)*0.5 for lr in state['base_lrs']]
    state['last_epoch'] = 0
    state['_step_count'] = 1
    state['_last_lr'] = [0.0] * len(state['base_lrs'])
    torch.save(state, scheduler)
    write(stage/'phase2_schedule.json', {
        'start_step':50000,'end_step':100000,'warmup_steps':2500,
        'peak_lr_factor':0.5,'source_checkpoint':str(source)})
    if not valid_checkpoint(stage, expected_step=50000):
        raise RuntimeError('Phase-2 resume bundle failed validation')
    stage.replace(target)
    return target


def gpu_ready():
    import pynvml
    pynvml.nvmlInit()
    try:
        device = pynvml.nvmlDeviceGetHandleByUUID(MIG_UUID)
        memory = pynvml.nvmlDeviceGetMemoryInfo(device)
        others = []
        for process in pynvml.nvmlDeviceGetComputeRunningProcesses(device):
            try:
                command = Path(f'/proc/{process.pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
            except (FileNotFoundError, PermissionError):
                command = 'unknown'
            if 'robotis-gpu-lowload/gpu_lowload.py worker' not in command:
                others.append(process.pid)
        return memory.free >= 60*GIB and not others, {
            'free_gib':round(memory.free/GIB,2),'other_compute_pids':others}
    finally:
        pynvml.nvmlShutdown()


def reclaim_verified_smoke(output):
    """Only under disk pressure, release completed smoke outputs never used by training."""
    if shutil.disk_usage(HERO).free >= 100*GIB:
        return
    released=[]
    for name,step in (('smoke',2),('smoke_resume',3)):
        path=output.parent/name
        if not path.is_dir():
            continue
        if path.is_symlink() or path.parent!=output.parent:
            raise RuntimeError(f'Unsafe smoke recovery target: {path}')
        summary=read(path/'training_complete.json')
        marker=read(path/f'checkpoint-{step}'/'complete.json')
        if summary.get('steps')!=step or summary.get('smoke') is not True or marker.get('step')!=step:
            raise RuntimeError(f'Unverified smoke recovery target: {path}')
        shutil.rmtree(path)
        released.append(str(path))
    if released:
        write(output/'space_recovery.json',{
            'utc':datetime.now(timezone.utc).isoformat(),
            'reason':'disk_free_below_100GiB','removed_verified_smoke':released,
            'disk_free_gib_after':round(shutil.disk_usage(HERO).free/GIB,2)})


def continuation_aliases(output):
    parent=output/'continuation_resume'
    if not parent.is_dir() or parent.is_symlink():
        return []
    paths=list(parent.glob('checkpoint-*'))
    for name in ('micro2','micro4'):
        directory=parent/name
        if directory.is_dir() and not directory.is_symlink():
            paths.extend(directory.glob('checkpoint-*'))
    return paths


def safety_aliases(output):
    """Independent hardlink snapshots survive Trainer rotation and phase-2 cleanup."""
    parent=output/'safety_resume'
    if not parent.exists():
        return []
    if parent.is_symlink() or not parent.is_dir() or parent.parent!=output:
        raise RuntimeError('Unsafe SF safety-resume directory')
    from safety_snapshot import validate_alias
    aliases=[]
    for path in parent.glob('checkpoint-*'):
        validate_alias(path,output)
        aliases.append(path)
    return aliases


def reclaim_incomplete_checkpoints(output):
    """Remove only marker-free failed saves after the prior training PID exited."""
    for process in Path('/proc').iterdir():
        if not process.name.isdecimal():
            continue
        try:
            argv=(process/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
        script=b'taskset_786_790_864_866_unified/train.py'
        if (any(argument.endswith(script) for argument in argv[:4])
                and b'--output' in argv
                and os.fsencode(output) in argv):
            raise RuntimeError(f'Active SF training PID {process.name}: cannot reclaim checkpoint')
    removed=[]
    for path in output.glob('checkpoint-*'):
        if not path.name.removeprefix('checkpoint-').isdecimal():
            continue
        if path.is_symlink() or path.parent!=output or not path.is_dir():
            raise RuntimeError(f'Unsafe incomplete checkpoint path: {path}')
        if valid_checkpoint(path):
            continue
        if (path/'complete.json').exists() or (path/'complete.json').is_symlink():
            raise RuntimeError(f'Corrupt completed checkpoint needs inspection: {path}')
        shutil.rmtree(path)
        removed.append(str(path))
    if removed:
        write(output/'incomplete_checkpoint_recovery.json',{
            'utc':datetime.now(timezone.utc).isoformat(),
            'reason':'marker_free_failed_checkpoint_save_after_training_process_exit',
            'removed':removed})


def selected_batch(output):
    decision_path=output/'performance_tuning_decision.json'
    if not decision_path.is_file():
        return 2,0
    decision=read(decision_path)
    if (decision.get('resume_step')!=53000 or decision.get('effective_batch')!=32
            or decision.get('micro_batch') not in (2,4) or decision.get('workers')!=0):
        raise RuntimeError('Invalid SF performance tuning decision')
    micro=int(decision['micro_batch'])
    if micro==4:
        baseline=read(output.parent/'performance_bench/micro2/benchmark_result.json')
        candidate=read(output.parent/'performance_bench/micro4/benchmark_result.json')
        if (baseline['observed_microbatch']!=2 or candidate['observed_microbatch']!=4
                or baseline['observed_effective_batch']!=32
                or candidate['observed_effective_batch']!=32
                or candidate['seconds_per_optimizer_step']>0.9*baseline['seconds_per_optimizer_step']
                or candidate['peak_gpu_reserved_gib']>75):
            raise RuntimeError('Microbatch 4 did not pass measured speed/memory gate')
    return micro,0


def ensure(output):
    output = Path(output).resolve()
    if output != EXPECTED or Path('/etc/hostname').read_text().strip() != 'Robotis':
        raise RuntimeError('Wrong SF experiment or host')
    if 'docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope' not in Path('/proc/1/cgroup').read_text():
        raise RuntimeError('Wrong container')
    summary = read(output/'training_complete.json')
    if summary['steps'] == 100000:
        validate_all(output, spatial_forcing=True)
        return
    if summary['steps'] != 50000 or summary['smoke']:
        raise RuntimeError('Completed 50k SF phase required before continuation')
    validate_all(output, steps=(20000,40000), spatial_forcing=True)
    # The live first-phase process loaded the old schedule before this edit.
    # Retire its 30k bundle only after its 50k completion receipt exists.
    obsolete = output/'milestones/step_30000'
    if obsolete.exists() or obsolete.is_symlink():
        if obsolete.is_symlink() or obsolete.parent != output/'milestones' or not obsolete.is_dir():
            raise RuntimeError('Unsafe obsolete milestone path')
        if (read(obsolete/'complete.json').get('step') != 30000
                or read(obsolete/'trainer_state.json').get('global_step') != 30000):
            raise RuntimeError('Obsolete milestone has unexpected contents')
        shutil.rmtree(obsolete)
    obsolete_receipt = output/'milestone_30000.json'
    if obsolete_receipt.exists() or obsolete_receipt.is_symlink():
        if obsolete_receipt.is_symlink() or read(obsolete_receipt).get('step') != 30000:
            raise RuntimeError('Unsafe obsolete milestone receipt')
        obsolete_receipt.unlink()
    micro_batch,workers=selected_batch(output)
    candidates = [(int(p.name.split('-')[-1]),p) for p in output.glob('checkpoint-*')
                  if valid_checkpoint(p)]
    candidates.extend((int(p.name.split('-')[-1]),p) for p in continuation_aliases(output)
                      if valid_checkpoint(p))
    candidates.extend((int(p.name.split('-')[-1]),p) for p in safety_aliases(output)
                      if valid_checkpoint(p))
    for milestone_step in (60000,100000):
        path=output/f'milestones/step_{milestone_step}'
        if path.is_dir():
            validate_milestone(path, step=milestone_step, spatial_forcing=True)
            candidates.append((milestone_step,path))
    if not candidates:
        raise RuntimeError('No complete SF checkpoint to continue')
    step,latest = max(candidates,key=lambda pair:pair[0])
    if not 50000 <= step <= 100000:
        raise RuntimeError(f'Unexpected continuation checkpoint step: {step}')
    # A previous checkpoint-save bug let the run reach 74k without preserving
    # the requested 60k snapshot. Rewind from the intact 50k phase-2 alias;
    # retain the later complete checkpoint as a hardlinked rollback artifact.
    if step >= 60000 and not (output/'milestones/step_60000').is_dir():
        replay_aliases=[]
        for alias in continuation_aliases(output)+safety_aliases(output):
            if valid_checkpoint(alias):
                alias_step=int(alias.name.split('-')[-1])
                if 50000<=alias_step<60000:
                    replay_aliases.append((alias_step,alias))
        if not replay_aliases:
            raise RuntimeError('60k milestone absent and phase-2 replay alias unavailable')
        replay_step,alias=max(replay_aliases,key=lambda pair:pair[0])
        if replay_step==50000 and read(alias/'phase2_schedule.json').get('start_step') != 50000:
            raise RuntimeError('50k phase-2 alias has no scheduler provenance')
        if latest.is_symlink():
            raise RuntimeError('Unsafe checkpoint proposed for rollback archive')
        if latest.parent==output:
            archive = output/'recovery_archive'/latest.name
            archive.parent.mkdir(exist_ok=True)
            if archive.exists():
                if not valid_checkpoint(archive):
                    raise RuntimeError('Existing rollback archive is incomplete')
            else:
                shutil.copytree(latest, archive, copy_function=os.link)
                if not valid_checkpoint(archive):
                    raise RuntimeError('Rollback archive validation failed')
        elif latest.parent==output/'safety_resume':
            archive=latest  # Already a verified, independent hardlink snapshot.
        else:
            raise RuntimeError('Unexpected checkpoint proposed for rollback archive')
        write(output/'recovery_rewind.json', {
            'reason':'required_60000_milestone_missing_after_checkpoint_save_NameError',
            'from_step':step,'replay_from_step':replay_step,
            'rollback_checkpoint':str(archive),'resume_checkpoint':str(alias)})
        step,latest = replay_step,alias
    if step == 50000:
        resume = prepare_phase2_resume(output, latest)
    else:
        recipe = read(latest/'recipe.json')
        if recipe.get('continuation_schedule',{}).get('start_step') != 50000:
            raise RuntimeError('Unexpected resumed scheduler provenance')
        resume = latest
    resume_recipe=read(resume/'recipe.json')
    if resume_recipe['micro_batch'] != micro_batch:
        if resume.parent != output or step != 53000 or micro_batch != 4:
            raise RuntimeError('Unexpected SF microbatch transition source')
        from batch_resume import make_alias
        resume=make_alias(resume,output/'continuation_resume/micro4'/resume.name,
                          micro_batch,effective_batch=32)
    if read(resume/'trainer_state.json')['train_batch_size'] != micro_batch:
        raise RuntimeError('Resumed TrainerState does not match selected microbatch')
    ready, resources = gpu_ready()
    if not ready:
        raise RuntimeError(f'Assigned MIG unavailable for SF continuation: {resources}')
    reclaim_incomplete_checkpoints(output)
    reclaim_verified_smoke(output)
    from safety_snapshot import projected_resume_reserve
    required=projected_resume_reserve(resume)
    if shutil.disk_usage(HERO).free < required:
        raise RuntimeError(f'Insufficient disk reserve before SF continuation: '
                           f'need {required/GIB:.1f} GiB for next save and margin')
    write(output/'continuation_status.json', {
        'utc':datetime.now(timezone.utc).isoformat(),'phase':'starting_or_resuming_50k_to_100k',
        'resume':str(resume),'source_step':step,'resources':resources})
    command = [sys.executable,'-B',str(CODE/'train.py'),'--output',str(output),
               '--resume',str(resume),'--micro-batch',str(micro_batch),'--effective-batch','32',
               '--max-steps','100000','--save-steps','1000','--workers',str(workers)]
    with (output.parent/'continuation_50k_to_100k.log').open('ab',buffering=0) as log:
        process = subprocess.Popen(command, cwd=HERO, stdout=log, stderr=subprocess.STDOUT)
        alias_parent=output/'continuation_resume'
        while process.poll() is None:
            reclaim_verified_smoke(output)
            if resume.is_relative_to(alias_parent) and alias_parent.is_dir():
                # Keep the 50k source until the replay has recreated the 60k
                # milestone. An older 74k checkpoint can still exist at launch.
                recreated = output/'milestones/step_60000'
                if recreated.is_dir():
                    validate_milestone(recreated, step=60000, spatial_forcing=True)
                    if alias_parent.is_symlink() or alias_parent.parent!=output:
                        raise RuntimeError('Unsafe phase-2 alias cleanup target')
                    shutil.rmtree(alias_parent)
                    write(output/'continuation_alias_released.json',{
                        'utc':datetime.now(timezone.utc).isoformat(),
                        'recreated_milestone':str(recreated)})
            time.sleep(60)
        code=process.wait()
    if code:
        write(output/'continuation_status.json',{
            'utc':datetime.now(timezone.utc).isoformat(),
            'phase':'failed_retry_pending','exit_code':code,
            'resume':str(resume),'source_step':step})
        raise RuntimeError(f'SF continuation exited {code}; see continuation log')
    finished = read(output/'training_complete.json')
    if finished['steps'] != 100000:
        raise RuntimeError('SF continuation returned without a complete 100k receipt')
    validate_all(output, spatial_forcing=True)
    write(output/'continuation_status.json', {
        'utc':datetime.now(timezone.utc).isoformat(),'phase':'completed_100k',
        'resume':str(resume),'source_step':step})


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    ensure(parser.parse_args().output)
