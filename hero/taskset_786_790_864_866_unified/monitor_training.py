"""Read-only persistent health monitor for the ongoing GR00T+SF run.

It never sends signals, restarts processes, edits checkpoints, or controls the GPU.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from common import HERO,write

CGROUP=Path('/sys/fs/cgroup/system.slice/docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope')
LOSS=re.compile(r"^\{'loss':\s*([-+\w.e]+),\s*'grad_norm':\s*([-+\w.e]+)")
SF=re.compile(r"'train_action_loss':\s*([-+\w.e]+),\s*'train_sf_loss':\s*([-+\w.e]+)")
GPU=re.compile(r'\|\s*(\d+)MiB\s*/\s*(\d+)MiB\s*\|')
MAX_STEPS=re.compile(r'(?:^|\s)--max-steps\s+(\d+)(?:\s|$)')
RUN_MARKER=re.compile(r'^wandb: Run data is saved locally in .*/run-(\d{8}_\d{6})-[^/\s]+\s*$')


def target_steps(command):
    match=MAX_STEPS.search(command)
    if not match or int(match.group(1)) not in (50000,100000):
        raise RuntimeError('Training PID has no expected 50k/100k target')
    return int(match.group(1))


def read_json(path):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,PermissionError,ValueError,TypeError):return {}


def completed_checkpoint_step(root):
    """Read only a complete checkpoint named by the trainer's status receipt."""
    output=root/'training'
    status=read_json(output/'checkpoint_status.json')
    try:
        step=int(status['step'])
        latest=Path(status['latest'])
        if (latest.parent != output or latest.name != f'checkpoint-{step}'
                or latest.is_symlink() or not latest.is_dir()):return None
        marker=read_json(latest/'complete.json')
        return step if marker.get('step')==step and marker.get('resumable') is True else None
    except (KeyError,ValueError,TypeError):return None


def completion_step(root):
    record=read_json(root/'training/training_complete.json')
    return record.get('steps') if record.get('smoke') is False else None


def continuation_source_step(root,target):
    """Fail closed if the 100k resume receipts disagree or are unavailable."""
    if target==50000:return 0
    output=root/'training'
    values=[]
    for name,key in (('continuation_status.json','source_step'),
                     ('batch_runtime_verified.json','resume_step')):
        value=read_json(output/name).get(key)
        try:
            step=int(value)
            if 50000<=step<target:values.append(step)
        except (ValueError,TypeError):pass
    return values[0] if values and len(set(values))==1 else None


def pid_start_epoch(identity):
    boot=int(next(line.split()[1] for line in Path('/proc/stat').read_text().splitlines()
                  if line.startswith('btime ')))
    return boot+identity['start_ticks']/os.sysconf('SC_CLK_TCK')


def current_run_marker(line,start_epoch):
    match=RUN_MARKER.match(line)
    if not match:return None
    try:stamp=datetime.strptime(match.group(1),'%Y%m%d_%H%M%S').timestamp()
    except ValueError:return False
    # W&B initializes after the process starts. Reject an older retry or a
    # marker unreasonably far into this PID's lifetime.
    return start_epoch-2<=stamp<=start_epoch+1800


def initial_current_run_log(logfile,start_epoch):
    """Scan the append-only log once; count only the uniquely marked run."""
    if not logfile.is_file():return 0,'',0,False,False
    with logfile.open('r',errors='replace') as source:
        contents=source.read();offset=source.tell()
    lines=contents.split('\n');partial=lines.pop()
    count=0;markers=0;ambiguous=False
    for line in lines:
        marker=current_run_marker(line,start_epoch)
        if marker is True:
            markers+=1;count=0
        elif marker is False and markers:
            ambiguous=True
        elif markers==1 and LOSS.match(line):
            count+=1
    verified=markers==1 and not ambiguous
    return offset,partial,count if verified else 0,verified,ambiguous or markers>1


def phase_status(target,same,complete_step,uploaded,cleaned,seconds_idle):
    complete=complete_step==target
    if complete and uploaded and cleaned:return 'complete_uploaded_cleaned'
    if complete:return 'publishing_or_cleanup'
    if not same:return 'training_process_missing'
    if seconds_idle>1800:return 'stalled_over_30_minutes'
    return 'training'

def pid_identity(pid):
    try:
        stat=Path(f'/proc/{pid}/stat').read_text()
        rest=stat[stat.rfind(')')+2:].split()
        cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        return {'state':rest[0],'start_ticks':int(rest[19]),'cmd':cmd}
    except (FileNotFoundError,PermissionError):return None

def cgroup_memory():
    stats={}
    for line in (CGROUP/'memory.stat').read_text().splitlines():
        key,value=line.split()
        if key in ('anon','file','shmem','inactive_file'):stats[key]=int(value)
    events={key:int(value) for key,value in (line.split() for line in (CGROUP/'memory.events').read_text().splitlines())}
    current=int((CGROUP/'memory.current').read_text())
    maximum=int((CGROUP/'memory.max').read_text())
    return {'current_gib':round(current/2**30,2),'working_set_gib':round((current-stats['inactive_file'])/2**30,2),
            'limit_gib':round(maximum/2**30,2),'anon_gib':round(stats['anon']/2**30,2),
            'shmem_gib':round(stats['shmem']/2**30,2),'oom_kill_total':events['oom_kill']}

def gpu_memory():
    result=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=20)
    matches=GPU.findall(result.stdout)
    return {'used_mib':int(matches[0][0]),'total_mib':int(matches[0][1])} if matches else None

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--pid',type=int,required=True)
    parser.add_argument('--interval',type=int,default=60)
    args=parser.parse_args()
    root=args.run_root.resolve()
    if not root.is_relative_to(HERO) or args.interval<30:raise ValueError('Unsafe monitor arguments')
    expected=pid_identity(args.pid)
    if expected is None or 'taskset_786_790_864_866_unified/train.py' not in expected['cmd']:
        raise RuntimeError('Training PID identity not found')
    target=target_steps(expected['cmd'])
    logfile=root/('continuation_50k_to_100k.log' if target==100000 else 'training.log')
    source_step=continuation_source_step(root,target)
    baseline_step=(source_step if source_step is not None else
                   (completed_checkpoint_step(root) or (50000 if target==100000 else 0)))
    start_epoch=pid_start_epoch(expected)
    if target==100000 and source_step is not None:
        offset,partial,loss_count,marker_verified,marker_ambiguous=initial_current_run_log(logfile,start_epoch)
    else:
        offset=logfile.stat().st_size if logfile.is_file() else 0
        partial='';loss_count=0;marker_verified=target==50000;marker_ambiguous=False
    fresh_count=0;latest_loss=None;latest_grad=None;latest_validation_step=None
    latest_action=None;latest_sf=None;last_progress=time.monotonic();last_history=0
    last_checkpoint_step=baseline_step
    while True:
        now=datetime.now(timezone.utc).isoformat()
        if logfile.is_file():
            with logfile.open('r',errors='replace') as source:
                if source.seek(0,os.SEEK_END)<offset:
                    offset=0;partial=''
                source.seek(offset);chunk=source.read();offset=source.tell()
            lines=(partial+chunk).split('\n');partial=lines.pop()
            for line in lines:
                if target==100000:
                    marker=current_run_marker(line,start_epoch)
                    if marker is not None:
                        if marker is True and source_step is not None and not marker_verified and not marker_ambiguous:
                            marker_verified=True;loss_count=0;fresh_count=0
                        else:
                            marker_verified=False;marker_ambiguous=True;loss_count=0;fresh_count=0
                        continue
                    if not marker_verified:continue
                match=LOSS.match(line)
                if match:
                    loss_count+=1;fresh_count+=1
                    latest_loss=float(match.group(1));latest_grad=float(match.group(2))
                    last_progress=time.monotonic()
                match=SF.search(line)
                if match:latest_action=float(match.group(1));latest_sf=float(match.group(2))
                if line.startswith('FIXED_VALIDATION '):
                    try:
                        record=json.loads(line.removeprefix('FIXED_VALIDATION '))
                        step=int(record['step'])
                        if 0<=step<=target:
                            latest_validation_step=step;last_progress=time.monotonic()
                    except (ValueError,TypeError,KeyError):pass
        live=pid_identity(args.pid)
        same=bool(live and live['start_ticks']==expected['start_ticks'] and live['state']!='Z')
        checkpoint_step=completed_checkpoint_step(root)
        if checkpoint_step is not None and checkpoint_step>last_checkpoint_step:
            last_checkpoint_step=checkpoint_step;last_progress=time.monotonic()
        complete_step=completion_step(root)
        source_step=continuation_source_step(root,target)
        upload_record=read_json(root/'training/upload_verified.json')
        cleanup_record=read_json(root/'training/cleanup_complete.json')
        uploaded=upload_record.get('steps')==target and upload_record.get('public') is True
        cleaned=(cleanup_record.get('uploaded_milestone_steps')==[20000,40000,60000,100000]
                 if target==100000 else bool(cleanup_record))
        idle=time.monotonic()-last_progress
        phase=phase_status(target,same,complete_step,uploaded,cleaned,idle)
        step_lower_bound=max(baseline_step+(loss_count*10 if marker_verified else 0),last_checkpoint_step,
                             latest_validation_step or 0)
        disk=shutil.disk_usage(HERO)
        status={'utc':now,'phase':phase,'training_pid':args.pid,'pid_identity_unchanged':same,
            'target_steps':target,'log_file':str(logfile),
            'checkpoint_step':checkpoint_step,'continuation_source_step':source_step,
            'completion_receipt_steps':complete_step,
            'current_run_marker_verified':marker_verified,
            'loss_records_current_run':loss_count if marker_verified else None,
            'fresh_loss_records_since_attach':fresh_count,
            'logged_optimizer_step_lower_bound':step_lower_bound,'last_logged_total_loss':latest_loss,
            'last_logged_grad_norm':latest_grad,'last_action_loss':latest_action,'last_sf_loss':latest_sf,
            'seconds_since_logged_progress':round(idle),
            'first_checkpoint_verified':bool(checkpoint_step is not None and source_step is not None
                                             and checkpoint_step>source_step),
            'disk_free_gib':round(disk.free/2**30,2),'memory':cgroup_memory(),
            'mig_memory':gpu_memory(),'upload_verified':uploaded,'cleanup_complete':cleaned}
        write(root/'monitor_status.json',status)
        if time.monotonic()-last_history>=300 or phase!='training':
            with (root/'monitor_history.jsonl').open('a') as stream:
                stream.write(json.dumps(status)+'\n')
            last_history=time.monotonic()
        if phase in ('training_process_missing','stalled_over_30_minutes'):
            write(root/'monitor_attention.json',status)
        if phase=='complete_uploaded_cleaned':return
        time.sleep(args.interval)

if __name__=='__main__':main()
