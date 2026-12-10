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
    if expected is None or 'taskset_786_790_864_866/train.py' not in expected['cmd']:
        raise RuntimeError('Training PID identity not found')
    logfile=root/'training.log';offset=0;partial='';loss_count=0;latest_loss=None;latest_grad=None
    latest_action=None;latest_sf=None;last_progress=time.monotonic();last_history=0
    while True:
        now=datetime.now(timezone.utc).isoformat()
        if logfile.is_file():
            with logfile.open('r',errors='replace') as source:
                source.seek(offset);chunk=source.read();offset=source.tell()
            lines=(partial+chunk).split('\n');partial=lines.pop()
            for line in lines:
                match=LOSS.match(line)
                if match:
                    loss_count+=1;latest_loss=float(match.group(1));latest_grad=float(match.group(2))
                    last_progress=time.monotonic()
                match=SF.search(line)
                if match:latest_action=float(match.group(1));latest_sf=float(match.group(2))
        live=pid_identity(args.pid)
        same=bool(live and live['start_ticks']==expected['start_ticks'] and live['state']!='Z')
        complete=(root/'training/training_complete.json').is_file()
        uploaded=(root/'training/upload_verified.json').is_file()
        cleaned=(root/'training/cleanup_complete.json').is_file()
        if uploaded and cleaned:phase='complete_uploaded_cleaned'
        elif complete:phase='publishing_or_cleanup'
        elif not same:phase='training_process_missing'
        elif time.monotonic()-last_progress>1800:phase='stalled_over_30_minutes'
        else:phase='training'
        disk=shutil.disk_usage(HERO)
        status={'utc':now,'phase':phase,'training_pid':args.pid,'pid_identity_unchanged':same,
            'logged_optimizer_step_lower_bound':loss_count*10,'last_logged_total_loss':latest_loss,
            'last_logged_grad_norm':latest_grad,'last_action_loss':latest_action,'last_sf_loss':latest_sf,
            'seconds_since_logged_progress':round(time.monotonic()-last_progress),
            'first_checkpoint_verified':(root/'first_checkpoint_verified.json').is_file(),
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
