"""Read allocation limits and assigned MIG only; never change another job."""
from pathlib import Path
import os

GIB=2**30

def memory_state():
    rel=next(x.split('::',1)[1] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    path=Path('/sys/fs/cgroup')/rel.lstrip('/');limits=[]
    while str(path).startswith('/sys/fs/cgroup'):
        p=path/'memory.max'
        if p.exists() and p.read_text().strip()!='max':limits.append((int(p.read_text()),path))
        if path==Path('/sys/fs/cgroup'):break
        path=path.parent
    if not limits:raise RuntimeError('Actual container memory limit is unknown')
    limit,root=min(limits,key=lambda x:x[0]);current=int((root/'memory.current').read_text())
    stats=dict(x.split() for x in (root/'memory.stat').read_text().splitlines())
    working=max(0,current-int(stats.get('inactive_file',0)))
    return dict(limit=limit,current=current,working_set=working,available_working=limit-working,cgroup=str(root))

def gpu_state(uuid):
    import pynvml as n
    n.nvmlInit()
    try:
        h=n.nvmlDeviceGetHandleByUUID(uuid);m=n.nvmlDeviceGetMemoryInfo(h)
        return dict(uuid=uuid,total=m.total,free=m.free,used=m.used,pids=[p.pid for p in n.nvmlDeviceGetComputeRunningProcesses(h)])
    finally:n.nvmlShutdown()

def pid_identity(pid):
    p=Path(f'/proc/{pid}')
    try:
        s=p.joinpath('stat').read_text().rsplit(')',1)[1].split()
        return dict(start_ticks=s[19],state=s[0],cmd=p.joinpath('cmdline').read_bytes().decode(errors='replace').replace('\0',' '))
    except (FileNotFoundError,ProcessLookupError):return None

def ready_resources(uuid,minimum_disk=56*GIB):
    import shutil
    from common import HERO
    m=memory_state();g=gpu_state(uuid);disk=shutil.disk_usage(HERO).free
    reasons=[]
    if g['pids']:reasons.append('Assigned MIG still has compute processes')
    if g['free']<65*GIB:reasons.append('MIG free memory below65GiB')
    if m['available_working']<70*GIB:reasons.append('Container reclaimable working-memory headroom below70GiB')
    if disk<minimum_disk:reasons.append('Checkpoint disk reserve insufficient')
    return not reasons,dict(memory=m,gpu=g,disk_free=disk,reasons=reasons)
