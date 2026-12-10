"""Read the actual enclosing cgroup budgets, never host free RAM."""
import json,shutil,subprocess
from pathlib import Path
from common import HERO
GIB=2**30

def read():
 rel=next(x.split('::',1)[1].strip().lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if '::' in x)
 current=Path('/sys/fs/cgroup')/rel;budgets=[]
 for p in [current,*current.parents]:
  if not str(p).startswith('/sys/fs/cgroup'):continue
  if not (p/'memory.max').exists():continue
  limit=(p/'memory.max').read_text().strip()
  if limit=='max':continue
  stat=dict(line.split() for line in (p/'memory.stat').read_text().splitlines());usage=int((p/'memory.current').read_text())
  budgets.append({'cgroup':str(p),'limit_gib':int(limit)/GIB,'current_gib':usage/GIB,'working_gib':(usage-int(stat.get('inactive_file',0)))/GIB,'committed_gib':sum(int(stat.get(k,0)) for k in ('anon','shmem','kernel'))/GIB,'reclaimable_file_cache_gib':(int(stat.get('file',0))-int(stat.get('shmem',0)))/GIB})
 import torch
 free,total=torch.cuda.mem_get_info()
 return {'cgroups':budgets,'gpu_free_gib':free/GIB,'gpu_total_gib':total/GIB,'disk_free_gib':shutil.disk_usage(HERO).free/GIB}
if __name__=='__main__':print(json.dumps(read(),indent=2))
