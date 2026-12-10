#!/usr/bin/env bash
set -Eeuo pipefail
HERO=/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero
ROOT="$HERO/groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k"
OUT="$ROOT/training"
CODE="$HERO/taskset_786_790_864_866_unified"
EXPECTED_CONTAINER=docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope
if [[ "$(cat /etc/hostname)" != Robotis ]] || [[ "$(cat /proc/1/cgroup)" != *"$EXPECTED_CONTAINER"* ]]; then
  echo 'Refusing recovery outside robotis-container' >&2
  exit 99
fi
source "$HERO/site.sh"
export HERO_TRAIN_DATASET="$HERO/data/taskset_786_790_864_866/prepared_unified"
export CUDA_VISIBLE_DEVICES=MIG-8ad57bb6-6975-5c1d-a0e2-ea1cfdd2b4b1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WANDB_ENTITY=youngwoong95-hanyang-university WANDB_MODE=online
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_XET=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
for attempt in $(seq 1 12); do
  if "$PYTHON_BIN" -B - "$OUT" "$CODE" <<'PY'
import json, os, shutil, sys
from pathlib import Path
output,code=map(Path,sys.argv[1:])
sys.path.insert(0,str(code))
from extend_100k import valid_checkpoint
if not valid_checkpoint(output/'recovery_archive/checkpoint-44000'):
    raise RuntimeError('Validated 44k rollback is missing')
failed=output/'recovery_failed_writes'
for path in output.glob('checkpoint-*'):
    if not path.name.split('-')[-1].isdigit():
        continue
    step=int(path.name.split('-')[-1])
    if 44000<=step<=50000 and path.is_dir() and not valid_checkpoint(path):
        if path.is_symlink() or path.parent!=output:
            raise RuntimeError(f'Unsafe incomplete checkpoint: {path}')
        failed.mkdir(exist_ok=True)
        target=failed/path.name
        if target.exists():
            raise RuntimeError(f'Existing failed-write archive: {target}')
        path.rename(target)
        print('ARCHIVED_INCOMPLETE_CHECKPOINT',target,flush=True)
if valid_checkpoint(output/'checkpoint-50000'):
    print('REBUILT_50K_CHECKPOINT_READY',flush=True)
    sys.exit(0)
candidates=[]
for path in output.glob('checkpoint-*'):
    if path.name.split('-')[-1].isdigit():
        step=int(path.name.split('-')[-1])
        if 44000<=step<50000 and valid_checkpoint(path):
            candidates.append((step,path))
if not candidates:
    source=output/'recovery_archive/checkpoint-44000'
    target=output/'checkpoint-44000'
    if target.exists():
        raise RuntimeError('Cannot restore 44k over an existing path')
    shutil.copytree(source,target,copy_function=os.link)
    if not valid_checkpoint(target):
        raise RuntimeError('Restored 44k checkpoint failed validation')
    candidates.append((44000,target))
step,path=max(candidates,key=lambda pair:pair[0])
(output/'rebuild_50k_resume_path.txt').write_text(str(path)+'\n')
print('REBUILD_50K_FROM',step,path,flush=True)
PY
  then
    if [[ -f "$OUT/checkpoint-50000/complete.json" ]]; then
      break
    fi
    resume="$(cat "$OUT/rebuild_50k_resume_path.txt")"
    if "$PYTHON_BIN" -B "$CODE/train.py" --output "$OUT" --resume "$resume" \
        --micro-batch 2 --effective-batch 32 --max-steps 50000 --save-steps 1000 --workers 0 \
        2>&1 | tee -a "$ROOT/rebuild_44k_to_50k.log"; then
      if [[ -f "$OUT/checkpoint-50000/complete.json" ]]; then
        break
      fi
    fi
  fi
  echo "REBUILD_50K_RETRY $attempt" >&2
  sleep 120
done
"$PYTHON_BIN" -B - "$OUT" "$CODE" <<'PY'
import json,sys
from pathlib import Path
output,code=map(Path,sys.argv[1:])
sys.path.insert(0,str(code))
from extend_100k import valid_checkpoint
if not valid_checkpoint(output/'checkpoint-50000'):
    raise RuntimeError('50k reconstruction did not complete')
summary=json.loads((output/'training_complete.json').read_text())
if summary['steps']!=50000 or summary['smoke']:
    raise RuntimeError('50k reconstruction completion receipt missing')
print('REBUILT_50K_VALIDATED',flush=True)
PY
exec bash "$CODE/run_pipeline.sh" "$ROOT"
