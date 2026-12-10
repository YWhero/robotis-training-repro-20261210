#!/usr/bin/env bash
set -Eeuo pipefail
EXPECTED_CONTAINER='docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope'
if [[ "$(cat /etc/hostname)" != Robotis ]] || [[ "$(cat /proc/1/cgroup)" != *"${EXPECTED_CONTAINER}"* ]]; then
  echo 'Refusing training outside verified robotis-container' >&2
  exit 99
fi
HERO='/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero'
source "${HERO}/site.sh"
# The tmux server predates the new login; never inherit its old API key.
unset WANDB_API_KEY
RUN_ROOT="$(realpath -m -- "$1")"
[[ "$RUN_ROOT" == "$HERO"/* ]] || exit 98
CODE="${HERO}/taskset_786_790_864_866"
read -r WANDB_ENTITY WANDB_RUN_ID RESUME_CHECKPOINT < <("${PYTHON_BIN}" -B - "$RUN_ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
receipt=json.loads((root/'wandb_rehome.json').read_text())
checkpoint=Path(receipt['checkpoint']).resolve()
assert checkpoint.is_relative_to(root/'training')
complete=json.loads((checkpoint/'complete.json').read_text())
assert complete['resumable'] and complete['step']==receipt['checkpoint_step']
assert receipt['entity'] and receipt['run_id'] and receipt['project']=='hero-groot-paper-towel'
print(receipt['entity'],receipt['run_id'],checkpoint)
PY
)
export WANDB_ENTITY WANDB_RUN_ID
"${PYTHON_BIN}" -B - "$WANDB_ENTITY" <<'PYAUTH'
import netrc,pathlib,requests,sys
credential=netrc.netrc(str(pathlib.Path.home()/'.netrc')).authenticators('api.wandb.ai')
if not credential:raise RuntimeError('W&B login missing')
response=requests.post('https://api.wandb.ai/graphql',auth=('api',credential[2]),
    json={'query':'{viewer{username email defaultEntity{name}}'},timeout=20)
response.raise_for_status()
viewer=(response.json().get('data') or {}).get('viewer') or {}
if viewer.get('email','').lower()!='heroywkim@hanyang.ac.kr' or (viewer.get('defaultEntity') or {}).get('name')!=sys.argv[1]:
    raise RuntimeError('W&B login changed since metric migration; refusing resume')
print('W&B_TARGET_IDENTITY_VERIFIED',viewer['username'],flush=True)
PYAUTH
export WANDB_MODE=online WANDB_DIR="${RUN_ROOT}/wandb_rehome"
export CUDA_VISIBLE_DEVICES='MIG-8ad57bb6-6975-5c1d-a0e2-ea1cfdd2b4b1'
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
if [[ ! -f "${RUN_ROOT}/training/training_complete.json" ]]; then
  "${PYTHON_BIN}" -B "${CODE}/train.py" --output "${RUN_ROOT}/training" \
    --resume "$RESUME_CHECKPOINT" --micro-batch 2 --effective-batch 32 \
    --max-steps 50000 --save-steps 1000 --workers 0 \
    2>&1 | tee -a "${RUN_ROOT}/training.log"
fi
REPO='Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-SF-50k-20261029'
for attempt in $(seq 1 24); do
  if "${PYTHON_BIN}" -B "${CODE}/publish.py" --output "${RUN_ROOT}/training" --repo "$REPO" \
      >> "${RUN_ROOT}/publication.log" 2>&1; then
    echo "PIPELINE_COMPLETE ${REPO}"
    exit 0
  fi
  echo "PUBLICATION_RETRY ${attempt}" >&2
  sleep 60
done
echo 'Publication failed; checkpoints retained for recovery' >&2
exit 4
