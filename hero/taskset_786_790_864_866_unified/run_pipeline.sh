#!/usr/bin/env bash
set -Eeuo pipefail
EXPECTED_CONTAINER='docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope'
if [[ "$(cat /etc/hostname)" != Robotis ]] || [[ "$(cat /proc/1/cgroup)" != *"${EXPECTED_CONTAINER}"* ]]; then
  echo 'Refusing training outside verified robotis-container' >&2
  exit 99
fi
HERO='/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero'
RUN_ROOT="$(realpath -m -- "$1")"
[[ "$RUN_ROOT" == "$HERO"/* ]] || exit 98
CODE="${HERO}/taskset_786_790_864_866_unified"
export HERO_TRAIN_DATASET="${HERO}/data/taskset_786_790_864_866/prepared_unified"
source "${HERO}/site.sh"
unset WANDB_API_KEY WANDB_RUN_ID
export WANDB_ENTITY='youngwoong95-hanyang-university'
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES='MIG-8ad57bb6-6975-5c1d-a0e2-ea1cfdd2b4b1'
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
mkdir -p "$RUN_ROOT" "$RUN_ROOT/code" "$HERO/tmp" "$WANDB_DIR"
"${PYTHON_BIN}" -B - "$CODE" "$WANDB_ENTITY" <<'PY'
import netrc,pathlib,requests,sys
sys.path.insert(0,sys.argv[1])
from common import credentials
hf,key=credentials()
response=requests.post('https://api.wandb.ai/graphql',auth=('api',key),
    json={'query':'{viewer{username email defaultEntity{name}}}'},timeout=20)
response.raise_for_status()
viewer=(response.json().get('data') or {}).get('viewer') or {}
if viewer.get('email','').lower()!='heroywkim@hanyang.ac.kr' or (viewer.get('defaultEntity') or {}).get('name')!=sys.argv[2]:
    raise RuntimeError('Wrong W&B account/entity for unified training')
print('CREDENTIALS_VERIFIED W&B',viewer['username'],'entity',sys.argv[2],'HuggingFace Dongkkka',flush=True)
PY
"${PYTHON_BIN}" -B "${CODE}/validate_prepared.py" | tee -a "${RUN_ROOT}/validation.log"
if [[ ! -f "${RUN_ROOT}/smoke/training_complete.json" ]]; then
  "${PYTHON_BIN}" -B "${CODE}/train.py" --output "${RUN_ROOT}/smoke" \
    --micro-batch 2 --effective-batch 2 --smoke --smoke-steps 2 --workers 0 \
    2>&1 | tee -a "${RUN_ROOT}/smoke.log"
fi
if [[ ! -f "${RUN_ROOT}/smoke_resume/training_complete.json" ]]; then
  "${PYTHON_BIN}" -B "${CODE}/train.py" --output "${RUN_ROOT}/smoke_resume" \
    --resume "${RUN_ROOT}/smoke/checkpoint-2" --micro-batch 2 --effective-batch 2 \
    --smoke --smoke-steps 3 --workers 0 2>&1 | tee -a "${RUN_ROOT}/smoke_resume.log"
fi
"${PYTHON_BIN}" -B - "$RUN_ROOT" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);a=json.loads((r/'smoke/training_complete.json').read_text())
b=json.loads((r/'smoke_resume/training_complete.json').read_text())
assert a['steps']==2 and b['steps']==3 and (r/'smoke/sf_gradient_audit.json').is_file()
assert a['peak_reserved_gib']<72 and b['peak_reserved_gib']<72,(a,b)
print('SMOKE_AND_RESUME_PASS',a['peak_reserved_gib'],b['peak_reserved_gib'],flush=True)
PY
if [[ ! -f "${RUN_ROOT}/training/training_complete.json" ]]; then
  "${PYTHON_BIN}" -B "${CODE}/train.py" --output "${RUN_ROOT}/training" \
    --micro-batch 2 --effective-batch 32 --max-steps 50000 --save-steps 1000 --workers 0 \
    2>&1 | tee -a "${RUN_ROOT}/training.log"
fi
REPO='Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-Unified-SF-50k-20261029'
for attempt in $(seq 1 24); do
  if "${PYTHON_BIN}" -B "${CODE}/publish.py" --output "${RUN_ROOT}/training" --repo "$REPO" \
      >> "${RUN_ROOT}/publication.log" 2>&1; then
    echo "PIPELINE_COMPLETE ${REPO}"
    exit 0
  fi
  echo "PUBLICATION_RETRY ${attempt}" >&2
  sleep 60
done
echo 'Publication failed; all checkpoints retained for recovery' >&2
exit 4
