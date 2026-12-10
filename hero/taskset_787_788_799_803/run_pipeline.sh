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
CODE="${HERO}/taskset_787_788_799_803"
source "${HERO}/site.sh"
unset WANDB_API_KEY WANDB_RUN_ID
export WANDB_ENTITY='youngwoong95-hanyang-university'
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES='MIG-8ad57bb6-6975-5c1d-a0e2-ea1cfdd2b4b1'
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
mkdir -p "$RUN_ROOT/code" "$HERO/tmp" "$WANDB_DIR"
"${PYTHON_BIN}" -B - "$CODE" "$RUN_ROOT" <<'PYGATE'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from queued_run import predecessor_ready,resources_ready
complete,reason=predecessor_ready()
if not complete:
    raise RuntimeError(f'Predecessor gate: {reason}')
if not (Path(sys.argv[2])/'training/training_complete.json').is_file():
    ready,resources=resources_ready()
    if not ready:
        raise RuntimeError(f'Resource gate: {resources["reasons"]}')
print('PREDECESSOR_UPLOAD_AND_RESOURCE_GATE_PASS',flush=True)
PYGATE
"${PYTHON_BIN}" -B - "$CODE" "$WANDB_ENTITY" <<'PY'
import pathlib,requests,sys
sys.path.insert(0,sys.argv[1])
from common import credentials
hf,key=credentials()
r=requests.post('https://api.wandb.ai/graphql',auth=('api',key),
    json={'query':'{viewer{username email defaultEntity{name}}}'},timeout=20)
r.raise_for_status()
viewer=(r.json().get('data') or {}).get('viewer') or {}
if viewer.get('email','').lower()!='heroywkim@hanyang.ac.kr' or (viewer.get('defaultEntity') or {}).get('name')!=sys.argv[2]:
    raise RuntimeError('Wrong W&B account/entity')
print('CREDENTIALS_VERIFIED W&B',viewer['username'],'HuggingFace Dongkkka',flush=True)
PY
"${PYTHON_BIN}" -B "${CODE}/validate_prepared.py" | tee -a "${RUN_ROOT}/validation.log"
for name in common.py fetch.py modality.py prepare.py validate_prepared.py train.py publish.py recovery.py queued_run.py run_queued.sh run_pipeline.sh milestone.py; do
  cp -n "${CODE}/${name}" "${RUN_ROOT}/code/${name}"
done
git -C "${HERO}/Isaac-GR00T" diff --binary > "${RUN_ROOT}/code/gr00t_local_changes.patch"
"${PYTHON_BIN}" -B - "${RUN_ROOT}/code/requirements.txt" <<'PYREQ'
import importlib.metadata as metadata
from pathlib import Path
import sys
rows = sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata.get('Name')})
Path(sys.argv[1]).write_text("\n".join(rows) + "\n")
PYREQ
if [[ ! -f "${RUN_ROOT}/smoke_verified.json" ]]; then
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
assert a['steps']==2 and b['steps']==3
assert a['peak_reserved_gib']<72 and b['peak_reserved_gib']<72,(a,b)
assert (r/'smoke/first_step_gradient_audit.json').is_file()
print('SMOKE_AND_RESUME_PASS',a['peak_reserved_gib'],b['peak_reserved_gib'],flush=True)
(r/'smoke_verified.json').write_text(json.dumps({'smoke':a,'smoke_resume':b},indent=2)+'\n')
PY
fi
if [[ ! -f "${RUN_ROOT}/training/training_complete.json" ]]; then
  "${PYTHON_BIN}" -B - "$CODE" <<'PYGATE'
import sys
sys.path.insert(0,sys.argv[1])
from queued_run import predecessor_ready,resources_ready
complete,reason=predecessor_ready()
ready,resources=resources_ready()
if not complete or not ready:
    raise RuntimeError(f'Pre-training gate: {reason}; {resources["reasons"]}')
print('MAIN_TRAINING_RESOURCE_GATE_PASS',flush=True)
PYGATE
  resume="$("${PYTHON_BIN}" -B - "$RUN_ROOT/training" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
if not root.exists():
    print('')
else:
    complete=[]
    for p in [*root.glob('checkpoint-*'),*root.glob('milestones/step_*')]:
        if (p/'complete.json').is_file() and (p/'trainer_state.json').is_file():
            state=json.loads((p/'trainer_state.json').read_text())
            step=int(p.name.split('-')[-1] if p.name.startswith('checkpoint-') else p.name.split('_')[-1])
            if state['global_step']==step and json.loads((p/'complete.json').read_text())['step']==step:
                complete.append((step,p))
    if not complete:raise RuntimeError('Existing training output has no complete resume checkpoint')
    print(max(complete,key=lambda pair:pair[0])[1])
PY
)"
  if [[ -n "$resume" ]]; then
    "${PYTHON_BIN}" -B "${CODE}/train.py" --output "${RUN_ROOT}/training" --resume "$resume" \
      --micro-batch 2 --effective-batch 32 --max-steps 100000 --save-steps 1000 --workers 0 \
      2>&1 | tee -a "${RUN_ROOT}/training.log"
  else
    "${PYTHON_BIN}" -B "${CODE}/train.py" --output "${RUN_ROOT}/training" \
      --micro-batch 2 --effective-batch 32 --max-steps 100000 --save-steps 1000 --workers 0 \
      2>&1 | tee -a "${RUN_ROOT}/training.log"
  fi
fi
REPO='Dongkkka/GR00T-N1.7-EmptyPaperTowel-Core-787-788-799-803-TwoView-100k-20261029'
for attempt in $(seq 1 24); do
  if "${PYTHON_BIN}" -B "${CODE}/publish.py" --output "${RUN_ROOT}/training" --repo "$REPO" \
      >> "${RUN_ROOT}/publication.log" 2>&1; then
    echo "PIPELINE_COMPLETE ${REPO}"
    exit 0
  fi
  echo "PUBLICATION_RETRY ${attempt}" >&2
  sleep 60
done
echo 'Publication failed; complete checkpoints preserved for recovery' >&2
exit 4
