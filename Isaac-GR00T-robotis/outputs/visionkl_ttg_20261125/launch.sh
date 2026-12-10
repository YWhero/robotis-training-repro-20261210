#!/usr/bin/env bash
set -euo pipefail
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/Isaac-GR00T-ttg
source scripts/ttg_env.sh
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1
export HF_CHECKPOINT_REPO=RobotisSW/Task905-943-GR00T-VisionKL-TTG-20261125
export HF_CHECKPOINT_TOKEN_NAME=sw
export HF_XET_CACHE=/tmp/ttg_visionkl_20261125_xet HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export WANDB_ENTITY=donggunkim-kyung-hee-university WANDB_MODE=online WANDB_LOG_MODEL=false
export WANDB_RUN_ID=visionkl1000-ttg200k-20261125 WANDB_RESUME=never
export WANDB_DIR="$PWD/outputs/visionkl_ttg_20261125"
export TTG_SUPPORT_ROOT="$PWD/outputs/visionkl_ttg_20261125/runtime_support"
export MASKED_SEQUENCE_WORK="$PWD/outputs/masked_sequence_20261120"
TASK_RUN_ROOT="$PWD/outputs/visionkl_ttg_20261125"
TASK_VLM="$PWD/../hand_intern/sw_tuning/checkpoints/vision/task905_943_vision_kl-vlm.safetensors"
trap 'printf "{\"phase\":\"stopped\",\"exit_code\":%s}\n" "$?" > "$TASK_RUN_ROOT/launcher_exit.json"' EXIT
printf '{"phase":"preflight"}\n' > "$TASK_RUN_ROOT/status.json"
"$GROOT_TTG_PYTHON" -u scripts/masked_sequence/action.py --run "$TASK_RUN_ROOT/preflight" --batch 128 --steps 2 --probe --vlm "$TASK_VLM" --archive-all --save-steps 2000 --manifest "$TASK_RUN_ROOT/probe_manifest.json" 2>&1 | tee "$TASK_RUN_ROOT/preflight.log"
"$GROOT_TTG_PYTHON" - <<'PY'
import json
from pathlib import Path
r=Path('outputs/visionkl_ttg_20261125'); p=r/'preflight'
assert json.loads((r/'vlm_source_verified.json').read_text())['verified']
assert json.loads((p/'completion.json').read_text())['step']==2
assert json.loads((p/'freeze_verified.json').read_text())['frozen_unchanged']
g=json.loads((p/'gradient_verification.json').read_text())
assert all(g[k]>0 for k in ('ttg_', 'tactile_encoder','action_head.model'))
receipt=json.loads((p/'hf_archive/checkpoint-2.json').read_text())
assert receipt['status']=='verified' and receipt['local_removed_at_utc']
assert not list(p.glob('checkpoint-*'))
(r/'preflight_passed.json').write_text(json.dumps(dict(passed=True,step=2,batch=128,gradient_verification=g,archive_revision=receipt['revision']),indent=2)+'\n')
PY
printf '{"phase":"training","target_steps":200000}\n' > "$TASK_RUN_ROOT/status.json"
"$GROOT_TTG_PYTHON" -u scripts/masked_sequence/action.py --run "$TASK_RUN_ROOT/train" --batch 128 --steps 200000 --vlm "$TASK_VLM" --archive-all --save-steps 2000 --wandb-project sh5-ttg-visionkl --manifest "$TASK_RUN_ROOT/run_manifest.json" 2>&1 | tee "$TASK_RUN_ROOT/train.log"
printf '{"phase":"completed","steps":200000}\n' > "$TASK_RUN_ROOT/status.json"
