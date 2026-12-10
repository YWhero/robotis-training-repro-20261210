#!/usr/bin/env bash
set -euo pipefail
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/Isaac-GR00T-ttg
source scripts/ttg_env.sh
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1
export HF_CHECKPOINT_REPO=RobotisSW/Task905-943-GR00T-VisionKL-TTG-20261125 HF_CHECKPOINT_TOKEN_NAME=sw
export HF_XET_CACHE=/tmp/ttg_visionkl_20261125_xet HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export WANDB_ENTITY=donggunkim-kyung-hee-university WANDB_MODE=online WANDB_LOG_MODEL=false
export WANDB_RUN_ID=visionkl1000-ttg200k-20261125 WANDB_RESUME=must
export WANDB_DIR="$PWD/outputs/visionkl_ttg_20261125" TTG_SUPPORT_ROOT="$PWD/outputs/visionkl_ttg_20261125/runtime_support"
export MASKED_SEQUENCE_WORK="$PWD/outputs/masked_sequence_20261120"
TASK_RUN_ROOT="$PWD/outputs/visionkl_ttg_20261125"
trap 'printf "{\"phase\":\"exited\",\"exit_code\":%s}\n" "$?" > "$TASK_RUN_ROOT/launcher_exit.json"' EXIT
"$GROOT_TTG_PYTHON" -u scripts/masked_sequence/action.py --run "$TASK_RUN_ROOT/train" --batch 128 --steps 200000 --resume-from "$TASK_RUN_ROOT/resume_staging/checkpoint-20000" --archive-all --save-steps 20000 --eval-steps 2000 --keep-best --wandb-project sh5-ttg-visionkl --manifest "$TASK_RUN_ROOT/run_manifest.json" 2>&1 | tee -a "$TASK_RUN_ROOT/train.log"
printf '{"phase":"completed","steps":200000,"save_steps":20000,"evaluation_steps":2000,"keep_best":1}\n' > "$TASK_RUN_ROOT/status.json"
