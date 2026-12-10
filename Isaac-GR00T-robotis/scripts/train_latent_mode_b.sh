#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/ttg_env.sh
export MASKED_SEQUENCE_WORK="$PWD/outputs/masked_sequence_20261120"
export TTG_SUPPORT_ROOT="$PWD/outputs/visionkl_ttg_20261125/runtime_support"
export WANDB_ENTITY=donggunkim-kyung-hee-university
export WANDB_MODE=online WANDB_LOG_MODEL=false WANDB_RESUME=never
export WANDB_RUN_ID=latent-mode-b-20261130-v1
export WANDB_DIR="$PWD/outputs/latent_mode_b_20261130"
TASK_RUN="$PWD/outputs/latent_mode_b_20261130"
trap 'code=$?; printf "{\"exit_code\":%s}\n" "$code" > "$TASK_RUN/launcher_exit.json"' EXIT
"$GROOT_TTG_PYTHON" -u scripts/masked_sequence/action.py \
  --run "$TASK_RUN/train" --batch 128 --steps 200000 \
  --latent-mode --mi-weight 0.01 --save-steps 5000 --eval-steps 5000 \
  --wandb-project sh5-latent-flow-matching \
  --vlm "$PWD/../hand_intern/sw_tuning/checkpoints/vision/task905_943_vision_kl-vlm.safetensors" \
  > "$TASK_RUN/train.log" 2>&1
