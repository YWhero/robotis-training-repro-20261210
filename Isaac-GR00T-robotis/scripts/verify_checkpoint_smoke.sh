#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/ttg_env.sh
run="$GROOT_TTG_ROOT/outputs/task905_ttg/checkpoint_disk_smoke"
"$GROOT_TTG_PYTHON" scripts/infer_task905_ttg.py --checkpoint "$run/checkpoint-3" --output "$run/standalone_inference_on.json"
"$GROOT_TTG_PYTHON" scripts/infer_task905_ttg.py --checkpoint "$run/checkpoint-3" --no-use-ttg --output "$run/standalone_inference_off.json"
cp "$run/completion.json" "$run/checkpoint_save_completion.json"
export TTG_RUN_DIR="$run" TTG_BATCH_SIZE=1 TTG_PROBE_STEPS=6 TTG_MAX_STEPS=200000 TTG_SAVE_STEPS=50000
"$GROOT_TTG_PYTHON" -u scripts/train_task905_ttg.py --resume
