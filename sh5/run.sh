#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
vision="$root/hand_intern/sw_tuning"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 WANDB_MODE=disabled
export HF_CHECKPOINT_REPO="" USE_WANDB=0 TOKENIZERS_PARALLELISM=false
unset VLM_WEIGHTS VISION_WEIGHTS WANDB_RUN_ID
case "${1:-}" in
  vision-check|vision)
    : "${VISION_DATA:?Set VISION_DATA to absolute, colon-separated training dataset paths}"
    : "${VISION_NAME:?Set an unused vision run name}"
    export TUNING_RUNTIME=conda GROOT_VISION_TUNING=1 RESUME=0 PYTHONPATH="$vision/Isaac-GR00T"
    export MAX_STEPS=1000 SAVE_STEPS=500 GLOBAL_BATCH_SIZE=8 GRADIENT_ACCUMULATION_STEPS=8
    export LEARNING_RATE=1e-5 BASE_MODEL_PATH=nvidia/GR00T-N1.7-3B
    export ALLOW_LEGACY_MASKS="${ALLOW_LEGACY_MASKS:-0}"
    args=(vision --dataset "$VISION_DATA" --name "$VISION_NAME")
    [[ $1 != vision-check ]] || args+=(--check)
    cd "$vision"
    exec python3 tools/pipeline.py "${args[@]}"
    ;;
  check|probe|train)
    : "${SH5_DATA:?Set SH5_DATA to the absolute parent of train and validation}"
    : "${SH5_TRAINER:?Prepare an isolated source tree first}"
    : "${GROOT_BASE:?Set GROOT_BASE to a local N1.7 snapshot}"
    : "${GROOT_COSMOS:?Set GROOT_COSMOS to the local Cosmos snapshot}"
    : "${SH5_VLM:?Set SH5_VLM to the full VLM overlay}"
    for path in "$SH5_DATA" "$SH5_TRAINER" "$GROOT_BASE" "$GROOT_COSMOS" "$SH5_VLM"; do
      [[ $path == /* && -e $path ]] || { echo "Expected an existing absolute path: $path" >&2; exit 1; }
    done
    python3 "$root/sh5/check_data.py" "$SH5_DATA"
    export PYTHONPATH="$SH5_TRAINER:$SH5_TRAINER/scripts/masked_sequence:$SH5_TRAINER/scripts"
    export TTG_SUPPORT_ROOT="$SH5_TRAINER/outputs/visionkl_ttg_20261125/runtime_support"
    cd "$SH5_TRAINER"
    python3 - <<'PY'
import os
from pathlib import Path
from safetensors import safe_open
from train_task905_ttg import config
cfg = config(True)
assert cfg.model.use_ttg and cfg.model.use_tactile and cfg.model.action_horizon == 40
assert cfg.data.modality_configs["new_embodiment"]["video"].modality_keys == ["cam_left_head","cam_left_wrist","cam_right_wrist"]
for name in ("GROOT_BASE", "GROOT_COSMOS"):
    assert (Path(os.environ[name]) / "config.json").is_file(), name
with safe_open(os.environ["SH5_VLM"],framework="pt") as weights:
    keys = list(weights.keys())
    assert keys and all(k.startswith("backbone.") for k in keys)
    assert any(".visual." in k for k in keys) and any(".language_model." in k for k in keys)
PY
    [[ $1 != check ]] || exit 0
    : "${SH5_RUN:?Choose a new absolute output directory}"
    [[ $SH5_RUN == /* && ! -e $SH5_RUN ]] || { echo "Output must be a new absolute path" >&2; exit 1; }
    args=(--steps 35000 --batch 128 --save-steps 5000 --eval-steps 5000)
    if [[ $1 == probe ]]; then args=(--probe --steps 1 --batch 1 --save-steps 1 --eval-steps 1); fi
    exec python3 scripts/masked_sequence/action.py --run "$SH5_RUN" --base "$GROOT_BASE" \
      --vlm "$SH5_VLM" --latent-mode --mi-weight 0.1 --keep-latest-best "${args[@]}"
    ;;
  *) echo 'Usage: bash sh5/run.sh vision-check|vision|check|probe|train' >&2; exit 2;;
esac
