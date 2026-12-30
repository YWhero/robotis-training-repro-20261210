#!/usr/bin/env bash
# Each stage uses its own version of gr00t. Never combine them on PYTHONPATH.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
export WANDB_MODE=disabled USE_WANDB=0 TOKENIZERS_PARALLELISM=false
unset HF_CHECKPOINT_REPO VLM_WEIGHTS VISION_WEIGHTS WANDB_RUN_ID

usage() {
  echo "Usage: bash run.sh {vision-check|vision|check|probe|train}"
  echo "See docs/training.md for input paths and checkpoint requirements."
}
case "${1:-}" in
  vision-check|vision)
    : "${VISION_DATA:?Set VISION_DATA to absolute, colon-separated training paths}"
    cd "$root/vision_tuning"
    export PYTHONPATH="$PWD" GROOT_VISION_TUNING=1 GROOT_GROUNDING_ONLY=0
    exec bash train.sh "$1"
    ;;
  check|probe|train)
    : "${SH5_DATA:?Set SH5_DATA to the parent of train and validation}"
    : "${GROOT_BASE:?Set GROOT_BASE to a local GR00T N1.7 snapshot}"
    : "${GROOT_COSMOS:?Set GROOT_COSMOS to a local Cosmos-Reason2-2B snapshot}"
    : "${SH5_VLM:?Set SH5_VLM to the full VLM exported by vision training}"
    for path in "$SH5_DATA" "$GROOT_BASE" "$GROOT_COSMOS" "$SH5_VLM"; do
      [[ $path == /* && -e $path ]] || { echo "Expected an existing absolute path: $path" >&2; exit 1; }
    done
    cd "$root/action_training"
    export PYTHONPATH="$PWD:$PWD/scripts"
    python3 scripts/check_data.py "$SH5_DATA"
    python3 - <<'PY'
import os
from pathlib import Path
from safetensors import safe_open
from sh5_config import config

cfg = config(Path("outputs"))
if not (cfg.model.use_ttg and cfg.model.use_tactile and cfg.model.use_latent_mode
        and cfg.model.action_horizon == 40 and cfg.model.latent_mi_weight == 0.1):
    raise ValueError("Unexpected SH5 model configuration")
for name in ("GROOT_BASE", "GROOT_COSMOS"):
    if not (Path(os.environ[name]) / "config.json").is_file():
        raise FileNotFoundError(f"{name} needs config.json")
with safe_open(os.environ["SH5_VLM"], framework="pt") as weights:
    keys = list(weights.keys())
    if not (all(k.startswith("backbone.") for k in keys)
            and any(".visual." in k for k in keys)
            and any(".language_model." in k for k in keys)):
        raise ValueError("Expected a full VLM with both visual and language weights")
print("SH5 inputs checked. Full VLM tensor matching runs when the model loads.")
PY
    [[ $1 != check ]] || exit 0
    : "${SH5_RUN:?Set SH5_RUN to a new absolute output directory}"
    [[ $SH5_RUN == /* && ! -e $SH5_RUN ]] || { echo "Choose a new absolute SH5_RUN" >&2; exit 1; }
    options=(--batch "${SH5_BATCH:-128}")
    if [[ $1 == probe ]]; then options=(--probe); fi
    exec python3 scripts/train.py --run "$SH5_RUN" --vlm "$SH5_VLM" "${options[@]}"
    ;;
  -h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
