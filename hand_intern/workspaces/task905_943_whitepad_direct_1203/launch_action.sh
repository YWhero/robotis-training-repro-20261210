#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$workspace/../../../Isaac-GR00T-robotis" && pwd)"
cd "$repo"
source scripts/ttg_env.sh

export MASKED_SEQUENCE_WORK="$workspace/inputs"
export TTG_SUPPORT_ROOT="$repo/outputs/visionkl_ttg_20261125/runtime_support"
export WANDB_ENTITY=donggunkim-kyung-hee-university
export WANDB_MODE=online WANDB_LOG_MODEL=false WANDB_RESUME=never
export WANDB_RUN_ID=whitepad-direct-mi01-35k-20261203
# GR00T/Cosmos still load from pinned local snapshots. The archive needs Hub HTTP.
export HF_HUB_OFFLINE=0
run="$workspace/runs/whitepad_direct_mi01_35k_20261203"
vlm="$workspace/inputs/whitepad_pad_only_vlm.safetensors"
manifest="$workspace/action_archive_manifest.json"

command=(
    "$GROOT_TTG_PYTHON" -u scripts/masked_sequence/action.py
    --run "$run/train" --batch 128 --steps 35000 --archive-all
    --archive-milestone-steps 10000 --manifest "$manifest"
    --latent-mode --mi-weight 0.1 --attention-grounding
    --save-steps 5000 --eval-steps 5000
    --wandb-project sh5-latent-flow-matching --vlm "$vlm"
)
if [[ "${1:-}" == --print-command ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
if (( $# != 0 )); then
    printf 'Usage: %s [--print-command]\n' "$0" >&2
    exit 2
fi
test -s "$manifest"
mapfile -t destination < <(python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(d["archive"]["repo_id"])
print(d["archive"]["visibility"])
' "$manifest")
export HF_CHECKPOINT_REPO="${destination[0]}" HF_CHECKPOINT_VISIBILITY="${destination[1]}"
export HF_CHECKPOINT_TOKEN_NAME=ROBOTIS_Dongyun
mkdir -- "$run"
export WANDB_DIR="$run"
trap 'code=$?; printf "{\"exit_code\":%s}\n" "$code" > "$run/launcher_exit.json"' EXIT
"${command[@]}" > "$run/train.log" 2>&1
