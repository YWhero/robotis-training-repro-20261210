#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${HERO_ROOT:?HERO_ROOT must be set}/site.sh"
hero_runtime_dirs
hero_training_environment
RUN_ROOT="${1:?run root}"
MICRO_BATCH="${2:?microbatch}"
REPO="${3:?HF repository}"
exec > >(tee -a "${RUN_ROOT}/pipeline.log") 2>&1
export CUDA_VISIBLE_DEVICES="MIG-31f5dd4e-7d1c-5856-b332-4593e15e6e2f"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1 WANDB_MODE=online
export HERO_TRAIN_DATASET="${HERO_TRAIN_DATASET:-${HERO_ROOT}/data/taskset_784_809/prepared_validated}"
export PYTHONUNBUFFERED=1
resume_args=()
if [[ -n "${HERO_RESUME_CHECKPOINT:-}" ]]; then resume_args+=(--resume "$HERO_RESUME_CHECKPOINT"); fi
if [[ -n "${HERO_DATASET_TRANSITION:-}" ]]; then resume_args+=(--dataset-transition "$HERO_DATASET_TRANSITION"); fi
status() { "${PYTHON_BIN}" -B "${SCRIPT_DIR}/status.py" "${RUN_ROOT}" "$1"; }
trap 'status failed_preserving_artifacts' ERR
status training
"${PYTHON_BIN}" -B "${SCRIPT_DIR}/train.py" --output "${RUN_ROOT}/training" \
    --micro-batch "${MICRO_BATCH}" --effective-batch 32 --max-steps 50000 --save-steps 1000 --workers 2 "${resume_args[@]}"
status publishing
for attempt in {1..12}; do
    if "${PYTHON_BIN}" -B "${SCRIPT_DIR}/publish.py" --output "${RUN_ROOT}/training" --repo "${REPO}"; then
        status complete_uploaded_and_cleaned
        exit 0
    fi
    echo "Publication attempt ${attempt} failed; retaining all artifacts and retrying in 60 seconds."
    sleep 60
done
status upload_failed_preserving_artifacts
exit 1
