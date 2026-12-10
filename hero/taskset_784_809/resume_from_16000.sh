#!/usr/bin/env bash
# Resume the recovered-809 run after the 2026-10-16 MIG reassignment.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${SCRIPT_DIR}/../site.sh"
hero_runtime_dirs
hero_training_environment

RUN_ROOT="${HERO_ROOT}/groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k"
CODE="${RUN_ROOT}/code_recovered_809"
CHECKPOINT="${RUN_ROOT}/training/checkpoint-16000"

# The container exposes one assigned MIG as device 0. Its UUID changed after reboot.
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1 WANDB_MODE=online
export HERO_TRAIN_DATASET="${HERO_ROOT}/data/taskset_784_809/prepared_recovered"
export PYTHONUNBUFFERED=1

exec 9>"${RUN_ROOT}/resume.lock"
flock -n 9 || { echo "Another resume pipeline holds ${RUN_ROOT}/resume.lock" >&2; exit 1; }
exec > >(tee -a "${RUN_ROOT}/pipeline.log") 2>&1

status() { "${PYTHON_BIN}" -B "${CODE}/status.py" "${RUN_ROOT}" "$1"; }
trap 'status failed_preserving_artifacts' ERR

status training
"${PYTHON_BIN}" -B "${CODE}/train.py" --output "${RUN_ROOT}/training" \
    --resume "${CHECKPOINT}" --micro-batch 4 --effective-batch 32 \
    --max-steps 50000 --save-steps 1000 --workers 1

status training_complete_awaiting_publication
