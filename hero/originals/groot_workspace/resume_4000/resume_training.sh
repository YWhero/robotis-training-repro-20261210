#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$(dirname "${SCRIPT_DIR}")}"
GR00T_REPO="${GR00T_REPO:-${SCRIPT_DIR}/Isaac-GR00T}"
PYTHON_BIN="${PYTHON_BIN:-${GR00T_REPO}/.venv/bin/python}"
DATASET_PATH="${DATASET_PATH:-${1:-}}"
OUTPUT_DIR="${OUTPUT_DIR:-${PWD}/continued_training}"
NUM_GPUS="${NUM_GPUS:-2}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-48}"
MAX_STEPS="${MAX_STEPS:-20000}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"

[[ -d "${DATASET_PATH}" ]] || { echo 'Set DATASET_PATH to the same filtered training dataset.' >&2; exit 1; }
[[ "${NUM_GPUS}" == 2 ]] || { echo 'This native DeepSpeed checkpoint requires 2 GPU ranks for optimizer-state resume.' >&2; exit 1; }
[[ "${MICRO_BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] || exit 1
(( 96 % (2 * MICRO_BATCH_SIZE) == 0 )) || { echo 'MICRO_BATCH_SIZE must divide 48 to retain effective batch size 96.' >&2; exit 1; }
GRADIENT_ACCUMULATION_STEPS=$((96 / (2 * MICRO_BATCH_SIZE)))
GLOBAL_BATCH_ARGUMENT=$((2 * MICRO_BATCH_SIZE))
[[ -x "${PYTHON_BIN}" ]] || { echo "Python environment missing: ${PYTHON_BIN}" >&2; exit 1; }
[[ -f "${GR00T_REPO}/gr00t/experiment/launch_finetune.py" ]] || { echo 'Extract gr00t_training_source.tar.gz before resuming.' >&2; exit 1; }

"${PYTHON_BIN}" "${SCRIPT_DIR}/validate_resume_checkpoint.py" "${CHECKPOINT_DIR}" --dataset "${DATASET_PATH}"
mkdir -p "${OUTPUT_DIR}"
CHECKPOINT_DIR="$(cd "${CHECKPOINT_DIR}" && pwd)"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"
if [[ -e "${OUTPUT_DIR}/checkpoint-4000" ]]; then
    [[ "$(readlink -f "${OUTPUT_DIR}/checkpoint-4000")" == "${CHECKPOINT_DIR}" ]] || { echo 'Output checkpoint-4000 already exists and points elsewhere.' >&2; exit 1; }
else
    ln -s "${CHECKPOINT_DIR}" "${OUTPUT_DIR}/checkpoint-4000"
fi
export PYTHONPATH="${GR00T_REPO}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
unset HF_HUB_ENABLE_HF_TRANSFER
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
"${PYTHON_BIN}" "${SCRIPT_DIR}/patch_qwen3_vl_b300.py"
cd "${GR00T_REPO}"
exec "${PYTHON_BIN}" -m torch.distributed.run --nproc_per_node=2 --master_port="${MASTER_PORT:-29500}" \
    gr00t/experiment/launch_finetune.py \
    --base-model-path "${CHECKPOINT_DIR}" \
    --dataset-path "${DATASET_PATH}" --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "${SCRIPT_DIR}/groot_n17_modality_config_3cam_right_arm_only.py" \
    --num-gpus 2 --output-dir "${OUTPUT_DIR}" --max-steps "${MAX_STEPS}" \
    --global-batch-size "${GLOBAL_BATCH_ARGUMENT}" \
    --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}" \
    --dataloader-num-workers "${DATALOADER_NUM_WORKERS}" \
    --save-steps 1000 --save-total-limit 2 \
    --learning-rate 1e-4 --state-dropout-prob 0.1
