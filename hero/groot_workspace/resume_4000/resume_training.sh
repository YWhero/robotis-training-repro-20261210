#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../hero_env.sh"
case "${1:-}" in
    --help|-h)
        echo 'Usage: CHECKPOINT_DIR=/path/checkpoint-4000 DATASET_PATH=/path/dataset resume_training.sh [--dry-run]'
        echo 'Optimizer-state resume requires the original native DeepSpeed checkpoint, the same filtered dataset, and 2 CUDA ranks.'
        echo 'Checkpoint weights and datasets are excluded from this migration; supply them separately.'
        exit 0 ;;
    --dry-run) DRY_RUN=1 ;;
    '') DRY_RUN="${DRY_RUN:-0}" ;;
    *) DATASET_PATH="${DATASET_PATH:-$1}"; DRY_RUN="${DRY_RUN:-0}" ;;
esac
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
DATASET_PATH="${DATASET_PATH:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE_DIR}/checkpoints/continued_training}"
NUM_GPUS="${NUM_GPUS:-2}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-48}"
MAX_STEPS="${MAX_STEPS:-20000}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
[[ -n "${CHECKPOINT_DIR}" && -n "${DATASET_PATH}" ]] || { echo 'ERROR: supply CHECKPOINT_DIR and DATASET_PATH (both excluded from payload).' >&2; exit 1; }
hero_validate_runtime_paths
hero_assert_write_path OUTPUT_DIR "${OUTPUT_DIR}"
hero_validate_dataset_metadata "${DATASET_PATH}"
[[ "${NUM_GPUS}" == 2 ]] || { echo 'ERROR: this native DeepSpeed checkpoint requires 2 GPU ranks for optimizer-state resume.' >&2; exit 1; }
[[ "${MICRO_BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] || exit 2
(( 96 % (2 * MICRO_BATCH_SIZE) == 0 )) || { echo 'ERROR: MICRO_BATCH_SIZE must divide 48 to retain effective batch size 96.' >&2; exit 1; }
GRADIENT_ACCUMULATION_STEPS=$((96 / (2 * MICRO_BATCH_SIZE)))
GLOBAL_BATCH_ARGUMENT=$((2 * MICRO_BATCH_SIZE))
command=("${PYTHON_BIN}" -m torch.distributed.run --nproc_per_node=2 "--master_port=${MASTER_PORT:-29500}"
    "${GR00T_REPO}/gr00t/experiment/launch_finetune.py" --base-model-path "${CHECKPOINT_DIR}"
    --dataset-path "${DATASET_PATH}" --embodiment-tag NEW_EMBODIMENT
    --modality-config-path "${SCRIPT_DIR}/groot_n17_modality_config_3cam_right_arm_only.py"
    --num-gpus 2 --output-dir "${OUTPUT_DIR}" --max-steps "${MAX_STEPS}"
    --global-batch-size "${GLOBAL_BATCH_ARGUMENT}" --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}"
    --dataloader-num-workers "${DATALOADER_NUM_WORKERS}" --save-steps 1000 --save-total-limit 2
    --learning-rate 1e-4 --state-dropout-prob 0.1)
if [[ "${DRY_RUN}" == 1 ]]; then
    hero_print_command "${PYTHON_BIN}" "${SCRIPT_DIR}/validate_resume_checkpoint.py" "${CHECKPOINT_DIR}" --dataset "${DATASET_PATH}"
    hero_print_command "${command[@]}"
    exit 0
fi
[[ -d "${CHECKPOINT_DIR}" && -d "${DATASET_PATH}" && -x "${PYTHON_BIN}" ]] || {
    echo 'ERROR: checkpoint, dataset, or restored Python environment is missing.' >&2; exit 1;
}
hero_runtime_dirs
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
hero_training_environment
"${PYTHON_BIN}" "${SCRIPT_DIR}/validate_resume_checkpoint.py" "${CHECKPOINT_DIR}" --dataset "${DATASET_PATH}"
mkdir -p "${OUTPUT_DIR}"
CHECKPOINT_DIR="$(cd "${CHECKPOINT_DIR}" && pwd)"
if [[ -e "${OUTPUT_DIR}/checkpoint-4000" ]]; then
    [[ "$(readlink -f "${OUTPUT_DIR}/checkpoint-4000")" == "${CHECKPOINT_DIR}" ]] || {
        echo 'ERROR: output checkpoint-4000 already points elsewhere.' >&2; exit 1;
    }
else
    ln -s "${CHECKPOINT_DIR}" "${OUTPUT_DIR}/checkpoint-4000"
fi
"${PYTHON_BIN}" "${WORKSPACE_DIR}/patch_qwen3_vl_b300.py"
cd "${GR00T_REPO}"
exec "${command[@]}"
