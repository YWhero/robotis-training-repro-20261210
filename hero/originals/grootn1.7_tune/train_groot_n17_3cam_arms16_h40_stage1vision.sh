#!/usr/bin/env bash
set -euo pipefail

# GR00T N1.7 Stage-2 action training:
#   - 3 cameras: left head, left wrist, right wrist
#   - 16-D action/state: 8 left arm + 8 right arm
#   - 40-step action horizon
#   - Stage-1 visual blocks 12-24 loaded, then the complete vision tower frozen
#   - projector and diffusion/action model trained with PyTorch AdamW

TUNE_ROOT="${TUNE_ROOT:-/root/grootn1.7_tune}"
GR00T_REPO="${GR00T_REPO:-${TUNE_ROOT}/Isaac-GR00T}"
REFERENCE_WORKSPACE="${REFERENCE_WORKSPACE:-/root/groot_workspace}"
DEPENDENCY_VENV="${DEPENDENCY_VENV:-/root/Isaac-GR00T/.venv}"
PYTHON_BIN="${PYTHON_BIN:-${DEPENDENCY_VENV}/bin/python}"

DATASET_PATH="${DATASET_PATH:-${REFERENCE_WORKSPACE}/datasets/Task_000347_000433_000462_000480_90000_Pick_Up_Trash_Middle_Table_merged_lerobot}"
MODALITY_JSON_PATH="${MODALITY_JSON_PATH:-${TUNE_ROOT}/configs/modality_3cam_arms16.json}"
MODALITY_CONFIG_PATH="${MODALITY_CONFIG_PATH:-${TUNE_ROOT}/configs/groot_n17_3cam_arms16_h40_config.py}"
STAGE1_CHECKPOINT_PATH="${STAGE1_CHECKPOINT_PATH:-${TUNE_ROOT}/stage1_blocks_12_24_epoch1_step_013962.pt}"
USE_STAGE1_VISION="${USE_STAGE1_VISION:-1}"
EXPECTED_ACTION_HORIZON="${EXPECTED_ACTION_HORIZON:-40}"
OUTPUT_DIR="${OUTPUT_DIR:-${TUNE_ROOT}/checkpoints/Groot-n17-pickup-trash-3cam-arms16-h40-stage1vision}"
LOGS_DIR="${LOGS_DIR:-${TUNE_ROOT}/logs}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-nvidia/GR00T-N1.7-3B}"
BACKBONE_MODEL_NAME="${BACKBONE_MODEL_NAME:-nvidia/Cosmos-Reason2-2B}"

HARDWARE_PROFILE="${HARDWARE_PROFILE:-b300}"
NUM_GPUS="${NUM_GPUS:-auto}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
MAX_STEPS="${MAX_STEPS:-100000}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-28}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
SAVE_STEPS="${SAVE_STEPS:-10000}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
STATE_DROPOUT_PROB="${STATE_DROPOUT_PROB:-0.2}"
OPTIM="${OPTIM:-adamw_torch}"

USE_WANDB="${USE_WANDB:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-groot-n17-3cam-arms16-h40-stage1vision}"
PREPARE_DATASET="${PREPARE_DATASET:-1}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE_AUDIT="${SMOKE_AUDIT:-0}"
SKIP_FINAL_SAVE="${SKIP_FINAL_SAVE:-0}"
USE_TMUX="${USE_TMUX:-1}"
TMUX_SESSION="${TMUX_SESSION:-groot_n17_3cam_arms16_h40_stage1vision}"
LOG_FILE="${LOG_FILE:-${LOGS_DIR}/groot_n17_3cam_arms16_h40_stage1vision.log}"
MASTER_PORT="${MASTER_PORT:-29500}"

if [[ "${1:-}" == "--inside-tmux" ]]; then
    INSIDE_TMUX_LAUNCH=1
    shift
else
    INSIDE_TMUX_LAUNCH=0
fi

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
LAUNCHER="${GR00T_REPO}/gr00t/experiment/launch_finetune.py"
CHECKPOINT_VERIFIER="${TUNE_ROOT}/scripts/verify_stage1_checkpoint.py"
DATASET_PREPARER="${REFERENCE_WORKSPACE}/prepare_groot_n17_dataset.py"
QWEN_PATCHER="${REFERENCE_WORKSPACE}/patch_qwen3_vl_b300.py"

preflight_errors=0
for required_dir in "${GR00T_REPO}" "${DATASET_PATH}" "${DEPENDENCY_VENV}"; do
    if [[ ! -d "${required_dir}" ]]; then
        echo "ERROR: required directory does not exist: ${required_dir}" >&2
        preflight_errors=1
    fi
done
required_files=(
    "${PYTHON_BIN}" \
    "${LAUNCHER}" \
    "${MODALITY_JSON_PATH}" \
    "${MODALITY_CONFIG_PATH}" \
    "${DATASET_PREPARER}" \
    "${QWEN_PATCHER}"
)
if [[ "${USE_STAGE1_VISION}" == "1" ]]; then
    required_files+=("${STAGE1_CHECKPOINT_PATH}" "${CHECKPOINT_VERIFIER}")
elif [[ "${USE_STAGE1_VISION}" != "0" ]]; then
    echo "ERROR: USE_STAGE1_VISION must be 0 or 1; got '${USE_STAGE1_VISION}'." >&2
    preflight_errors=1
fi
for required_file in "${required_files[@]}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "ERROR: required file does not exist: ${required_file}" >&2
        preflight_errors=1
    fi
done
if [[ "${OPTIM}" != "adamw_torch" ]]; then
    echo "ERROR: this run is intentionally fixed to OPTIM=adamw_torch; got '${OPTIM}'." >&2
    preflight_errors=1
fi
if (( preflight_errors )); then
    exit 1
fi

export PYTHONPATH="${GR00T_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
resolved_gr00t_source="$("${PYTHON_BIN}" -c 'from pathlib import Path; import gr00t; print(Path(gr00t.__file__).resolve())')"
case "${resolved_gr00t_source}" in
    "${GR00T_REPO}"/*) ;;
    *)
        echo "ERROR: Python resolved gr00t from the wrong repository: ${resolved_gr00t_source}" >&2
        exit 1
        ;;
esac

gpu_available=1
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
    gpu_available=0
    if [[ "${DRY_RUN}" != "1" ]]; then
        echo "ERROR: nvidia-smi is not working, so GR00T training cannot use a GPU." >&2
        exit 1
    fi
    echo "WARNING: no working GPU is visible; DRY_RUN will assume one GPU."
fi

if [[ "${CUDA_VISIBLE_DEVICES}" == "all" ]]; then
    CUDA_VISIBLE_DEVICES=""
fi
if [[ "${NUM_GPUS}" == "auto" ]]; then
    if [[ -n "${CUDA_VISIBLE_DEVICES}" ]]; then
        IFS=',' read -r -a _cuda_devices <<< "${CUDA_VISIBLE_DEVICES}"
        NUM_GPUS="${#_cuda_devices[@]}"
    elif (( gpu_available )); then
        NUM_GPUS="$(nvidia-smi -L | wc -l | tr -d ' ')"
    else
        NUM_GPUS=1
    fi
fi
if ! [[ "${NUM_GPUS}" =~ ^[0-9]+$ ]] || (( NUM_GPUS < 1 )); then
    echo "ERROR: NUM_GPUS must resolve to a positive integer; got '${NUM_GPUS}'." >&2
    exit 1
fi
if (( GLOBAL_BATCH_SIZE % NUM_GPUS != 0 )); then
    adjusted_global_batch_size=$(( ((GLOBAL_BATCH_SIZE + NUM_GPUS - 1) / NUM_GPUS) * NUM_GPUS ))
    echo "WARNING: GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE} is not divisible by NUM_GPUS=${NUM_GPUS};"
    echo "         adjusting it to ${adjusted_global_batch_size}."
    GLOBAL_BATCH_SIZE="${adjusted_global_batch_size}"
fi

WANDB_ARGS=(--no-use-wandb)
if [[ "${USE_WANDB}" == "1" ]]; then
    WANDB_ARGS=(--use-wandb --wandb-project "${WANDB_PROJECT}")
fi

TRAINING_ARGS=(
    --base-model-path "${BASE_MODEL_PATH}"
    --backbone-model-name "${BACKBONE_MODEL_NAME}"
    --dataset-path "${DATASET_PATH}"
    --embodiment-tag NEW_EMBODIMENT
    --modality-config-path "${MODALITY_CONFIG_PATH}"
    --no-tune-llm
    --no-tune-visual
    --tune-projector
    --tune-diffusion-model
    --optim adamw_torch
    --num-gpus "${NUM_GPUS}"
    --output-dir "${OUTPUT_DIR}"
    --max-steps "${MAX_STEPS}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}"
    --dataloader-num-workers "${DATALOADER_NUM_WORKERS}"
    --save-steps "${SAVE_STEPS}"
    --save-total-limit "${SAVE_TOTAL_LIMIT}"
    --learning-rate "${LEARNING_RATE}"
    --weight-decay "${WEIGHT_DECAY}"
    --warmup-ratio "${WARMUP_RATIO}"
    --state-dropout-prob "${STATE_DROPOUT_PROB}"
    "${WANDB_ARGS[@]}"
)
if [[ "${USE_STAGE1_VISION}" == "1" ]]; then
    TRAINING_ARGS+=(--stage1-grounding-checkpoint "${STAGE1_CHECKPOINT_PATH}")
fi

echo "GR00T N1.7 action training"
echo "  Hardware profile: ${HARDWARE_PROFILE}"
echo "  Source repo: ${GR00T_REPO}"
echo "  Python deps: ${PYTHON_BIN}"
echo "  Dataset: ${DATASET_PATH}"
echo "  Cameras: cam_left_head, cam_left_wrist, cam_right_wrist"
echo "  Action/state: arm_left[0:8] + arm_right[8:16] = 16-D"
echo "  Action target: ${EXPECTED_ACTION_HORIZON} x 16 active values (internally padded to [B, 40, 132] and masked)"
if [[ "${USE_STAGE1_VISION}" == "1" ]]; then
    echo "  Vision initialization: Stage-1 blocks from ${STAGE1_CHECKPOINT_PATH}"
else
    echo "  Vision initialization: original base-model weights"
fi
echo "  Vision tower: frozen during action training"
echo "  Trainable: projector + diffusion/action model"
echo "  Optimizer: adamw_torch"
echo "  GPUs: ${NUM_GPUS} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all})"
echo "  Global/per-device batch: ${GLOBAL_BATCH_SIZE}/$(( GLOBAL_BATCH_SIZE / NUM_GPUS ))"
echo "  Steps/LR: ${MAX_STEPS}/${LEARNING_RATE}"
echo "  Output: ${OUTPUT_DIR}"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN=1; no dataset or training state was changed."
    printf 'Training command:'
    printf ' %q' "${PYTHON_BIN}" "${LAUNCHER}" "${TRAINING_ARGS[@]}"
    printf '\n'
    exit 0
fi

if [[ "${USE_TMUX}" == "1" && "${INSIDE_TMUX_LAUNCH}" == "0" && -z "${TMUX:-}" ]]; then
    mkdir -p "${LOGS_DIR}"
    if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
        echo "tmux session '${TMUX_SESSION}' already exists."
        echo "Attach with: tmux attach -t ${TMUX_SESSION}"
        exit 0
    fi

    # A long-lived tmux server keeps the environment from the process that
    # created it. Pass every resolved run setting explicitly so independent
    # experiments cannot inherit another session's output path or model init.
    tmux_environment=(
        TUNE_ROOT GR00T_REPO REFERENCE_WORKSPACE DEPENDENCY_VENV PYTHON_BIN
        DATASET_PATH MODALITY_JSON_PATH MODALITY_CONFIG_PATH
        STAGE1_CHECKPOINT_PATH USE_STAGE1_VISION EXPECTED_ACTION_HORIZON
        OUTPUT_DIR LOGS_DIR BASE_MODEL_PATH BACKBONE_MODEL_NAME
        HARDWARE_PROFILE NUM_GPUS CUDA_VISIBLE_DEVICES MAX_STEPS
        GLOBAL_BATCH_SIZE GRADIENT_ACCUMULATION_STEPS DATALOADER_NUM_WORKERS
        SAVE_STEPS SAVE_TOTAL_LIMIT LEARNING_RATE WEIGHT_DECAY WARMUP_RATIO
        STATE_DROPOUT_PROB OPTIM USE_WANDB WANDB_PROJECT PREPARE_DATASET
        DRY_RUN SMOKE_AUDIT SKIP_FINAL_SAVE USE_TMUX TMUX_SESSION LOG_FILE
        MASTER_PORT
    )
    tmux_environment_args=()
    for variable_name in "${tmux_environment[@]}"; do
        tmux_environment_args+=(-e "${variable_name}=${!variable_name}")
    done

    tmux new-session -d -s "${TMUX_SESSION}" "${tmux_environment_args[@]}" \
        "cd '${TUNE_ROOT}' && '${SCRIPT_PATH}' --inside-tmux 2>&1 | tee -a '${LOG_FILE}'"
    echo "Started training in tmux session '${TMUX_SESSION}'."
    echo "Attach with: tmux attach -t ${TMUX_SESSION}"
    echo "Log file: ${LOG_FILE}"
    exit 0
fi

mkdir -p "${OUTPUT_DIR}" "${LOGS_DIR}"

if [[ "${USE_STAGE1_VISION}" == "1" ]]; then
    "${PYTHON_BIN}" "${CHECKPOINT_VERIFIER}" "${STAGE1_CHECKPOINT_PATH}" \
        --first-block 12 \
        --last-block 24
fi

if [[ "${PREPARE_DATASET}" == "1" ]]; then
    "${PYTHON_BIN}" "${DATASET_PREPARER}" \
        --workspace "${REFERENCE_WORKSPACE}" \
        --repo "${GR00T_REPO}" \
        --dataset "${DATASET_PATH}" \
        --config "${MODALITY_CONFIG_PATH}" \
        --modality "${MODALITY_JSON_PATH}"
fi

"${PYTHON_BIN}" "${QWEN_PATCHER}"
cp "${MODALITY_JSON_PATH}" "${DATASET_PATH}/meta/modality.json"

if [[ -n "${CUDA_VISIBLE_DEVICES}" ]]; then
    export CUDA_VISIBLE_DEVICES
else
    unset CUDA_VISIBLE_DEVICES
fi
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export LOGURU_LEVEL="${LOGURU_LEVEL:-INFO}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export GROOT_SMOKE_AUDIT="${SMOKE_AUDIT}"
export GROOT_EXPECTED_ACTION_HORIZON="${EXPECTED_ACTION_HORIZON}"
export GROOT_SKIP_FINAL_SAVE="${SKIP_FINAL_SAVE}"

cd "${GR00T_REPO}"
if (( NUM_GPUS > 1 )); then
    exec "${PYTHON_BIN}" -m torch.distributed.run \
        --nproc_per_node="${NUM_GPUS}" \
        --master_port="${MASTER_PORT}" \
        "${LAUNCHER}" \
        "${TRAINING_ARGS[@]}"
else
    exec "${PYTHON_BIN}" "${LAUNCHER}" "${TRAINING_ARGS[@]}"
fi
