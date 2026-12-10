#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# User configuration
# Edit the values in this block, then run:
#   cd /root/groot_workspace
#   ./train_groot_n17.sh
# ==============================================================================

WORKSPACE_DIR="${WORKSPACE_DIR:-/root/groot_workspace}"
GR00T_REPO="${GR00T_REPO:-/root/Isaac-GR00T}"
CONDA_BASE="${CONDA_BASE:-/root/miniconda3}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-groot-n17}"

DATASET_PATH="${WORKSPACE_DIR}/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered"
MODALITY_JSON_PATH="${WORKSPACE_DIR}/modality_3cam_right_arm_only.json"
MODALITY_CONFIG_PATH="${WORKSPACE_DIR}/groot_n17_modality_config_3cam_right_arm_only.py"
OUTPUT_DIR="${WORKSPACE_DIR}/checkpoints/Groot-n17-PaperTowelRoll-Tasks726-729-RightArmOnly-Filtered"
LOGS_DIR="${WORKSPACE_DIR}/logs"

BASE_MODEL_PATH="nvidia/GR00T-N1.7-3B"
VLM_BACKBONE_CHECKPOINT_PATH="${VLM_BACKBONE_CHECKPOINT_PATH:-}"

# B300 profile:
# - NUM_GPUS=auto uses every GPU visible to the process.
# - Leave CUDA_VISIBLE_DEVICES empty for all GPUs, or set e.g. "0" / "0,1".
# - B300 has enough VRAM for a larger default batch than the old RTX PRO 6000
#   diagnostic profile; reduce GLOBAL_BATCH_SIZE if you hit OOM.
HARDWARE_PROFILE="b300"
NUM_GPUS="${NUM_GPUS:-auto}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
MAX_STEPS=20000
GLOBAL_BATCH_SIZE=96
DATALOADER_NUM_WORKERS=8
SAVE_STEPS=10000

SAVE_TOTAL_LIMIT=1
LEARNING_RATE="1e-4"
STATE_DROPOUT_PROB="0.1"

USE_WANDB=0
WANDB_PROJECT="groot-n17"

# tmux keeps training alive after SSH or terminal disconnects.
USE_TMUX=1
TMUX_SESSION="groot_n17_726_729_right_arm_only_train"

# ==============================================================================

if [[ "${1:-}" == "--inside-tmux" ]]; then
    INSIDE_TMUX_LAUNCH=1
    shift
else
    INSIDE_TMUX_LAUNCH=0
fi

if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
    # tmux starts a fresh non-interactive shell, so activate the training env here.
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV_NAME}"
else
    export PATH="${CONDA_BASE}/envs/${CONDA_ENV_NAME}/bin:${CONDA_BASE}/bin:${PATH}"
fi

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

preflight_errors=0
if [[ ! -d "${GR00T_REPO}" ]]; then
    echo "ERROR: GR00T repo does not exist: ${GR00T_REPO}" >&2
    preflight_errors=1
fi
if [[ ! -d "${DATASET_PATH}" ]]; then
    echo "ERROR: dataset does not exist: ${DATASET_PATH}" >&2
    preflight_errors=1
fi
if [[ ! -f "${MODALITY_JSON_PATH}" ]]; then
    echo "ERROR: modality JSON does not exist: ${MODALITY_JSON_PATH}" >&2
    preflight_errors=1
fi
if [[ ! -f "${MODALITY_CONFIG_PATH}" ]]; then
    echo "ERROR: modality config does not exist: ${MODALITY_CONFIG_PATH}" >&2
    preflight_errors=1
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is not available after activating conda env '${CONDA_ENV_NAME}'." >&2
    echo "       Expected it at: ${CONDA_BASE}/envs/${CONDA_ENV_NAME}/bin/uv" >&2
    preflight_errors=1
fi
if [[ -n "${VLM_BACKBONE_CHECKPOINT_PATH:-}" && ! -d "${VLM_BACKBONE_CHECKPOINT_PATH}" ]]; then
    echo "ERROR: VLM_BACKBONE_CHECKPOINT_PATH does not exist: ${VLM_BACKBONE_CHECKPOINT_PATH}" >&2
    exit 1
fi
if (( preflight_errors )); then
    exit 1
fi

if [[ "${USE_TMUX}" == "1" && "${INSIDE_TMUX_LAUNCH}" == "0" && -z "${TMUX:-}" ]]; then
    mkdir -p "${LOGS_DIR}"
    if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
        echo "tmux session '${TMUX_SESSION}' already exists."
        echo "Attach with: tmux attach -t ${TMUX_SESSION}"
        exit 0
    fi

    tmux new-session -d -s "${TMUX_SESSION}" "cd '${WORKSPACE_DIR}' && '${SCRIPT_PATH}' --inside-tmux 2>&1 | tee -a '${LOGS_DIR}/groot_n17_726_729_right_arm_only_filtered_train.log'"
    echo "Started GR00T training in tmux session '${TMUX_SESSION}'."
    echo "Attach with: tmux attach -t ${TMUX_SESSION}"
    echo "Log file: ${LOGS_DIR}/groot_n17_726_729_right_arm_only_filtered_train.log"
    exit 0
fi

mkdir -p "${OUTPUT_DIR}" "${LOGS_DIR}"

cd "${GR00T_REPO}"

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi is not working, so GR00T training cannot use a GPU on this instance." >&2
    echo "       Fix the Verda GPU/driver assignment first, then rerun this script." >&2
    exit 1
fi

if [[ "${CUDA_VISIBLE_DEVICES}" == "all" ]]; then
    CUDA_VISIBLE_DEVICES=""
fi

if [[ "${NUM_GPUS}" == "auto" ]]; then
    if [[ -n "${CUDA_VISIBLE_DEVICES}" ]]; then
        IFS=',' read -r -a _cuda_devices <<< "${CUDA_VISIBLE_DEVICES}"
        NUM_GPUS="${#_cuda_devices[@]}"
    else
        NUM_GPUS="$(nvidia-smi -L | wc -l | tr -d ' ')"
    fi
fi

if ! [[ "${NUM_GPUS}" =~ ^[0-9]+$ ]] || [[ "${NUM_GPUS}" -lt 1 ]]; then
    echo "ERROR: NUM_GPUS must resolve to a positive integer; got '${NUM_GPUS}'." >&2
    exit 1
fi

if (( GLOBAL_BATCH_SIZE % NUM_GPUS != 0 )); then
    ADJUSTED_GLOBAL_BATCH_SIZE=$(( ((GLOBAL_BATCH_SIZE + NUM_GPUS - 1) / NUM_GPUS) * NUM_GPUS ))
    echo "WARNING: GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE} is not divisible by NUM_GPUS=${NUM_GPUS};"
    echo "         adjusting to ${ADJUSTED_GLOBAL_BATCH_SIZE}."
    GLOBAL_BATCH_SIZE="${ADJUSTED_GLOBAL_BATCH_SIZE}"
fi

uv run --offline python "${WORKSPACE_DIR}/prepare_groot_n17_dataset.py" \
    --workspace "${WORKSPACE_DIR}" \
    --repo "${GR00T_REPO}" \
    --dataset "${DATASET_PATH}" \
    --config "${MODALITY_CONFIG_PATH}" \
    --modality "${MODALITY_JSON_PATH}"

uv run --offline --no-sync python "${WORKSPACE_DIR}/patch_qwen3_vl_b300.py"

# Keep the dataset-side modality metadata aligned with the selected training config.
cp "${MODALITY_JSON_PATH}" "${DATASET_PATH}/meta/modality.json"

if [[ -n "${CUDA_VISIBLE_DEVICES}" ]]; then
    export CUDA_VISIBLE_DEVICES
else
    unset CUDA_VISIBLE_DEVICES
fi
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
# The host shell may advertise hf_transfer even though that optional package
# is not installed.  Use the supported Hugging Face/Xet download path.
unset HF_HUB_ENABLE_HF_TRANSFER
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export LOGURU_LEVEL="${LOGURU_LEVEL:-INFO}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# This host exposes the two B300 workers as separate NCCL nodes.  Match the
# known-good Tasks 730/732/733 run and avoid the P2P/SHM initialization stall.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"

WANDB_ARGS=()
if [[ "${USE_WANDB:-0}" == "1" ]]; then
    WANDB_ARGS+=(--use-wandb --wandb-project "${WANDB_PROJECT}")
fi

VLM_BACKBONE_ARGS=()
if [[ -n "${VLM_BACKBONE_CHECKPOINT_PATH:-}" ]]; then
    VLM_BACKBONE_ARGS+=(--vlm-backbone-checkpoint-path "${VLM_BACKBONE_CHECKPOINT_PATH}")
fi

echo "GR00T N1.7 training profile: ${HARDWARE_PROFILE}"
echo "  Conda env: ${CONDA_ENV_NAME} ($(command -v python))"
echo "  GPUs: ${NUM_GPUS} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all})"
echo "  Global batch size: ${GLOBAL_BATCH_SIZE}"
echo "  Per-device batch size: $(( GLOBAL_BATCH_SIZE / NUM_GPUS ))"
echo "  Dataloader workers: ${DATALOADER_NUM_WORKERS}"
echo "  Base model: ${BASE_MODEL_PATH}"
if [[ "${#VLM_BACKBONE_ARGS[@]}" -gt 0 ]]; then
    echo "  VLM backbone override: ${VLM_BACKBONE_CHECKPOINT_PATH}"
else
    echo "  VLM backbone override: disabled; using base model VLM"
fi
echo "  Output: ${OUTPUT_DIR}"

if [[ "${NUM_GPUS}" -gt 1 ]]; then
    uv run --offline --no-sync torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT:-29500}" \
        gr00t/experiment/launch_finetune.py \
        --base-model-path "${BASE_MODEL_PATH}" \
        "${VLM_BACKBONE_ARGS[@]}" \
        --dataset-path "${DATASET_PATH}" \
        --embodiment-tag NEW_EMBODIMENT \
        --modality-config-path "${MODALITY_CONFIG_PATH}" \
        --num-gpus "${NUM_GPUS}" \
        --output-dir "${OUTPUT_DIR}" \
        --max-steps "${MAX_STEPS}" \
        --global-batch-size "${GLOBAL_BATCH_SIZE}" \
        --dataloader-num-workers "${DATALOADER_NUM_WORKERS}" \
        --save-steps "${SAVE_STEPS}" \
        --save-total-limit "${SAVE_TOTAL_LIMIT}" \
        --learning-rate "${LEARNING_RATE}" \
        --state-dropout-prob "${STATE_DROPOUT_PROB}" \
        "${WANDB_ARGS[@]}"
else
    uv run --offline --no-sync python gr00t/experiment/launch_finetune.py \
        --base-model-path "${BASE_MODEL_PATH}" \
        "${VLM_BACKBONE_ARGS[@]}" \
        --dataset-path "${DATASET_PATH}" \
        --embodiment-tag NEW_EMBODIMENT \
        --modality-config-path "${MODALITY_CONFIG_PATH}" \
        --num-gpus "${NUM_GPUS}" \
        --output-dir "${OUTPUT_DIR}" \
        --max-steps "${MAX_STEPS}" \
        --global-batch-size "${GLOBAL_BATCH_SIZE}" \
        --dataloader-num-workers "${DATALOADER_NUM_WORKERS}" \
        --save-steps "${SAVE_STEPS}" \
        --save-total-limit "${SAVE_TOTAL_LIMIT}" \
        --learning-rate "${LEARNING_RATE}" \
        --state-dropout-prob "${STATE_DROPOUT_PROB}" \
        "${WANDB_ARGS[@]}"
fi
