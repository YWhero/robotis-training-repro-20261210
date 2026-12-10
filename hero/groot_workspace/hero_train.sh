#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/hero_env.sh"

usage() {
    cat <<'EOF'
Usage: ./train_groot_n17*.sh [--dry-run] [--inside-tmux]
       ./hero_train.sh --help
Set DATASET_PATH to your new-server dataset. Optional overrides:
  HERO_ROOT, PYTHON_BIN, GR00T_REPO, BASE_MODEL_PATH, OUTPUT_DIR, LOGS_DIR
  NUM_GPUS=1, CUDA_VISIBLE_DEVICES=<assigned GPU/MIG UUID>, GLOBAL_BATCH_SIZE
  MAX_STEPS, SAVE_STEPS, SAVE_TOTAL_LIMIT, DATALOADER_NUM_WORKERS, USE_TMUX=0
  VLM_BACKBONE_CHECKPOINT_PATH, REQUIRE_VLM_BACKBONE, USE_WANDB
Tune variants also accept REPO_ROOT (in their wrapper), STAGE1_CHECKPOINT_PATH,
  GRADIENT_ACCUMULATION_STEPS, WEIGHT_DECAY, WARMUP_RATIO, BACKBONE_MODEL_NAME.
--dry-run only prints resolved settings and commands; no directories, imports,
GPU checks, dataset edits, downloads, or training are performed.
Default batch sizes retain the old experiments. B200 MIG memory capacity has
not been validated; select the allocated device and adjust the batch yourself.
DATASET_PATH and writable metadata, outputs, logs and caches must be inside
HERO_ROOT. Dataset preparation updates private metadata. External videos/data
can be linked beneath that private dataset root as read-only inputs.
EOF
}

DRY_RUN="${DRY_RUN:-0}"
INSIDE_TMUX_LAUNCH=0
for arg in "$@"; do
    case "${arg}" in
        --help|-h) usage; exit 0 ;;
        --dry-run) DRY_RUN=1 ;;
        --inside-tmux) INSIDE_TMUX_LAUNCH=1 ;;
        *) printf 'ERROR: unknown argument: %s\n' "${arg}" >&2; exit 2 ;;
    esac
done

HERO_TRAIN_PROFILE="${HERO_TRAIN_PROFILE:-right_arm_730}"
USE_TUNE=0
USE_STAGE1_VISION="${USE_STAGE1_VISION:-1}"
EXPECTED_ACTION_HORIZON="${EXPECTED_ACTION_HORIZON:-40}"
case "${HERO_TRAIN_PROFILE}" in
    right_arm_730)
        DEFAULT_DATASET="${WORKSPACE_DIR}/datasets/Task_000730_000732_000733_Place_PaperTowelRoll_On_Holder_lerobot"
        DEFAULT_OUTPUT="Groot-n17-PaperTowelRoll-Tasks730-732-733-RightArmOnly"
        DEFAULT_CONFIG="${WORKSPACE_DIR}/groot_n17_modality_config_3cam_right_arm_only.py"
        DEFAULT_MODALITY="${WORKSPACE_DIR}/modality_3cam_right_arm_only.json"
        DEFAULT_BATCH=96 DEFAULT_STEPS=20000 DEFAULT_SAVE_STEPS=10000 DEFAULT_LIMIT=1 DEFAULT_DROPOUT=0.1
        DEFAULT_SESSION="groot_n17_right_arm_only_train"
        DEFAULT_WANDB="groot-n17"
        REQUIRE_VLM_BACKBONE="${REQUIRE_VLM_BACKBONE:-1}"
        ;;
    right_arm_726)
        DEFAULT_DATASET="${WORKSPACE_DIR}/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered"
        DEFAULT_OUTPUT="Groot-n17-PaperTowelRoll-Tasks726-729-RightArmOnly-Filtered"
        DEFAULT_CONFIG="${WORKSPACE_DIR}/groot_n17_modality_config_3cam_right_arm_only.py"
        DEFAULT_MODALITY="${WORKSPACE_DIR}/modality_3cam_right_arm_only.json"
        DEFAULT_BATCH=96 DEFAULT_STEPS=20000 DEFAULT_SAVE_STEPS=10000 DEFAULT_LIMIT=1 DEFAULT_DROPOUT=0.1
        DEFAULT_SESSION="groot_n17_726_729_right_arm_only_train"
        DEFAULT_WANDB="groot-n17"
        REQUIRE_VLM_BACKBONE="${REQUIRE_VLM_BACKBONE:-1}"
        export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
        ;;
    three_cam)
        DEFAULT_DATASET="${WORKSPACE_DIR}/datasets/Task_000347_000433_000462_000480_90000_Pick_Up_Trash_Middle_Table_merged_lerobot"
        DEFAULT_OUTPUT="Groot-n17-pickup_trash_MiddleTable-3cam"
        DEFAULT_CONFIG="${WORKSPACE_DIR}/groot_n17_modality_config_3cam.py"
        DEFAULT_MODALITY="${WORKSPACE_DIR}/modality_3cam.json"
        DEFAULT_BATCH=28 DEFAULT_STEPS=100000 DEFAULT_SAVE_STEPS=20000 DEFAULT_LIMIT=5 DEFAULT_DROPOUT=0.2
        DEFAULT_SESSION="groot_n17_3cam_base_vlm"
        DEFAULT_WANDB="groot-n17-3cam-base-vlm"
        REQUIRE_VLM_BACKBONE="${REQUIRE_VLM_BACKBONE:-0}"
        ;;
    tune_h20_base|tune_h20_stage1|tune_h40_stage1)
        USE_TUNE=1
        DEFAULT_DATASET="${WORKSPACE_DIR}/datasets/Task_000347_000433_000462_000480_90000_Pick_Up_Trash_Middle_Table_merged_lerobot"
        DEFAULT_MODALITY="${TUNE_ROOT}/configs/modality_3cam_arms16.json"
        DEFAULT_BATCH=28 DEFAULT_STEPS=100000 DEFAULT_SAVE_STEPS=10000 DEFAULT_LIMIT=5 DEFAULT_DROPOUT=0.2
        case "${HERO_TRAIN_PROFILE}" in
            tune_h20_base) EXPECTED_ACTION_HORIZON=20; USE_STAGE1_VISION=0; variant="h20-basevision"; session_variant="h20_basevision" ;;
            tune_h20_stage1) EXPECTED_ACTION_HORIZON=20; USE_STAGE1_VISION=1; variant="h20-stage1vision"; session_variant="h20_stage1vision" ;;
            tune_h40_stage1) variant="h40-stage1vision"; session_variant="h40_stage1vision" ;;
        esac
        config_horizon=20
        if [[ "${HERO_TRAIN_PROFILE}" == tune_h40_stage1 ]]; then config_horizon=40; fi
        DEFAULT_CONFIG="${TUNE_ROOT}/configs/groot_n17_3cam_arms16_h${config_horizon}_config.py"
        DEFAULT_OUTPUT="Groot-n17-pickup-trash-3cam-arms16-${variant}"
        DEFAULT_SESSION="groot_n17_3cam_arms16_${session_variant}"
        DEFAULT_WANDB="groot-n17-3cam-arms16-${variant}"
        REQUIRE_VLM_BACKBONE="${REQUIRE_VLM_BACKBONE:-1}"
        ;;
    *) echo "ERROR: unknown HERO_TRAIN_PROFILE=${HERO_TRAIN_PROFILE}" >&2; exit 2 ;;
esac

RUN_ROOT="${WORKSPACE_DIR}"
if (( USE_TUNE )); then RUN_ROOT="${TUNE_ROOT}"; fi
DATASET_PATH="${DATASET_PATH:-${DEFAULT_DATASET}}"
MODALITY_JSON_PATH="${MODALITY_JSON_PATH:-${DEFAULT_MODALITY}}"
MODALITY_CONFIG_PATH="${MODALITY_CONFIG_PATH:-${DEFAULT_CONFIG}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/checkpoints/${DEFAULT_OUTPUT}}"
LOGS_DIR="${LOGS_DIR:-${RUN_ROOT}/logs}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${HERO_ROOT}/models/GR00T-N1.7-3B}"
BACKBONE_MODEL_NAME="${BACKBONE_MODEL_NAME:-${HERO_ROOT}/models/Cosmos-Reason2-2B}"
STAGE1_CHECKPOINT_PATH="${STAGE1_CHECKPOINT_PATH:-${TUNE_ROOT}/stage1_blocks_12_24_epoch1_step_013962.pt}"
VLM_BACKBONE_CHECKPOINT_PATH="${VLM_BACKBONE_CHECKPOINT_PATH:-}"
HARDWARE_PROFILE="${HARDWARE_PROFILE:-new-server-unvalidated}"
# Count through PyTorch for auto; physical nvidia-smi lines miscount MIG devices.
NUM_GPUS="${NUM_GPUS:-1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
MAX_STEPS="${MAX_STEPS:-${DEFAULT_STEPS}}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-${DEFAULT_BATCH}}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
SAVE_STEPS="${SAVE_STEPS:-${DEFAULT_SAVE_STEPS}}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-${DEFAULT_LIMIT}}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
STATE_DROPOUT_PROB="${STATE_DROPOUT_PROB:-${DEFAULT_DROPOUT}}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
OPTIM="${OPTIM:-adamw_torch}"
USE_WANDB="${USE_WANDB:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-${DEFAULT_WANDB}}"
USE_TMUX="${USE_TMUX:-1}"
TMUX_SESSION="${TMUX_SESSION:-${DEFAULT_SESSION}}"
LOG_FILE="${LOG_FILE:-${LOGS_DIR}/${DEFAULT_SESSION}.log}"
PREPARE_DATASET="${PREPARE_DATASET:-1}"
RUN_QWEN_PATCH="${RUN_QWEN_PATCH:-1}"
SMOKE_AUDIT="${SMOKE_AUDIT:-0}"
SKIP_FINAL_SAVE="${SKIP_FINAL_SAVE:-0}"
MASTER_PORT="${MASTER_PORT:-29500}"
LAUNCHER="${GR00T_REPO}/gr00t/experiment/launch_finetune.py"
hero_validate_runtime_paths
hero_assert_write_path OUTPUT_DIR "${OUTPUT_DIR}"
hero_assert_write_path LOGS_DIR "${LOGS_DIR}"
hero_assert_write_path LOG_FILE "${LOG_FILE}"
hero_validate_dataset_metadata "${DATASET_PATH}"

if [[ "${CUDA_VISIBLE_DEVICES}" == all || -z "${CUDA_VISIBLE_DEVICES}" ]]; then
    # The original launchers treated empty as all assigned devices. Clear the
    # exported empty value forwarded by tmux before PyTorch's preflight check.
    unset CUDA_VISIBLE_DEVICES
    CUDA_VISIBLE_DEVICES=""
else
    export CUDA_VISIBLE_DEVICES
fi
if [[ "${NUM_GPUS}" == auto ]]; then
    if [[ "${DRY_RUN}" == 1 ]]; then
        echo 'DRY_RUN: NUM_GPUS=auto is represented as 1; real launch uses torch.cuda.device_count().'
        NUM_GPUS=1
    else
        [[ -x "${PYTHON_BIN}" ]] || { echo "ERROR: missing Python ${PYTHON_BIN}" >&2; exit 1; }
        NUM_GPUS="$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')"
    fi
fi
for variable in NUM_GPUS MAX_STEPS GLOBAL_BATCH_SIZE GRADIENT_ACCUMULATION_STEPS SAVE_STEPS SAVE_TOTAL_LIMIT; do
    [[ "${!variable}" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: ${variable} must be a positive integer." >&2; exit 2; }
done
[[ "${DATALOADER_NUM_WORKERS}" =~ ^[0-9]+$ ]] || { echo 'ERROR: invalid DATALOADER_NUM_WORKERS' >&2; exit 2; }
if (( GLOBAL_BATCH_SIZE % NUM_GPUS != 0 )); then
    GLOBAL_BATCH_SIZE=$(( ((GLOBAL_BATCH_SIZE + NUM_GPUS - 1) / NUM_GPUS) * NUM_GPUS ))
    echo "Adjusted GLOBAL_BATCH_SIZE to ${GLOBAL_BATCH_SIZE} for ${NUM_GPUS} processes."
fi

TRAINING_ARGS=(
    --base-model-path "${BASE_MODEL_PATH}" --dataset-path "${DATASET_PATH}"
    --embodiment-tag NEW_EMBODIMENT --modality-config-path "${MODALITY_CONFIG_PATH}"
    --num-gpus "${NUM_GPUS}" --output-dir "${OUTPUT_DIR}" --max-steps "${MAX_STEPS}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}" --dataloader-num-workers "${DATALOADER_NUM_WORKERS}"
    --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}"
    --save-steps "${SAVE_STEPS}" --save-total-limit "${SAVE_TOTAL_LIMIT}"
    --learning-rate "${LEARNING_RATE}" --state-dropout-prob "${STATE_DROPOUT_PROB}"
)
if (( USE_TUNE )); then
    [[ "${OPTIM}" == adamw_torch ]] || { echo 'ERROR: tune profiles require OPTIM=adamw_torch.' >&2; exit 2; }
    TRAINING_ARGS+=(--backbone-model-name "${BACKBONE_MODEL_NAME}" --no-tune-llm --no-tune-visual
        --tune-projector --tune-diffusion-model --optim adamw_torch
        --weight-decay "${WEIGHT_DECAY}" --warmup-ratio "${WARMUP_RATIO}")
    if [[ "${USE_STAGE1_VISION}" == 1 ]]; then
        TRAINING_ARGS+=(--stage1-grounding-checkpoint "${STAGE1_CHECKPOINT_PATH}")
    fi
    export GROOT_SMOKE_AUDIT="${SMOKE_AUDIT}" GROOT_SKIP_FINAL_SAVE="${SKIP_FINAL_SAVE}"
    export GROOT_EXPECTED_ACTION_HORIZON="${EXPECTED_ACTION_HORIZON}"
fi
if [[ -n "${VLM_BACKBONE_CHECKPOINT_PATH}" ]]; then
    if [[ "${DRY_RUN}" == 1 || -d "${VLM_BACKBONE_CHECKPOINT_PATH}" ]]; then
        TRAINING_ARGS+=(--vlm-backbone-checkpoint-path "${VLM_BACKBONE_CHECKPOINT_PATH}")
    elif [[ "${REQUIRE_VLM_BACKBONE}" == 0 ]]; then
        echo "WARNING: VLM override missing; use base model VLM: ${VLM_BACKBONE_CHECKPOINT_PATH}" >&2
    else
        echo "ERROR: missing VLM override ${VLM_BACKBONE_CHECKPOINT_PATH}" >&2; exit 1
    fi
fi
if [[ "${USE_WANDB}" == 1 ]]; then TRAINING_ARGS+=(--use-wandb --wandb-project "${WANDB_PROJECT}");
elif (( USE_TUNE )); then TRAINING_ARGS+=(--no-use-wandb); fi

TRAIN_COMMAND=("${PYTHON_BIN}")
if (( NUM_GPUS > 1 )); then
    TRAIN_COMMAND+=(-m torch.distributed.run "--nproc_per_node=${NUM_GPUS}" "--master_port=${MASTER_PORT}")
fi
TRAIN_COMMAND+=("${LAUNCHER}" "${TRAINING_ARGS[@]}")
PREPARE_COMMAND=("${PYTHON_BIN}" "${WORKSPACE_DIR}/prepare_groot_n17_dataset.py"
    --workspace "${WORKSPACE_DIR}" --repo "${GR00T_REPO}" --dataset "${DATASET_PATH}"
    --config "${MODALITY_CONFIG_PATH}" --modality "${MODALITY_JSON_PATH}")

echo "Profile: ${HERO_TRAIN_PROFILE}; hardware: ${HARDWARE_PROFILE}"
echo "Repository: ${GR00T_REPO}"
echo "Python: ${PYTHON_BIN}"
echo "Dataset: ${DATASET_PATH}"
echo "Processes: ${NUM_GPUS}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-inherited/all-visible}"
echo "Global/per-device batch: ${GLOBAL_BATCH_SIZE}/$(( GLOBAL_BATCH_SIZE / NUM_GPUS ))"
echo "Base model: ${BASE_MODEL_PATH}"
echo "Output: ${OUTPUT_DIR}"
if [[ "${DRY_RUN}" == 1 ]]; then
    echo 'DRY_RUN: resolved execution plan (write boundaries checked; files and environment are not validated).'
    if (( USE_TUNE && USE_STAGE1_VISION )); then
        hero_print_command "${PYTHON_BIN}" "${TUNE_ROOT}/scripts/verify_stage1_checkpoint.py" "${STAGE1_CHECKPOINT_PATH}" --first-block 12 --last-block 24
    fi
    if [[ "${PREPARE_DATASET}" == 1 ]]; then hero_print_command "${PREPARE_COMMAND[@]}"; fi
    if [[ "${RUN_QWEN_PATCH}" == 1 ]]; then hero_print_command "${PYTHON_BIN}" "${WORKSPACE_DIR}/patch_qwen3_vl_b300.py"; fi
    hero_print_command cp "${MODALITY_JSON_PATH}" "${DATASET_PATH}/meta/modality.json"
    hero_print_command "${TRAIN_COMMAND[@]}"
    exit 0
fi

for required_file in "${PYTHON_BIN}" "${LAUNCHER}" "${MODALITY_CONFIG_PATH}" "${MODALITY_JSON_PATH}"; do
    [[ -f "${required_file}" ]] || { echo "ERROR: missing required file ${required_file}" >&2; exit 1; }
done
[[ -d "${DATASET_PATH}/meta" ]] || { echo "ERROR: missing dataset metadata ${DATASET_PATH}/meta" >&2; exit 1; }
[[ -d "${BASE_MODEL_PATH}" ]] || { echo 'ERROR: download the base model with restore_tools first, or set BASE_MODEL_PATH to a local directory.' >&2; exit 1; }
if (( USE_TUNE )); then
    [[ -d "${BACKBONE_MODEL_NAME}" ]] || { echo 'ERROR: download Cosmos-Reason2-2B first or set BACKBONE_MODEL_NAME to a local directory.' >&2; exit 1; }
    if [[ "${USE_STAGE1_VISION}" == 1 ]]; then
        [[ -f "${STAGE1_CHECKPOINT_PATH}" ]] || { echo 'ERROR: Stage-1 weights are excluded; supply STAGE1_CHECKPOINT_PATH to use this profile.' >&2; exit 1; }
    fi
fi
hero_runtime_dirs
hero_training_environment
# Read only: verifies selected source and assigned CUDA devices before starting.
"${PYTHON_BIN}" - "${GR00T_REPO}" "${NUM_GPUS}" <<'PY'
import sys
from pathlib import Path
import gr00t
import torch
source = Path(gr00t.__file__).resolve()
repo = Path(sys.argv[1]).resolve()
if repo not in source.parents:
    raise SystemExit(f"Wrong gr00t source: {source}; expected {repo}")
count = torch.cuda.device_count()
if not torch.cuda.is_available() or count < int(sys.argv[2]):
    raise SystemExit(f"Requested {sys.argv[2]} CUDA processes but PyTorch sees {count} devices")
print(f"CUDA check: {count} visible device(s); source {source}")
PY

if [[ "${USE_TMUX}" == 1 && "${INSIDE_TMUX_LAUNCH}" == 0 && -z "${TMUX:-}" ]]; then
    command -v tmux >/dev/null || { echo 'ERROR: tmux missing; set USE_TMUX=0 for foreground execution.' >&2; exit 1; }
    mkdir -p "${LOGS_DIR}" "$(dirname "${LOG_FILE}")"
    if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
        echo "tmux session already exists: ${TMUX_SESSION}; attach with tmux attach -t ${TMUX_SESSION}"; exit 0
    fi
    variables=(HERO_ROOT WORKSPACE_DIR TUNE_ROOT GR00T_REPO DEPENDENCY_VENV PYTHON_BIN HERO_TRAIN_PROFILE
        DATASET_PATH MODALITY_JSON_PATH MODALITY_CONFIG_PATH OUTPUT_DIR LOGS_DIR BASE_MODEL_PATH
        BACKBONE_MODEL_NAME STAGE1_CHECKPOINT_PATH USE_STAGE1_VISION EXPECTED_ACTION_HORIZON
        VLM_BACKBONE_CHECKPOINT_PATH REQUIRE_VLM_BACKBONE HARDWARE_PROFILE NUM_GPUS CUDA_VISIBLE_DEVICES
        MAX_STEPS GLOBAL_BATCH_SIZE GRADIENT_ACCUMULATION_STEPS DATALOADER_NUM_WORKERS SAVE_STEPS
        SAVE_TOTAL_LIMIT LEARNING_RATE STATE_DROPOUT_PROB WEIGHT_DECAY WARMUP_RATIO OPTIM USE_WANDB
        WANDB_PROJECT USE_TMUX TMUX_SESSION LOG_FILE PREPARE_DATASET RUN_QWEN_PATCH SMOKE_AUDIT
        SKIP_FINAL_SAVE MASTER_PORT NCCL_P2P_DISABLE PYTORCH_CUDA_ALLOC_CONF
        HERO_CACHE_ROOT HF_HOME HF_HUB_CACHE HF_ASSETS_CACHE HF_XET_CACHE UV_CACHE_DIR XDG_CACHE_HOME TMPDIR
        TORCH_HOME TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR CUDA_CACHE_PATH WANDB_DIR WANDB_CACHE_DIR
        WANDB_CONFIG_DIR)
    tmux_environment_args=()
    for variable in "${variables[@]}"; do tmux_environment_args+=(-e "${variable}=${!variable}"); done
    if [[ -v NCCL_SHM_DISABLE ]]; then tmux_environment_args+=(-e "NCCL_SHM_DISABLE=${NCCL_SHM_DISABLE}"); fi
    printf -v inner '%q --inside-tmux 2>&1 | tee -a %q' "${SCRIPT_DIR}/hero_train.sh" "${LOG_FILE}"
    printf -v tmux_command 'bash -o pipefail -c %q' "${inner}"
    tmux new-session -d -s "${TMUX_SESSION}" "${tmux_environment_args[@]}" "${tmux_command}"
    echo "Started session: ${TMUX_SESSION}; log: ${LOG_FILE}"
    exit 0
fi

mkdir -p "${OUTPUT_DIR}" "${LOGS_DIR}"
if (( USE_TUNE && USE_STAGE1_VISION )); then
    "${PYTHON_BIN}" "${TUNE_ROOT}/scripts/verify_stage1_checkpoint.py" "${STAGE1_CHECKPOINT_PATH}" --first-block 12 --last-block 24
fi
if [[ "${PREPARE_DATASET}" == 1 ]]; then "${PREPARE_COMMAND[@]}"; fi
if [[ "${RUN_QWEN_PATCH}" == 1 ]]; then "${PYTHON_BIN}" "${WORKSPACE_DIR}/patch_qwen3_vl_b300.py"; fi
cp "${MODALITY_JSON_PATH}" "${DATASET_PATH}/meta/modality.json"
cd "${GR00T_REPO}"
exec "${TRAIN_COMMAND[@]}"
