#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/hero_env.sh"
case "${1:-}" in
    --help|-h)
        echo 'Usage: DATASET_PATH=... recover_to_step4000.sh [--dry-run]'
        echo 'Fresh training with a stop-at-step callback; native checkpoint resume uses resume_4000/resume_training.sh.'
        echo 'No Hugging Face upload is run. NUM_GPUS and batch size accept overrides.'
        exit 0 ;;
    --dry-run) DRY_RUN=1 ;;
    '') DRY_RUN="${DRY_RUN:-0}" ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
esac
DATASET_PATH="${DATASET_PATH:-${WORKSPACE_DIR}/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE_DIR}/checkpoints/Groot-n17-PaperTowelRoll-Tasks726-729-RightArmOnly-Filtered-Step4000-Recovery}"
LOGS_DIR="${LOGS_DIR:-${WORKSPACE_DIR}/logs}"
LOG_FILE="${LOG_FILE:-${LOGS_DIR}/groot_n17_726_729_recovery_step4000.log}"
STATUS="${STATUS:-${LOGS_DIR}/groot_n17_726_729_recovery_step4000.status}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${HERO_ROOT}/models/GR00T-N1.7-3B}"
NUM_GPUS="${NUM_GPUS:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-96}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
STOP_AT_STEP="${STOP_AT_STEP:-4000}"
MAX_STEPS="${MAX_STEPS:-20000}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
MODALITY_CONFIG_PATH="${MODALITY_CONFIG_PATH:-${WORKSPACE_DIR}/groot_n17_modality_config_3cam_right_arm_only.py}"
hero_validate_runtime_paths
hero_assert_write_path OUTPUT_DIR "${OUTPUT_DIR}"
hero_assert_write_path LOGS_DIR "${LOGS_DIR}"
hero_assert_write_path LOG_FILE "${LOG_FILE}"
hero_assert_write_path STATUS "${STATUS}"
hero_validate_dataset_metadata "${DATASET_PATH}"
for variable in NUM_GPUS GLOBAL_BATCH_SIZE GRADIENT_ACCUMULATION_STEPS STOP_AT_STEP MAX_STEPS; do
    [[ "${!variable}" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: invalid ${variable}" >&2; exit 2; }
done
(( GLOBAL_BATCH_SIZE % NUM_GPUS == 0 )) || { echo 'ERROR: GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS.' >&2; exit 2; }
command=("${PYTHON_BIN}" -m torch.distributed.run "--nproc_per_node=${NUM_GPUS}" "--master_port=${MASTER_PORT:-29500}"
    "${WORKSPACE_DIR}/train_with_step_stop.py" --gr00t-repo "${GR00T_REPO}" --stop-at-step "${STOP_AT_STEP}"
    --base-model-path "${BASE_MODEL_PATH}" --dataset-path "${DATASET_PATH}" --embodiment-tag NEW_EMBODIMENT
    --modality-config-path "${MODALITY_CONFIG_PATH}" --num-gpus "${NUM_GPUS}" --output-dir "${OUTPUT_DIR}"
    --max-steps "${MAX_STEPS}" --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}" --dataloader-num-workers "${DATALOADER_NUM_WORKERS}"
    --save-steps "${SAVE_STEPS}" --save-total-limit "${SAVE_TOTAL_LIMIT}"
    --learning-rate "${LEARNING_RATE:-1e-4}" --state-dropout-prob "${STATE_DROPOUT_PROB:-0.1}")
if [[ "${DRY_RUN}" == 1 ]]; then hero_print_command "${command[@]}"; exit 0; fi
[[ -x "${PYTHON_BIN}" && -d "${BASE_MODEL_PATH}" && -d "${DATASET_PATH}/meta" ]] || {
    echo 'ERROR: supply a restored environment, local base model, and prepared dataset first.' >&2; exit 1;
}
hero_runtime_dirs
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
hero_training_environment
mkdir -p "${OUTPUT_DIR}" "${LOGS_DIR}" "$(dirname "${LOG_FILE}")"
exec > >(tee -a "${LOG_FILE}") 2>&1
trap 'printf "failed\n" > "${STATUS}"' ERR
printf 'training_to_%s\n' "${STOP_AT_STEP}" > "${STATUS}"
cd "${GR00T_REPO}"
"${command[@]}"
printf 'checkpoint_ready\n' > "${STATUS}"
echo 'Checkpoint ready. Upload remains a separate user-invoked action.'
