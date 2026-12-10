#!/usr/bin/env bash
set -euo pipefail

# Wait for the currently running Tasks 730/732/733 training to finish
# successfully, then launch an independent base-model fine-tune on the
# filtered Tasks 726-729 dataset. This watcher does not touch the running job.

WORKSPACE_DIR="/root/groot_workspace"
TRAIN_SCRIPT="${WORKSPACE_DIR}/train_groot_n17_726_729_right_arm_only.sh"
UPLOAD_SCRIPT="${WORKSPACE_DIR}/upload_groot_checkpoint_to_hf.py"
PYTHON_BIN="/root/miniconda3/envs/groot-n17/bin/python"

CURRENT_TRAIN_PID=3757107
CURRENT_TRAIN_START_TICKS=7945271
CURRENT_DATASET="${WORKSPACE_DIR}/datasets/Task_000730_000732_000733_Place_PaperTowelRoll_On_Holder_lerobot"
CURRENT_OUTPUT="${WORKSPACE_DIR}/checkpoints/Groot-n17-PaperTowelRoll-Tasks730-732-733-RightArmOnly"
CURRENT_LOG="${WORKSPACE_DIR}/logs/groot_n17_right_arm_only_train.log"
CURRENT_MAX_STEPS=20000
CURRENT_HF_REPO="RobotisSW/Groot-n17-PaperTowelRoll-Tasks730-732-733-RightArmOnly"

NEXT_DATASET="${WORKSPACE_DIR}/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered"
NEXT_OUTPUT="${WORKSPACE_DIR}/checkpoints/Groot-n17-PaperTowelRoll-Tasks726-729-RightArmOnly-Filtered"
NEXT_MAX_STEPS=20000
NEXT_HF_REPO="RobotisSW/Groot-n17-PaperTowelRoll-Tasks726-729-RightArmOnly-Filtered"

MODALITY_JSON="${WORKSPACE_DIR}/modality_3cam_right_arm_only.json"
MODALITY_CONFIG="${WORKSPACE_DIR}/groot_n17_modality_config_3cam_right_arm_only.py"
EXPECTED_MODALITY_JSON_SHA256="2b2718548abe059c9d641c682f5b0993c20407d7b7ddfc9cfd01788de4338f84"
EXPECTED_MODALITY_CONFIG_SHA256="f550ebb5c4062a011d1ed00aaf6d351ed01e7b8c1273896de8297885704753e7"

LOG_DIR="${WORKSPACE_DIR}/logs"
QUEUE_LOG="${LOG_DIR}/groot_n17_726_729_right_arm_only_filtered_train.log"
STATUS_FILE="${LOG_DIR}/groot_n17_726_729_after_current.status"
LOCK_FILE="${LOG_DIR}/groot_n17_726_729_after_current.lock"
CURRENT_UPLOAD_MARKER="${LOG_DIR}/groot_n17_730_732_733_hf_upload_verified.json"
NEXT_UPLOAD_MARKER="${LOG_DIR}/groot_n17_726_729_hf_upload_verified.json"
POLL_SECONDS="${POLL_SECONDS:-30}"
MIN_FREE_BYTES=$((60 * 1024 * 1024 * 1024))
MASTER_PORT_VALUE=29500

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${QUEUE_LOG}") 2>&1

log() {
    printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
}

write_status() {
    local state="$1"
    local message="$2"
    local tmp_file="${STATUS_FILE}.tmp.$$"
    {
        printf 'updated_at_utc=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
        printf 'state=%s\n' "${state}"
        printf 'message=%s\n' "${message}"
        printf 'current_output=%s\n' "${CURRENT_OUTPUT}"
        printf 'next_dataset=%s\n' "${NEXT_DATASET}"
        printf 'next_output=%s\n' "${NEXT_OUTPUT}"
        printf 'current_hf_repo=%s\n' "${CURRENT_HF_REPO}"
        printf 'next_hf_repo=%s\n' "${NEXT_HF_REPO}"
        printf 'log=%s\n' "${QUEUE_LOG}"
    } > "${tmp_file}"
    mv -f "${tmp_file}" "${STATUS_FILE}"
}

terminal_status_written=0
fail() {
    local message="$*"
    log "ERROR: ${message}"
    write_status "failed" "${message}"
    terminal_status_written=1
    exit 1
}

on_exit() {
    local rc=$?
    if (( rc != 0 )) && (( terminal_status_written == 0 )); then
        write_status "failed" "Queue runner exited unexpectedly with status ${rc}."
    fi
}
trap on_exit EXIT

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    fail "Another Tasks 726-729 queue runner already holds ${LOCK_FILE}."
fi

pid_matches_current_training() {
    [[ -r "/proc/${CURRENT_TRAIN_PID}/stat" ]] || return 1
    [[ "$(awk '{print $22}' "/proc/${CURRENT_TRAIN_PID}/stat")" == "${CURRENT_TRAIN_START_TICKS}" ]]
}

current_training_processes_exist() {
    pgrep -f "launch_finetune.py.*--dataset-path ${CURRENT_DATASET}" >/dev/null 2>&1
}

port_is_listening() {
    ss -H -ltn 2>/dev/null | awk -v port=":${MASTER_PORT_VALUE}" '
        index($4, port) == length($4) - length(port) + 1 { found = 1 }
        END { exit(found ? 0 : 1) }
    '
}

gpu_compute_pids() {
    nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
        | awk 'NF && $1 != "[N/A]" { print $1 }'
}

validate_safetensors_dir() {
    local model_dir="$1"
    local index_file="${model_dir}/model.safetensors.index.json"
    local shard
    local shard_count=0

    if [[ -s "${model_dir}/model.safetensors" ]]; then
        return 0
    fi
    [[ -s "${index_file}" ]] || return 1
    while IFS= read -r shard; do
        [[ -n "${shard}" && -s "${model_dir}/${shard}" ]] || return 1
        shard_count=$((shard_count + 1))
    done < <(jq -r '.weight_map | values[]' "${index_file}" | sort -u)
    (( shard_count > 0 ))
}

validate_completed_output() {
    local output_dir="$1"
    local max_steps="$2"
    local checkpoint_dir="${output_dir}/checkpoint-${max_steps}"
    local trainer_state="${checkpoint_dir}/trainer_state.json"

    [[ -s "${trainer_state}" ]] || return 1
    jq -e --argjson steps "${max_steps}" '.global_step == $steps' "${trainer_state}" >/dev/null \
        || return 1
    validate_safetensors_dir "${checkpoint_dir}" || return 1
    validate_safetensors_dir "${output_dir}" || return 1
}

log_segment_has() {
    local byte_offset="$1"
    local marker="$2"
    grep -aFq "${marker}" <(tail -c "+$((byte_offset + 1))" "${CURRENT_LOG}")
}

upload_checkpoint() {
    local output_dir="$1"
    local max_steps="$2"
    local repo_id="$3"
    local dataset="$4"
    local marker="$5"
    "${PYTHON_BIN}" "${UPLOAD_SCRIPT}" \
        --output-dir "${output_dir}" \
        --max-steps "${max_steps}" \
        --repo-id "${repo_id}" \
        --dataset "${dataset}" \
        --modality-json "${MODALITY_JSON}" \
        --verified-marker "${marker}"
}

for required_command in flock jq nvidia-smi pgrep sha256sum ss; do
    command -v "${required_command}" >/dev/null 2>&1 \
        || fail "Required command is unavailable: ${required_command}"
done

[[ -x "${TRAIN_SCRIPT}" ]] || fail "Training script is missing or not executable: ${TRAIN_SCRIPT}"
[[ -x "${PYTHON_BIN}" ]] || fail "Training environment Python is missing: ${PYTHON_BIN}"
[[ -f "${UPLOAD_SCRIPT}" ]] || fail "Hugging Face upload script is missing: ${UPLOAD_SCRIPT}"
[[ -d "${CURRENT_DATASET}" ]] || fail "Current dataset is missing: ${CURRENT_DATASET}"
[[ -f "${CURRENT_LOG}" ]] || fail "Current training log is missing: ${CURRENT_LOG}"
[[ -d "${NEXT_DATASET}" ]] || fail "Filtered next dataset is missing: ${NEXT_DATASET}"
[[ -f "${MODALITY_JSON}" ]] || fail "Modality JSON is missing: ${MODALITY_JSON}"
[[ -f "${MODALITY_CONFIG}" ]] || fail "Modality config is missing: ${MODALITY_CONFIG}"

[[ "$(sha256sum "${MODALITY_JSON}" | awk '{print $1}')" == "${EXPECTED_MODALITY_JSON_SHA256}" ]] \
    || fail "Modality JSON changed after this queue was configured."
[[ "$(sha256sum "${MODALITY_CONFIG}" | awk '{print $1}')" == "${EXPECTED_MODALITY_CONFIG_SHA256}" ]] \
    || fail "Modality config changed after this queue was configured."
cmp -s "${MODALITY_JSON}" "${NEXT_DATASET}/meta/modality.json" \
    || fail "Filtered dataset modality metadata does not match the right-arm-only modality JSON."
cmp -s "${MODALITY_JSON}" "${CURRENT_DATASET}/meta/modality.json" \
    || fail "Current dataset modality metadata does not match the right-arm-only 3-camera modality JSON."

"${PYTHON_BIN}" "${UPLOAD_SCRIPT}" \
    --output-dir "${CURRENT_OUTPUT}" \
    --max-steps "${CURRENT_MAX_STEPS}" \
    --repo-id "${CURRENT_HF_REPO}" \
    --dataset "${CURRENT_DATASET}" \
    --modality-json "${MODALITY_JSON}" \
    --check-auth \
    || fail "Hugging Face authentication preflight failed."

current_upload_already_verified=0
if [[ -f "${CURRENT_UPLOAD_MARKER}" ]]; then
    "${PYTHON_BIN}" "${UPLOAD_SCRIPT}" \
        --output-dir "${CURRENT_OUTPUT}" \
        --max-steps "${CURRENT_MAX_STEPS}" \
        --repo-id "${CURRENT_HF_REPO}" \
        --dataset "${CURRENT_DATASET}" \
        --modality-json "${MODALITY_JSON}" \
        --verified-marker "${CURRENT_UPLOAD_MARKER}" \
        --check-verified-marker \
        || fail "The existing current-model upload marker could not be verified."
    current_upload_already_verified=1
fi

jq -e '
    .total_episodes == 384 and
    .total_frames == 81349 and
    .features["observation.images.rgb.cam_left_wrist"].dtype == "video"
' "${NEXT_DATASET}/meta/info.json" >/dev/null \
    || fail "Filtered dataset metadata does not match the validated 384-episode dataset."

[[ "$(find "${NEXT_DATASET}/data" -type f -name '*.parquet' | wc -l | tr -d ' ')" == "384" ]] \
    || fail "Filtered dataset does not contain 384 parquet episodes."
[[ "$(find "${NEXT_DATASET}/annotations" -type f -name 'episode_*.json' | wc -l | tr -d ' ')" == "384" ]] \
    || fail "Filtered dataset does not contain 384 episode annotations."
[[ "$(find "${NEXT_DATASET}/videos" -type f -name '*.mp4' | wc -l | tr -d ' ')" == "1536" ]] \
    || fail "Filtered dataset does not contain all 1,536 camera videos."

for expected_setting in \
    'MAX_STEPS=20000' \
    'GLOBAL_BATCH_SIZE=96' \
    'DATALOADER_NUM_WORKERS=8' \
    'SAVE_STEPS=10000' \
    'SAVE_TOTAL_LIMIT=1' \
    'LEARNING_RATE="1e-4"' \
    'STATE_DROPOUT_PROB="0.1"'; do
    grep -Fxq "${expected_setting}" "${TRAIN_SCRIPT}" \
        || fail "Training setting changed or is missing: ${expected_setting}"
done

if [[ -e "${NEXT_OUTPUT}" ]]; then
    [[ -d "${NEXT_OUTPUT}" ]] || fail "Next output path exists but is not a directory: ${NEXT_OUTPUT}"
    [[ -z "$(find "${NEXT_OUTPUT}" -mindepth 1 -print -quit 2>/dev/null)" ]] \
        || fail "Next output directory is not empty; refusing an unintended auto-resume: ${NEXT_OUTPUT}"
fi

if pid_matches_current_training; then
    current_log_offset="$(stat -c '%s' "${CURRENT_LOG}")"
    log "Validated queue preflight. Waiting for current training PID ${CURRENT_TRAIN_PID} (start ticks ${CURRENT_TRAIN_START_TICKS})."
    write_status "waiting_for_current_training" "Current Tasks 730/732/733 training is still running."
    while pid_matches_current_training; do
        sleep "${POLL_SECONDS}"
    done
else
    current_log_offset=0
    log "Current training PID is no longer active; validating already-completed artifacts."
fi

log "Current training process ended; checking that all children have exited."
for _ in $(seq 1 60); do
    current_training_processes_exist || break
    sleep 5
done
current_training_processes_exist \
    && fail "Current dataset still has launch_finetune processes after a five-minute cleanup window."

if (( current_upload_already_verified == 0 )); then
    validate_completed_output "${CURRENT_OUTPUT}" "${CURRENT_MAX_STEPS}" \
        || fail "Current training did not produce a complete checkpoint-${CURRENT_MAX_STEPS} and final model."
else
    log "Current checkpoint was already hash-verified on Hugging Face; local checkpoint retention is not required."
fi
log_segment_has "${current_log_offset}" "Model saved to ${CURRENT_OUTPUT}" \
    || fail "Current training log has no final model-save marker in the monitored run segment."
log_segment_has "${current_log_offset}" "Training completed!" \
    || fail "Current training log has no completion marker in the monitored run segment."

log "Current training passed every success check. Waiting for idle GPUs and port ${MASTER_PORT_VALUE}."
write_status "waiting_for_resources" "Current training completed successfully; waiting for GPUs and master port."
while true; do
    compute_pids="$(gpu_compute_pids || true)"
    if [[ -z "${compute_pids}" ]] && ! port_is_listening; then
        break
    fi
    log "Resources are still busy (GPU PIDs: ${compute_pids:-none}; port ${MASTER_PORT_VALUE}: $(port_is_listening && echo busy || echo free))."
    sleep "${POLL_SECONDS}"
done

if (( current_upload_already_verified == 0 )); then
    log "Uploading completed Tasks 730/732/733 checkpoint to ${CURRENT_HF_REPO}."
    write_status "uploading_current_model" "Current training completed; uploading Tasks 730/732/733 to Hugging Face."
    upload_checkpoint "${CURRENT_OUTPUT}" "${CURRENT_MAX_STEPS}" "${CURRENT_HF_REPO}" "${CURRENT_DATASET}" "${CURRENT_UPLOAD_MARKER}" \
        || fail "Could not upload and verify the completed Tasks 730/732/733 checkpoint."
    log "Verified Hugging Face upload: https://huggingface.co/${CURRENT_HF_REPO}"
else
    log "Skipping duplicate upload; verified remote checkpoint: https://huggingface.co/${CURRENT_HF_REPO}"
fi

available_bytes="$(df -PB1 "${WORKSPACE_DIR}/checkpoints" | awk 'NR == 2 {print $4}')"
[[ "${available_bytes}" =~ ^[0-9]+$ ]] || fail "Could not determine available checkpoint disk space."
(( available_bytes >= MIN_FREE_BYTES )) \
    || fail "Only ${available_bytes} bytes are free; at least ${MIN_FREE_BYTES} bytes are required for safe checkpoint rotation."

if [[ -e "${NEXT_OUTPUT}" ]]; then
    [[ -d "${NEXT_OUTPUT}" ]] || fail "Next output path became a non-directory while queued: ${NEXT_OUTPUT}"
    [[ -z "$(find "${NEXT_OUTPUT}" -mindepth 1 -print -quit 2>/dev/null)" ]] \
        || fail "Next output directory became non-empty while queued: ${NEXT_OUTPUT}"
fi

export NUM_GPUS=2
export MASTER_PORT="${MASTER_PORT_VALUE}"
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
unset HF_HUB_ENABLE_HF_TRANSFER
unset CUDA_VISIBLE_DEVICES
unset VLM_BACKBONE_CHECKPOINT_PATH

log "Launching filtered Tasks 726-729 as a fresh fine-tune from nvidia/GR00T-N1.7-3B."
log "Dataset: ${NEXT_DATASET}"
log "Output: ${NEXT_OUTPUT}"
write_status "next_training_running" "Filtered Tasks 726-729 training has started."

if "${TRAIN_SCRIPT}" --inside-tmux; then
    if validate_completed_output "${NEXT_OUTPUT}" "${NEXT_MAX_STEPS}"; then
        log "Filtered Tasks 726-729 training completed successfully."
        write_status "uploading_next_model" "Filtered Tasks 726-729 training completed; uploading to Hugging Face."
        upload_checkpoint "${NEXT_OUTPUT}" "${NEXT_MAX_STEPS}" "${NEXT_HF_REPO}" "${NEXT_DATASET}" "${NEXT_UPLOAD_MARKER}" \
            || fail "Could not upload and verify the completed filtered Tasks 726-729 checkpoint."
        log "Verified Hugging Face upload: https://huggingface.co/${NEXT_HF_REPO}"
        write_status "complete" "Both 3-camera trainings and both Hugging Face uploads completed successfully."
        terminal_status_written=1
        exit 0
    fi
    fail "Next training exited with status 0 but its final checkpoint/model validation failed."
else
    training_rc=$?
    fail "Next training exited with status ${training_rc}."
fi
