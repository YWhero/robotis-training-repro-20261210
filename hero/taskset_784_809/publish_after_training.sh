#!/usr/bin/env bash
# Wait for the authorized 50k run, then upload final/best and clean checkpoints.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${SCRIPT_DIR}/../site.sh"
hero_runtime_dirs
hero_training_environment

RUN_ROOT="${HERO_ROOT}/groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k"
OUTPUT="${RUN_ROOT}/training"
CODE="${RUN_ROOT}/code_publish_20261016"
REPO="Dongkkka/GR00T-N1.7-PaperTowel-784-789-790-808-809-24x15-50k-20261015-110700"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1
export HERO_TRAIN_DATASET="${HERO_ROOT}/data/taskset_784_809/prepared_recovered"
export PYTHONUNBUFFERED=1

exec 9>"${RUN_ROOT}/publication.lock"
flock -n 9 || { echo "Another publication controller holds the lock" >&2; exit 1; }
exec >> "${RUN_ROOT}/publication_pipeline.log" 2>&1
status() { "${PYTHON_BIN}" -B "${CODE}/status.py" "${RUN_ROOT}" "$1"; }

echo "Waiting for complete 50,000-step training and training-only pipeline exit"
missing_trainer=0
while true; do
    phase="$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["phase"])' "${RUN_ROOT}/pipeline_status.json")"
    if [[ -f "${OUTPUT}/training_complete.json" && "${phase}" == training_complete_awaiting_publication ]]; then
        break
    fi
    if [[ "${phase}" == failed_preserving_artifacts ]]; then
        echo "Training failed; retaining all artifacts"
        exit 1
    fi
    if pgrep -f '/code_recovered_809/train.py --output' >/dev/null; then
        missing_trainer=0
    else
        missing_trainer=$((missing_trainer + 1))
        if (( missing_trainer >= 2 )); then
            echo "Trainer absent without a completion marker; retaining all artifacts"
            exit 1
        fi
    fi
    sleep 30
done

status publishing
published=0
for attempt in {1..12}; do
    if nice -n 10 "${PYTHON_BIN}" -B "${CODE}/publish.py" --output "${OUTPUT}" --repo "${REPO}"; then
        published=1
        break
    fi
    echo "Publication attempt ${attempt} failed; preserving checkpoints and retrying in 60 seconds"
    sleep 60
done
if (( published == 0 )); then
    status upload_failed_preserving_artifacts
    exit 1
fi

status verifying_checkpoint_cleanup
if "${PYTHON_BIN}" -B "${CODE}/cleanup_verified_checkpoints.py" --output "${OUTPUT}" --repo "${REPO}"; then
    status complete_uploaded_and_cleaned
else
    status cleanup_failed_remote_verified
    exit 1
fi
