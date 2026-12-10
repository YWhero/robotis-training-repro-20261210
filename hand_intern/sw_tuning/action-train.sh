#!/usr/bin/env bash
# 원본 GR00T에 튜닝된 VLM 전체를 얹고 동결한 뒤 액션헤드만 학습합니다.
export DATASET="${DATASET:-data/task905_943/Task_000905_SH5_head_tactile_lerobot_v21:data/task905_943/Task_000943_SH5_head_tactile_lerobot_v21}"
export EXP_NAME="${EXP_NAME:-task905_943_vlm_action}"
export VLM_WEIGHTS="${VLM_WEIGHTS:-checkpoints/vision/task905_943_vision_kl-vlm.safetensors}"
export MAX_STEPS="${MAX_STEPS:-100000}"
export SAVE_STEPS="${SAVE_STEPS:-20000}"  # HF에 2만 간격 5개 보존, 로컬 최신 1개 유지
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"
export HF_CHECKPOINT_REPO="${HF_CHECKPOINT_REPO-RobotisSW/Task905-943-GR00T-VisionKL-Tactile}"
export HF_CHECKPOINT_TOKEN_NAME="${HF_CHECKPOINT_TOKEN_NAME:-sw}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
# --vlm-weights / --dataset / --name 명령행 옵션이 위 설정보다 우선합니다.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "${TUNING_RUNTIME:-conda}" != docker ]]; then
    source ./scripts/activate-conda.sh
fi
exec python3 tools/pipeline.py action "$@"
