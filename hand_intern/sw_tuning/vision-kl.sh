#!/usr/bin/env bash
# KL: 비전타워 전체 학습, LLM·액션 동결
# ── 여기서 설정하세요 ──────────────────────────────────────────────
# DATASET: tuning 기준 상대 경로 또는 절대 경로. 비전 학습은 검증된 마스크 입력 필요.
export DATASET="${DATASET:-data/task905_943/Task_000905_SH5_head_tactile_lerobot_v21:data/task905_943/Task_000943_SH5_head_tactile_lerobot_v21}"
export EXP_NAME="${EXP_NAME:-task905_943_vision_kl}"  # 재실행은 새 --name을 지정하거나 명시적으로 재개
# 새 비전튜닝은 항상 원본 사전학습 GR00T에서 시작합니다.
export BASE_MODEL_PATH="nvidia/GR00T-N1.7-3B"
# 기존 사용 승인된 마스크 snapshot 사용 (정식 검토 완료를 뜻하지 않음).
export ALLOW_LEGACY_MASKS="${ALLOW_LEGACY_MASKS:-1}"
export MAX_STEPS="${MAX_STEPS:-1000}"
export SAVE_STEPS="${SAVE_STEPS:-500}"  # HF에 500/1000 보존, 검증 후 로컬 최신 1개 유지
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
export HF_CHECKPOINT_REPO="${HF_CHECKPOINT_REPO-RobotisSW/Task905-943-GR00T-VisionKL-Tactile}"
export HF_CHECKPOINT_TOKEN_NAME="${HF_CHECKPOINT_TOKEN_NAME:-sw}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-8}"  # 실제 배치
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"  # 유효 배치 = 실제 배치 × 누적
export LEARNING_RATE="${LEARNING_RATE:-1e-5}"
export GPU="${GPU:-0}"
# 새 학습은 letterbox=false. 환경변수로 전달한 값은 위 기본값보다 우선합니다.
# 실행: ./vision-kl.sh             입력 검사만: ./vision-kl.sh --check
# tmux 실행: ./vision-kl.sh --background
# --dataset / --name 옵션은 위 설정보다 우선합니다. --base는 원본 모델만 허용합니다.
# 완료 후 checkpoints/vision/<실험명>-vlm.safetensors에 비전+LLM 전체 저장.
# ── 실행부 ─────────────────────────────────────────────────────────
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "${TUNING_RUNTIME:-conda}" != docker ]]; then
    source ./scripts/activate-conda.sh
fi
exec python3 tools/pipeline.py vision "$@"
