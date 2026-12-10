#!/bin/bash
set -e
IMAGE_NAME="gr00t-train:1.7"
DATASETS_DIR=${DATASETS_DIR:-/root/groot_workspace/datasets}
CHECKPOINTS_DIR=${CHECKPOINTS_DIR:-/root/groot_workspace/checkpoints}
LOGS_DIR=${LOGS_DIR:-/root/groot_workspace/logs}
mkdir -p "$DATASETS_DIR" "$CHECKPOINTS_DIR" "$LOGS_DIR"

DOCKER_ARGS=(
    --gpus all
    --ipc=host
    --ulimit memlock=-1
    --ulimit stack=67108864
    --network host
    -v "$DATASETS_DIR":/data/datasets
    -v "$CHECKPOINTS_DIR":/data/checkpoints
    -v "$LOGS_DIR":/data/logs
    -e NVIDIA_VISIBLE_DEVICES=all
    -e WANDB_API_KEY="${WANDB_API_KEY:-}"
    -e HF_TOKEN="${HF_TOKEN:-}"
)

if [ "$1" = "train" ]; then
    shift
    echo "GR00T 학습 모드로 실행"
    docker run --rm "${DOCKER_ARGS[@]}" "$IMAGE_NAME" \
        /workspace/scripts/docker_train.sh "$@"
else
    echo "GR00T 인터랙티브 모드"
    docker run --rm -it "${DOCKER_ARGS[@]}" "$IMAGE_NAME" /bin/bash
fi
