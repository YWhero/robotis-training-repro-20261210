#!/usr/bin/env bash

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
dataset_path="${DATASET_PATH:-/workspace/data/lerobot/Pick_Up_Trash_On_The_Middle_Table_Task347_Task462_Task480_TaskStay_merged_filtered}"
stage1_checkpoint="${STAGE1_CHECKPOINT:-/workspace/repo/checkpoints/groot_grounding_stage1/stage1_blocks_12_24_epoch1_step_013962.pt}"
output_dir="${OUTPUT_DIR:-/workspace/repo/checkpoints/groot_pickup_trash_stage2_frozen_vision}"
base_model_path="${BASE_MODEL_PATH:-nvidia/GR00T-N1.7-3B}"
backbone_model_name="${BACKBONE_MODEL_NAME:-Qwen/Qwen3-VL-2B-Instruct}"
action_chunk_size="${ACTION_CHUNK_SIZE:-40}"
tune_diffusion_flag=(--no-tune-diffusion-model)
if [[ "${TUNE_DIFFUSION_MODEL:-0}" == "1" ]]; then
    tune_diffusion_flag=(--tune-diffusion-model)
fi

if [[ ! -d "$dataset_path" ]]; then
    echo "Dataset not found: $dataset_path" >&2
    exit 1
fi
if [[ ! -f "$stage1_checkpoint" ]]; then
    echo "Stage-1 checkpoint not found: $stage1_checkpoint" >&2
    exit 1
fi
if [[ ! -f "$dataset_path/meta/episodes.jsonl" ]]; then
    echo "Dataset must be converted to LeRobot v2.1 first: $dataset_path" >&2
    echo "Run the conversion command documented in examples/CYCLO/ffw_sg2_rev1_arms16/README.md" >&2
    exit 1
fi
if [[ ! "$action_chunk_size" =~ ^[0-9]+$ ]] || (( action_chunk_size < 1 || action_chunk_size > 40 )); then
    echo "ACTION_CHUNK_SIZE must be an integer between 1 and 40: $action_chunk_size" >&2
    exit 1
fi

cp "$repo_dir/examples/CYCLO/ffw_sg2_rev1_arms16/modality.json" "$dataset_path/meta/modality.json"

cd "$repo_dir"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ACTION_CHUNK_SIZE="$action_chunk_size"
exec python gr00t/experiment/launch_finetune.py \
    --base_model_path "$base_model_path" \
    --backbone_model_name "$backbone_model_name" \
    --dataset_path "$dataset_path" \
    --embodiment_tag NEW_EMBODIMENT \
    --modality_config_path examples/CYCLO/ffw_sg2_rev1_arms16/ffw_sg2_rev1_arms16_config.py \
    --stage1_grounding_checkpoint "$stage1_checkpoint" \
    --no-tune-llm \
    --no-tune-visual \
    "${tune_diffusion_flag[@]}" \
    --num_gpus "${NUM_GPUS:-1}" \
    --output_dir "$output_dir" \
    --max_steps "${MAX_STEPS:-10000}" \
    --save_steps "${SAVE_STEPS:-1000}" \
    --save_total_limit "${SAVE_TOTAL_LIMIT:-5}" \
    --global_batch_size "${GLOBAL_BATCH_SIZE:-1}" \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}" \
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-2}" \
    --learning_rate "${LEARNING_RATE:-0.0001}" \
    --optim "${OPTIM:-sgd}" \
    --state_dropout_prob "${STATE_DROPOUT_PROB:-0.2}" \
    --no-use_wandb \
    "$@"
