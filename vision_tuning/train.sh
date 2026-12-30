#!/usr/bin/env bash
# Invoked by the root run.sh in a vision-only Python environment.
set -euo pipefail
IFS=: read -r -a datasets <<< "$VISION_DATA"
[[ $VISION_DATA != *: ]] || { echo "Empty dataset path" >&2; exit 1; }
for path in "${datasets[@]}"; do
  [[ $path == /* && -d $path ]] || { echo "Expected an absolute dataset directory: $path" >&2; exit 1; }
  python3 tools/check_training_inputs.py "$path" --masks
done
[[ $1 != vision-check ]] || exit 0
: "${VISION_NAME:?Choose a new vision run name}"
[[ $VISION_NAME =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid VISION_NAME" >&2; exit 1; }
output=${VISION_OUTPUT:-"$PWD/checkpoints"}
weights="$output/$VISION_NAME-vlm.safetensors"
run="$output/$VISION_NAME"
if [[ $output != /* || -e $run || -e $weights || -e ${weights%.safetensors}.json ]]; then
  echo "Use an absolute VISION_OUTPUT and an unused VISION_NAME" >&2
  exit 1
fi
mkdir -p "$output"
mkdir "$run"
python3 gr00t/experiment/launch_finetune.py \
  --base-model-path nvidia/GR00T-N1.7-3B --dataset-path "$VISION_DATA" \
  --embodiment-tag NEW_EMBODIMENT --modality-config-path "$PWD/configs/sh5_vision.py" \
  --num-gpus 1 --output-dir "$output" --experiment-name "$VISION_NAME" \
  --max-steps 1000 --save-steps 500 --save-total-limit 2 \
  --global-batch-size 8 --gradient-accumulation-steps 8 \
  --learning-rate 1e-5 --warmup-ratio 0.00625 --weight-decay 1e-5 --optim adamw_torch \
  --state-dropout-prob 0 --dataloader-num-workers 0 --shortest-image-edge 256 \
  --crop-fraction 0.9 --no-letter-box-transform --no-tune-llm --tune-visual \
  --no-tune-projector --no-tune-diffusion-model --no-tune-vlln \
  --attn-supervision-layers 15 --attn-supervision-weight 1.0 --vision-kl-only \
  --no-ttrtc-enabled --shard-size 128 --num-shards-per-epoch 100000 --attn-supervision-loss kl
python3 tools/extract_vlm.py "$run/checkpoint-1000" "$weights"
printf 'SH5_VLM=%s\n' "$weights"
