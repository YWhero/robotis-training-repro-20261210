#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/activate-conda.sh
python -u logs/task_20261125_more6_attention/prepare.py
data=data/task_20261125_attention_head_more6
out=results/language_attention/task_20261125_compare_more6
export PYTHONUNBUFFERED=1
for step in step1000 step0000; do
  if [[ "$step" == step1000 ]]; then
    weights=(--vlm-weights checkpoints/vision/task905_943_vision_kl-vlm.safetensors)
  else
    weights=(--checkpoint "")
  fi
  bash attention-map.sh --dataset "$data" --episodes 1 2 3 4 5 6 \
    "${weights[@]}" --attention-layer 15 --batch-size 4 --out "$out/$step"
done
