#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
bash attention-map.sh \
  --dataset data/refilling_inference_20261113_attention_head \
  --episodes 0 1 2 \
  --checkpoint checkpoints/groot/refilling_bottles_tuned_30k_recorded_processor \
  --out results/language_attention/refilling_inference_20261113_recorded_model
