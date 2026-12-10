#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

exec bash run.sh train B \
    --run runs/b_container_5k_mb8_acc4 \
    --steps 5000 --batch 8 --grad-accum 4 \
    --eval-steps 1000 --save-steps 2500 "$@"
