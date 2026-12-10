#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
[[ "$(uname -m)" == x86_64 ]] || { echo 'This environment snapshot targets Linux x86_64 and Python 3.10.' >&2; exit 1; }
tar -xzf gr00t_training_source.tar.gz
command -v uv >/dev/null || { echo 'Install uv, then run this script again.' >&2; exit 1; }
uv venv --python 3.10 Isaac-GR00T/.venv
uv pip install --python Isaac-GR00T/.venv/bin/python \
    'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.7cxx11abiFALSE-cp310-cp310-linux_x86_64.whl' --no-deps
uv pip install --python Isaac-GR00T/.venv/bin/python \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
    -r requirements_snapshot.txt
uv pip install --python Isaac-GR00T/.venv/bin/python --no-deps -e Isaac-GR00T
Isaac-GR00T/.venv/bin/python patch_qwen3_vl_b300.py
echo 'Training environment is ready. The host also needs a CUDA-compatible NVIDIA driver and FFmpeg libraries.'
