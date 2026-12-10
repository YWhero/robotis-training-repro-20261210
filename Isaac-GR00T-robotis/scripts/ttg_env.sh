#!/usr/bin/env bash
export GROOT_TTG_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GROOT_TTG_PYTHON="$GROOT_TTG_ROOT/../Isaac-GR00T/.venv/bin/python"
export PYTHONPATH="$GROOT_TTG_ROOT:$GROOT_TTG_ROOT/tests:$GROOT_TTG_ROOT/../hand_intern/model/task000650_tactile_20261006_205949/runtime_deps:$GROOT_TTG_ROOT/../hand_intern/.tools/task000608_split_deps"
export TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
