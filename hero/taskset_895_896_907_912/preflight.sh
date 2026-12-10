#!/usr/bin/env bash
set -Eeuo pipefail
source /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/site.sh
CODE="$HERO_ROOT/taskset_895_896_907_912"
ROOT="$CODE/preflight"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while [[ ! -f "$HERO_ROOT/data/taskset_895_896_907_912/prepared/validation.json" ]]; do sleep 10; done
mkdir -p "$ROOT/tmp"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
"$PYTHON_BIN" -u -B "$CODE/benchmark.py" --root "$ROOT/benchmark" > "$ROOT/benchmark.log" 2>&1
BATCH="$("$PYTHON_BIN" -c 'import json,sys;print(json.load(open(sys.argv[1]))["micro_batch"])' "$ROOT/benchmark/chosen_batch.json")"
"$PYTHON_BIN" -u -B "$CODE/train.py" --output "$ROOT/smoke" --micro-batch "$BATCH" --effective-batch 32 --smoke --smoke-steps 2 > "$ROOT/smoke.log" 2>&1
"$PYTHON_BIN" -u -B "$CODE/train.py" --output "$ROOT/smoke" --resume "$ROOT/smoke/checkpoint-2" --micro-batch "$BATCH" --effective-batch 32 --smoke --smoke-steps 3 > "$ROOT/resume.log" 2>&1
"$PYTHON_BIN" -B "$CODE/verify_preflight.py" > "$ROOT/verification.log" 2>&1
