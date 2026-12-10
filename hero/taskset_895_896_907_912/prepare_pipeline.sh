#!/usr/bin/env bash
set -Eeuo pipefail
source /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/site.sh
CODE="$HERO_ROOT/taskset_895_896_907_912"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while [[ ! -f "$CODE/912_extraction_receipt.json" || ! -f "$CODE/907_extraction_receipt.json" ]]; do sleep 5; done
"$PYTHON_BIN" -u -B "$CODE/audit_raw.py" > "$CODE/raw_audit.log" 2>&1
"$PYTHON_BIN" -u -B "$CODE/convert_all.py" > "$CODE/conversion_driver.log" 2>&1
"$PYTHON_BIN" -u -B "$CODE/prepare.py" > "$CODE/prepare.log" 2>&1
"$PYTHON_BIN" -u -B "$CODE/validate_prepared.py" > "$CODE/validation.log" 2>&1
