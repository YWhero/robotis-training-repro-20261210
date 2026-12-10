#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
YW_ROOT="$PWD"
source ../scripts/activate-conda.sh
cd -- "$YW_ROOT"
set -u
export PYTHONPATH="$YW_ROOT/.runtime:$YW_ROOT:$YW_ROOT/.runtime/scripts"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

command="${1:-}"
if [[ -n "$command" ]]; then shift; fi
case "$command" in
    prepare)     exec python -u prepare.py "$@" ;;
    review)      exec python -u review.py "$@" ;;
    bootstrap|check|planner|train|infer)
        python bootstrap.py
        if [[ "$command" == "bootstrap" ]]; then exit; fi
        exec python -u "$command.py" "$@"
        ;;
    *)
        echo "Usage: bash run.sh {prepare|review|bootstrap|check|planner|train|infer} [args]" >&2
        exit 2
        ;;
esac
