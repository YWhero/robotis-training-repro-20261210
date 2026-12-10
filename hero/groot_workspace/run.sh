#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The original Docker launcher is kept under originals. The restored execution
# tree uses the pinned native .venv so it works without a Docker daemon/image.
case "${1:-help}" in
    train)
        shift
        script=train_groot_n17.sh
        case "${1:-}" in
            train_groot_n17.sh|train_groot_n17_726_729_right_arm_only.sh|train_groot_n17_3cam_mask_vlm.sh)
                script="$1"; shift ;;
        esac
        exec "${SCRIPT_DIR}/${script}" "$@"
        ;;
    python)
        shift
        exec "${SCRIPT_DIR}/run_python.sh" "$@"
        ;;
    help|--help|-h)
        cat <<'EOF'
Usage: ./run.sh train [train_groot_n17*.sh] [--dry-run]
       ./run.sh python path/to/helper.py [arguments]
Native training uses hero/Isaac-GR00T/.venv and environment overrides.
Set DATASET_PATH before training. The old Docker wrapper is in originals.
EOF
        ;;
    *) echo "ERROR: unknown mode $1; use --help." >&2; exit 2 ;;
esac
