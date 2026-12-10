#!/usr/bin/env bash
set -euo pipefail

WORKSPACE=/root/groot_workspace
REPO=/root/Isaac-GR00T
OUTPUT="${WORKSPACE}/checkpoints/Groot-n17-PaperTowelRoll-Tasks726-729-RightArmOnly-Filtered-Step4000-Recovery"
DATASET="${WORKSPACE}/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered"
LOG="${WORKSPACE}/logs/groot_n17_726_729_recovery_step4000.log"
STATUS="${WORKSPACE}/logs/groot_n17_726_729_recovery_step4000.status"
PYTHON="${REPO}/.venv/bin/python"
export PATH="${REPO}/.venv/bin:${PATH}"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HF_XET_HIGH_PERFORMANCE=1
unset HF_HUB_ENABLE_HF_TRANSFER
export LOGURU_LEVEL=INFO
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
mkdir -p "${OUTPUT}"
exec > >(tee -a "${LOG}") 2>&1
trap 'printf "failed\n" > "${STATUS}"' ERR
printf 'training_to_4000\n' > "${STATUS}"
cd "${REPO}"
"${PYTHON}" -m torch.distributed.run --nproc_per_node=2 --master_port=29500 \
    "${WORKSPACE}/train_with_step_stop.py" \
    --gr00t-repo "${REPO}" --stop-at-step 4000 \
    --base-model-path nvidia/GR00T-N1.7-3B \
    --dataset-path "${DATASET}" \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "${WORKSPACE}/groot_n17_modality_config_3cam_right_arm_only.py" \
    --num-gpus 2 --output-dir "${OUTPUT}" --max-steps 20000 \
    --global-batch-size 96 --dataloader-num-workers 8 \
    --save-steps 1000 --save-total-limit 2 \
    --learning-rate 1e-4 --state-dropout-prob 0.1
printf 'checkpoint_ready\n' > "${STATUS}"
"${PYTHON}" "${WORKSPACE}/package_upload_step4000.py" --output-dir "${OUTPUT}"
printf 'uploaded_and_verified\n' > "${STATUS}"
