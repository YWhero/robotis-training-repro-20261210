# CYCLO FFW SG2 Rev1 Arms-Only Stage 2

This configuration is for the 16-dimensional, arms-only CYCLO datasets. It uses
three camera streams (`left_head`, `left_wrist`, and `right_wrist`) and two
eight-dimensional state/action groups (`arm_left` and `arm_right`).

GR00T N1.7 currently expects LeRobot v2.1 metadata and per-episode files. Convert
the merged v3.0 dataset once before training:

```bash
cd /workspace/repo/cyclo_brain/policy/groot/Isaac-GR00T
python scripts/lerobot_conversion/convert_v3_to_v2.py \
  --repo-id Pick_Up_Trash_On_The_Middle_Table_Task347_Task462_Task480_TaskStay_merged_filtered \
  --root /workspace/data/lerobot
```

The converter keeps the original dataset in a sibling directory whose name ends
in `_v3.0`, then installs the converted v2.1 dataset at the original path.

Run Stage 2 with the Stage-1 blocks 12-24 adapter loaded into the full GR00T
vision model. `tune_visual` is false by default, and startup validation aborts if
any visual parameter remains trainable. The launcher defaults to SGD so the
trainable projector, action decoder, and VL action layers fit in a 32 GB single
GPU without Adam optimizer states. The pretrained diffusion transformer is
frozen in this mode. Set `TUNE_DIFFUSION_MODEL=1` to tune it as well on a larger
GPU. Override `OPTIM=adamw_torch` or an 8-bit Adam optimizer only when enough
optimizer memory and the required package are available.

```bash
cd /workspace/repo/cyclo_brain/policy/groot/Isaac-GR00T
CUDA_VISIBLE_DEVICES=0 \
MAX_STEPS=10000 \
GLOBAL_BATCH_SIZE=1 \
bash examples/CYCLO/ffw_sg2_rev1_arms16/train_stage2_frozen_vision.sh
```

For a one-step smoke test, set `MAX_STEPS=1`, `GLOBAL_BATCH_SIZE=1`, and
`DATALOADER_NUM_WORKERS=0`.
