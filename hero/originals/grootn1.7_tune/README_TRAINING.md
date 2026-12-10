# GR00T N1.7 Stage-2 training

`train_groot_n17_3cam_arms16_h40_stage1vision.sh` trains the same action stack as
the existing `/root/groot_workspace` 3-camera run, with these intentional
changes:

- load Stage-1 visual blocks 12 through 24 before action training;
- keep the entire vision tower frozen during Stage 2;
- train 40 future steps of 16-dimensional dual-arm actions;
- explicitly use `adamw_torch` (not SGD and not `adamw_torch_fused`).

GR00T internally pads state/action vectors to its model-wide maximum dimension
of 132. The action tensor is therefore `[B, 40, 132]`, while `action_mask`
activates exactly the first 16 dual-arm dimensions at every one of the 40
timesteps. Loss is computed only over those 40 x 16 active values.

The three camera inputs are `cam_left_head`, `cam_left_wrist`, and
`cam_right_wrist`. Only `arm_left` (8-D) and `arm_right` (8-D) are selected from
the 22-dimensional dataset state/action arrays.

The script reuses packages from `/root/Isaac-GR00T/.venv`, but sets `PYTHONPATH`
and checks at startup that all GR00T source code resolves from
`/root/grootn1.7_tune/Isaac-GR00T`.

## Check configuration without starting training

```bash
cd /root/grootn1.7_tune
DRY_RUN=1 USE_TMUX=0 ./train_groot_n17_3cam_arms16_h40_stage1vision.sh
```

## Start training

Wait until the Stage-1 checkpoint transfer is complete, then run:

```bash
cd /root/grootn1.7_tune
./train_groot_n17_3cam_arms16_h40_stage1vision.sh
```

The default tmux session is `groot_n17_3cam_arms16_h40_stage1vision` and the
default log is
`/root/grootn1.7_tune/logs/groot_n17_3cam_arms16_h40_stage1vision.log`.

For a one-step smoke test with a separate output directory:

```bash
cd /root/grootn1.7_tune
USE_TMUX=0 MAX_STEPS=1 GLOBAL_BATCH_SIZE=1 DATALOADER_NUM_WORKERS=0 \
SMOKE_AUDIT=1 SKIP_FINAL_SAVE=1 SAVE_STEPS=1000 \
OUTPUT_DIR=/root/grootn1.7_tune/checkpoints/smoke-test \
./train_groot_n17_3cam_arms16_h40_stage1vision.sh
```

The smoke run writes `smoke_audit.json` with the observed camera count, active
action horizon/dimensions, optimizer class, loss, and gradient/freeze audit. It
does not write the multi-gigabyte final model when `SKIP_FINAL_SAVE=1`.
