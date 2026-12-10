# GR00T N1.7 Stage-2 training on this server

The restored environment is ready for configuration/import checks. Actual dataset loading,
training, historical batch capacity and optimizer resume have not been validated.
Original server instructions are preserved in `../originals/grootn1.7_tune/README_TRAINING.md`.

Use the private environment and wrappers; no installation in the parent workspace is needed:

```bash
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero
source ./site.sh
python3 -B restore_tools/check_profiles.py
```

| Wrapper under `grootn1.7_tune/` | Active action steps | Active dimensions | Additional initializer |
| --- | --- | --- | --- |
| `train_groot_n17_3cam_arms16_h20_basevision.sh` | 20 | 16 | None |
| `train_groot_n17_3cam_arms16_h20_stage1vision.sh` | 20 | 16 | Stage1 blocks 12–24 |
| `train_groot_n17_3cam_arms16_h40_stage1vision.sh` | 40 | 16 | Stage1 blocks 12–24 |

All use camera order `cam_left_head`, `cam_left_wrist`, `cam_right_wrist`,
state/action order `arm_left` then `arm_right`, 8 dimensions per arm,
and absolute joint actions. Model actions are padded to `[B, 40, 132]`;
only the selected time steps and 16 arm dimensions are active in the loss.
The model's full 40-step capacity does not change the configured 20-step target.

Tune wrappers select `hero/grootn1.7_tune/Isaac-GR00T`, while sharing only
`hero/Isaac-GR00T/.venv` packages. They freeze vision/LLM and train the projector
and action head using `adamw_torch`. They do not use the parent workspace's venv.
Stage1vision requires its excluded initializer; basevision does not require it or SAM2.

Inspect a launch with your selected dataset before running it:

```bash
DATASET_PATH="$HERO_ROOT/data/YOUR_DATASET" \
  bash grootn1.7_tune/train_groot_n17_3cam_arms16_h20_basevision.sh --dry-run
```

After data validation and resource availability have been established, the same wrapper
accepts a bounded check using `MAX_STEPS=1 GLOBAL_BATCH_SIZE=1`,
`DATALOADER_NUM_WORKERS=0 SMOKE_AUDIT=1 SKIP_FINAL_SAVE=1 SAVE_STEPS=1000`
and a separate `OUTPUT_DIR` inside hero. No such training was started during restoration.
`SKIP_FINAL_SAVE=1` is for this tune smoke check only, not a production training setting.

`source site.sh` defaults to one GPU process, two workers and foreground execution.
The original global batch argument remains 28; it is not memory-validated for this MIG.
In the original trainer, per-device microbatch is `GLOBAL_BATCH_SIZE / NUM_GPUS`
and effective batch is `GLOBAL_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS`.
Changing accumulation without reducing the batch argument changes effective batch.

All outputs, dataset metadata, caches and temporary files must stay inside hero.
See `logs/profile_readiness.json` for current missing inputs and
`logs/profiles/` for the six restored default launch plans.
