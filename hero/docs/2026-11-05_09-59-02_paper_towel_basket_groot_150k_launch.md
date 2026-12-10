# Paper towel basket GR00T N1.7 training

Created 2026-11-05_09-59-02 KST. This records an active training launch.

## Verified facts

- User-selected MCAP Tasks 000895, 000896, 000907 and 000912 downloaded with matching archive SHA-256. Each has 100 recordings, all with one identical full-task instruction. Raw camera timestamps and recording-time wrist rotations were checked. No additional rotation is applied by conversion.
- One LeRobot v2.1 input at 15 fps: 360 training episodes / 72,122 frames / 63,842 unpadded 24-step starts; 40 held-out episodes / 7,892 frames / 6,972 starts. The split is stratified 90/10 per source, using whole recordings before train-only normalization. No exact duplicates found. All numeric values/schema/video frame counts checked; 54 representative frames decoded.
- Left-arm joint state varies by at most 0.000083894 rad across all 400 recordings. The recorded held pose is in `../taskset_895_896_907_912/left_arm_analysis.json`. Left state/action are excluded from the model. Right arm joints 1–7 followed by gripper are selected from raw columns 8:16; source Parquet retains its original 22D payload. Head/lift/base are excluded. The ordered cameras are cam_left_head, cam_left_wrist, cam_right_wrist.
- Actual model horizon and saved processor horizon are both 24. Save at step 2, optimizer resume through step 3, and real-camera inference producing finite [1,24,8] actions passed. Checkpoint save no longer refers to an out-of-scope `args` name. See `../taskset_895_896_907_912/preflight/verified.json`.
- B200 MIG 3g.90gb has 89 GiB; actual enclosing cgroup has 75 GiB RAM and 3 CPU quota cores. Hero's existing Python 3.10.20 / Torch 2.7.1+cu128 runtime is used. No other worker or GPU service was stopped.
- Microbatches 4/8/16/32 measured approximately 28.0/42.5/61.8/72.5 compute samples/s. Selected microbatch 32, effective batch 32, accumulation 1, workers 0. Peak reserved VRAM was 45.12 GiB. These short measurements exclude some data-loading overhead and are not an end-to-end ETA.
- Full trainer PID 32954 started from the NVIDIA base, not smoke weights. W&B identity was remotely verified as heroywkim@hanyang.ac.kr. [W&B run](https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/53ebfec511da); [public Hugging Face destination](https://huggingface.co/Dongkkka/GR00T-N1.7-PaperTowelBasket-895-896-907-912-RightArm8-150k-20261105). Initial source package and all 21 remote source/configuration payload hashes verified.

## Decisions and reproducibility

- One complete-task prompt, no subtask partition or conditioning: “Pick up a paper towel roll from the basket using the right gripper, then retreat while holding the roll.”
- Fresh GR00T N1.7 base; action/projector train, last four vision blocks plus merger train, language model frozen. Action LR 1e-4, vision LR 1e-5, cosine, 5% warmup, state dropout 0.2, 256px images, 0.95 crop, BF16/TF32 and fused AdamW. User target is 150,000 optimizer steps. NVIDIA defaults and the workspace's prior task adaptation informed these choices; this task does not add a spatial teacher.
- Save/upload at 30k, 60k, 90k, 120k, 150k. Each package includes complete model/processor/statistics/embodiment mapping, optimizer/scheduler/RNG/trainer state, exact data receipt, validation selector, configuration, pinned source and package versions, and checksums. Verify remote sizes and LFS SHA-256/Git blob IDs before removing older local checkpoints; retain latest complete and validation best. Raw/prepared datasets remain local. Tested disposable smoke checkpoints and duplicate downloaded ZIPs were removed; their receipts/logs remain.
- Run root: `/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_895_896_907_912/2026-11-05_09-46-05_fulltask_right8_150k`. Code: `../taskset_895_896_907_912/`. Main source commit 626af89d3e914ec92eab5323e23b9ed44a7b26c8 plus existing workspace modifications, preserved in the source archive. Dataset receipt SHA-256 c3c458a29677b74259236a121ba036e57789508481ff9d43be9ea56ec78abe17.
- tmux: `tmux -S /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/.tmux/pick_895_912.sock attach -t hero_pick_895_912`. Local concise status: `python3 hero/taskset_895_896_907_912/status.py` from intern_team.

## Assumptions and unresolved status

- The inference controller must hold the same left pose. Live raw wrist images require the recording-equivalent 270-degree orientation once; already oriented images require no extra rotation. Completion, execution prefix, watchdog and post-completion behavior remain robot-runtime decisions; this is a server training job.
- Native iterable sampler restores optimizer/scheduler/RNG/global step but reseeds sample order on resume; bitwise replay is not promised. Restore the exact prepared input and historical best checkpoint alongside the selected resume step as instructed in the published resume guide.
- Training and 30k checkpoint publication are still ongoing. Held-out action loss is not a physical success rate.
- Upload retry checksum correction prepared and tested in publish_v2.py / monitor_v2.py. It excludes SHA256SUMS itself when regenerating a manifest. Automatic approval review rejected replacing the live upload/supervision processes without explicit approval; user approval was requested. Existing training remains active and unaffected.

Primary references: [NVIDIA fine-tuning source](https://github.com/NVIDIA/Isaac-GR00T), [NVIDIA base model](https://huggingface.co/nvidia/GR00T-N1.7-3B), local Cyclo robot config `../../cyclo_intelligence/shared/shared/robot_configs/ffw_sg2_rev1_config.yaml` and the run-local receipt/recipe/contract.
