# Unified full-task GR00T N1.7 + Spatial Forcing training launch

## Verified facts

- Runtime is `robotis-container` (`Robotis`, Docker scope `docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope`). The active CUDA device is one B200 `3g.90gb` MIG slice. No other process was stopped for this run.
- Sources 786, 790, 864 and 866 yielded 405 converted episodes. Four timing-invalid episodes were excluded from the composed training input, leaving 360 train and 41 validation episodes. Whole original recordings are split; exact duplicate count is zero. The unified input has 58,749 train and 6,747 validation 24-step starts. Its validation decoded 72 representative video frames and checked numeric values, schema, 15 fps, and source-gap safety. See `../data/taskset_786_790_864_866/prepared_unified/receipt.json` and `validation.json`.
- Every frame supplies one instruction: “Insert the paper towel roll onto the holder spindle in one smooth attempt, release it, wait until it settles, and retreat the right arm safely.” GR00T's `language.task` loader was checked on a real episode. The input cameras are `cam_left_head`, `cam_left_wrist`, and `cam_right_wrist`; state and 24-step 15 fps action are the 8D absolute right arm plus gripper. The fixed left arm is excluded.
- New run: `../groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k`. A two-step full forward/backward/save smoke and a checkpoint resume to step 3 passed. Peak GPU reserved was 38.00/37.68 GiB. The full 50,000-step process started as PID 615909 with microbatch 2, effective batch 32, 1,000-step fixed validation/checkpoint interval. W&B was remotely verified running under `heroywkim@hanyang.ac.kr`: https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/0e90f2f70d24 .
- Previous subtask-conditioned experiment stopped at its completed 3,000-step checkpoint, and its 2,000/3,000 checkpoints plus smoke/temp directories were removed after the unified run was confirmed active. 44.92 GiB was freed. Old logs, recipes, source/target W&B run references, and datasets remain; see `../groot_workspace/checkpoints/taskset_786_790_864_866/2026-10-29_13-49-38_sf50k/superseded_cleanup.json`.

## Project decisions

- This is a new run from the GR00T N1.7 base, rather than a resume of the former subtask-conditioned checkpoint. Each full original recording has one task label. A 24-step window may cross a former subtask boundary only when the raw recording gap is at most 0.2 s; larger raw gaps remain cuts to avoid training on discontinuous motion. SF uses a frozen VGGT-1B teacher during training only. Best checkpoint selection uses fixed validation action loss, excluding the SF auxiliary loss.
- The tmux pipeline will upload final and best resumable checkpoints publicly to `Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-Unified-SF-50k-20261029` after 50,000 steps, verify remote hashes, and then remove only redundant files listed in its cleanup receipt. The first 1,000-step checkpoint has a separate verifier.

## Assumptions and unresolved status

- The 0.2 s gap cutoff follows the audited source timing rule. Powered-robot success remains unmeasured. At record creation, the full run is active and its first 1,000-step validation/checkpoint has not yet completed; `first_checkpoint_verified.json` and `training/checkpoint_status.json` will provide the result later. ETA is provisional until enough steady-state steps accumulate.

Primary sources: [GR00T reference](https://github.com/NVIDIA/Isaac-GR00T), [Spatial Forcing paper](https://arxiv.org/abs/2510.12276), [Spatial Forcing implementation](https://github.com/OpenHelix-Team/Spatial-Forcing).
