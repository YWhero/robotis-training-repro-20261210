# Taskset 784/789/790/808/809 training resume

Created 2026-10-16T17:09:49+09:00 (Asia/Seoul).

## Verified facts

The original run had stopped without a completion marker after checkpoint-16000. Checkpoint-16000 contains model shards, processor, optimizer, scheduler, RNG and trainer state; its global step is 16,000 of 50,000. The code snapshot hashes and recovered-data receipt match their recorded hashes. The recovered input contains 447 training and 50 validation episodes. The fixed primary validation metric at 16,000 is 0.056366251334400166; this is an offline loss proxy, not robot success.

Before relaunch, this container had one visible B200 MIG 3g.90gb device (89 GiB), no GPU jobs, a 75 GiB cgroup RAM limit, a three-core CPU quota and 97.68 GiB free on the shared filesystem. The previous training smoke run reserved about 35.35 GiB GPU memory. The old launcher pinned a MIG UUID that changed after reboot.

At 2026-10-16T17:09:49+09:00, a private tmux session started the unchanged recovered-809 training code from checkpoint-16000. The log reports optimizer state resumed at step 16,000 and new finite loss entries. The resumed W&B run ID is 2ede09099398. Startup observation: about 36 GiB GPU memory, 50 GiB cgroup memory and 97.7 GiB disk free; these are point-in-time values.

## Decision

The new [launcher](../taskset_784_809/resume_from_16000.sh) selects the sole assigned MIG as CUDA device 0 and uses one data-loader worker plus one OMP/MKL thread to fit the three-core quota. Microbatch 4, effective batch 32, recovered dataset, saved normalization, optimizer state and 50,000-step target remain the same. The source snapshot remains unmodified. The tmux socket is `hero/.tmux/taskset_resume_20261016.sock`, session `hero_pt_resume_16000`.

Automatic Hugging Face publication and scratch cleanup were removed from this launcher after automatic approval review rejected that combined action because this request did not explicitly approve the public destination and cleanup scope. Training and checkpoint saving are running; publication and cleanup require a separate decision.

## Assumptions and unresolved items

The cgroup's file cache is reclaimable; memory and disk availability can change while other work runs. The run must reach 50,000 and save final/best checkpoints before any final result can be reported. No robot rollout was performed.

Evidence: [run log](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/pipeline.log), [status](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/pipeline_status.json), [recipe](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/training/recipe.json), [dataset transition](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/training/dataset_transition.json).

## Subsequent authorization and live progress (2026-10-16T17:30:28+09:00)

The user explicitly authorized uploading the final and best-validation checkpoints to the existing reserved public [Dongkkka repository](https://huggingface.co/Dongkkka/GR00T-N1.7-PaperTowel-784-789-790-808-809-24x15-50k-20261015-110700), then removing those local checkpoints only after remote verification. This supersedes the earlier pending-publication note. The training run still uses the frozen `code_recovered_809`; its existing save limit retains best and latest during training, which become best and final at completion.

A separate [publication controller](../taskset_784_809/publish_after_training.sh) is waiting in tmux window `publisher`. It waits for the 50,000-step completion marker and training-only pipeline exit. The separate [publisher snapshot](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/code_publish_20261016/publish.py) uploads final and best with full processor and resume state, then checks every remote file's size and LFS SHA-256 or Git blob SHA-1. The [cleanup guard](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/code_publish_20261016/cleanup_verified_checkpoints.py) rechecks the pinned remote revision before removing only this run's `checkpoint-*` directories and `public_package` staging directory. Dataset inputs, ZIPs, code, logs and receipts remain. Failed upload preserves local checkpoints.

[Progress CLI](../taskset_784_809/progress.py) computes current step from 10-step log updates and ETA from the average pace since the latest resume. It runs in tmux window `progress`; at about 17:29 KST it showed 17,200/50,000 steps and an estimated finish around 2026-10-17 03:10 KST. ETA is approximate and changes with throughput and checkpoint saves. The current cgroup memory near its 75 GiB limit was mostly reclaimable file cache (about 62 GB file versus 16.5 GB anonymous at inspection); there was no OOM event.
