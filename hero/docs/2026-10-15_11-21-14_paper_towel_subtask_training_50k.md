# Paper-towel insertion: subtask-conditioned GR00T N1.7 training

Created 2026-10-15_11-21-14 KST. Server-side training only; no robot execution.

Verified data and decisions

The user requested Tasks784/789/790/808/809, LeRobot v2.1,24-step action chunks,15Hz targets,
50,000 optimizer steps, W&B, tmux, public Dongkkka upload of final and best validation checkpoints,
complete resume state, and cleanup only after upload verification. All writes stay under hero.
Task808 was supplied as MCAP and converted with the existing Cyclo converter into101 episodes at15FPS.
The first encoder attempt failed; the successful conversion uses hero-local wrappers around system FFmpeg/libx264.
MCAP dependencies added only to hero's private environment: mcap1.5.0, mcap-ros2-support0.5.7,
lz4 4.4.5, zstandard0.25.0. Shared sources/environments and other jobs were not changed.

Source episode counts:784=100,789=100,790=98,808=101,809=99. Archives were SHA256/CRC checked.
Full video inventory revealed77 Task809 episodes with unequal video/Parquet lengths after its episode20 deletion.
Maximum shortfall was65 frames. Equal lengths alone do not establish correspondence; raw809 episodes20–98
are quarantined rather than guessed or truncated. One duplicate four-video recording was also found at809/98.
Only809 episodes0–19 are retained; all other four sources are retained. Original source files remain intact.
All1,676 selected streams match their Parquet lengths and15FPS, and40 representative streams were decoded.

Final split (whole episode, seed42, source-stratified): train377/86,854 frames; validation42/9,629 frames.
Per-source train/validation:78490/10,78990/10,79088/10,80891/10,80918/2.
No recording fingerprint overlaps splits. Statistics use training only; validation inherits them.
This split measures held-out episodes, not an independent new-session or calibrated-position generalization test.

Official subtask path and input contract

The [official episode loader](https://github.com/NVIDIA/Isaac-GR00T/blob/main/gr00t/data/dataset/lerobot_episode_loader.py)
supports language.sub_task from per-episode start/end/text spans. We convert source subtask_index and
meta/subtasks.parquet into those spans. All419 selected episodes contain align+insert, release+settle, and retreat.
The native loader extends the next instruction backward by half an action horizon:12 frames,0.8s here.
That boundary anticipation is retained. No excluded gap or different episode is joined into a horizon.
Subtask instruction is supplied at inference too; phase switching is an external supervisor/operator responsibility,
not a newly trained phase classifier. Validation selects one fixed window per phase per held-out episode (126 windows)
with eval image transforms and fixed diffusion RNG; training RNG is restored after evaluation.

Three ordered cameras remain left-head,left-wrist,right-wrist. Right-head is stored as source evidence but unused.
Right-arm state8D and absolute right-arm action8D are joint1–7 plus gripper, sliced from original columns8:16.
Left arm is excluded from both state and action. Its within-source joint variation is at most0.0004434rad;
with a fixed robot-side pose it adds little information and measurement jitter may be amplified by normalization.
This is a task-specific choice, not evidence that left state is always unhelpful. Changing the fixed left pose
requires contract review. The external robot controller must continue holding the left pose.

Chunk24 at15Hz represents1.6s. Pretrained padded network capacity40x132 is retained; processor masks/selects24x8.
Training target timestamps do not enforce robot-side publishing frequency or choose an execution window.
The [official modality guide](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/data_config.md)
allows selecting state/action groups independently.

Training and artifacts

50,000 optimizer steps; microbatch4 x accumulation8 = effective32. BF16/TF32; AdamW; action LR1e-4,
vision LR1e-5; cosine, warmup5%, weight decay1e-5, grad clip1. Image256, crop fraction0.95, existing ColorJitter,
state dropout0.2. LLM frozen; last4 vision blocks20–23 and main merger plus action head/projector are trained.
This selective vision tuning is a workspace adaptation, not a claim that4 blocks are NVIDIA's universal default.
See [official finetune defaults](https://github.com/NVIDIA/Isaac-GR00T/blob/main/gr00t/configs/finetune_config.py).

Two-step full-size GPU training, checkpoint save, and actual2→3 step optimizer/scheduler/RNG resume passed.
Peak allocated34.64GiB/reserved35.35GiB. These smoke runs used the initial split before Task809 quarantine;
new filtered input subsequently passed contract checks and is the only input to the50k job.
Five focused tests passed: recording separation, native subtask-language coverage, right-only input/output,
train-only statistics, and remote checksum failure gates. Finite selected vision/action gradients were verified.
Full50k results, final/best checkpoints, upload and cleanup are pending while training runs.

Run: `/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k`
Tmux: `hero_pt_20261015_110700`; socket `/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/.tmux/taskset.sock`.
[W&B run](https://wandb.ai/donggunkim-kyung-hee-university/hero-groot-paper-towel/runs/2ede09099398). [Reserved public HF destination](https://huggingface.co/Dongkkka/GR00T-N1.7-PaperTowel-784-789-790-808-809-24x15-50k-20261015-110700).
The repository currently reserves the name; model publication follows successful50k completion.

Every1,000 steps: fixed held-out masked normalized flow-matching loss; retain best and latest complete checkpoints.
Best is this loss proxy, not measured robot success. Checkpoints include model, processor/statistics/modality,
optimizer, scheduler, RNG, trainer state, recipe, source/data identities and inference contract.
Native iterable resume reseeds and does not reproduce prefetched sample order bitwise.

The tmux pipeline publishes final/ and best_validation/ plus reproduction code, pinned source diff,
requirements, exact split/quality provenance and checksums. Every remote file size and LFS SHA256 or Git blob SHA1
must match before cleanup. Upload retries preserve all artifacts on failure. Only then remove redundant LeRobot ZIPs (keep the verified original808 MCAP ZIP),
expanded raw808 MCAP scratch, failed conversion scratch, smoke outputs and temporary upload links. Keep selected data,
converted808, source809 evidence, actual final/best local checkpoints, code and logs.

Reproduction and monitoring

```bash
tmux -S /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/.tmux/taskset.sock attach -t hero_pt_20261015_110700
tail -f /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k/pipeline.log
```

Read pipeline_status.json for training/publishing/complete_uploaded_and_cleaned or failure state.
Do not start a second identical job. To resume a complete checkpoint, use the run's code/train.py with
--resume CHECKPOINT --output NEW_HERO_OUTPUT, same micro/effective batch and dataset receipt.
Set HERO_TRAIN_DATASET to the exact selected input. max_steps means total target, not additional steps.
When downloading final from HF, also download best_validation to retain historical best state.
Extending beyond50k requires explicitly reviewing the new scheduler/LR target.

Verified live startup: W&B reported optimizer step270/50,000, loss0.9502, and a running state.
