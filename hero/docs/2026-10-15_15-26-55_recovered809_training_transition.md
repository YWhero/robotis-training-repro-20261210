# Continue training with repaired Task809

Created 2026-10-15T15:26:55+09:00 (Asia/Seoul).

Execution status: 2026-10-15T15:32:13+09:00: checkpoint15000 resumed successfully; actual optimizer step15080, loss0.0605, W&B running. Processor statistics exactly unchanged;150 validation windows verified.

## Verified input and project decisions

The user requested applying the repaired809 to the current training. Only this training's own process tree is authorized for the checkpoint-boundary switch; other jobs remain untouched. The original source and old training input are retained.

The new input is `hero/data/taskset_784_809/prepared_recovered`: **447 training episodes/103,552 frames,50 held-out episodes/11,416 frames**. Task809 contributes88 train+10 validation episodes,98 total. Raw numeric20/original recording21 remains omitted because its videos are missing. All four stored cameras are retained; the model consumes left head,left wrist,right wrist and right-state/action8D at15FPS with24 valid actions.

All old377 training and42 validation members and their indices are preserved. Seed80942 assigns the newly recovered78 recordings:70 train,8 validation. Numeric and complete four-camera video fingerprints are unique and split-disjoint. Representative new videos decode in both splits. Seven focused contract tests passed (see transition_tests.log).

Normalization is intentionally frozen to the original377 training episodes, which remain a strict subset of the expanded447 training episodes. No validation data enters normalization. This avoids changing the meanings of learned input/output coordinates and keeps optimizer continuation and the historical validation comparison consistent.

The original42 held-out episodes/126 fixed subtask windows retain the primary `eval/loss` and best-checkpoint ranking, with the same fixed transforms, diffusion seed and noise ordering. The additional8 held-out episodes/24 windows are reported separately as `eval/recovered_809_loss`; all50/150 windows also produce `eval/expanded_loss`. A best checkpoint may predate the transition; its own recipe and dataset receipt remain authoritative.

## Continuation

Wait for optimizer step15,000 and a complete saved model+processor+optimizer+scheduler+RNG+trainer-state bundle. Verify the owned trainer PID/start time and tmux ancestry, then stop only that trainer tree, let the old pipeline exit, and launch the frozen `code_recovered_809/run_pipeline.sh` in the same private tmux session's `recovered_809` window. W&B run identity and output directory stay the same.

Resume to **total50,000 steps**, leaving35,000 optimizer updates with the expanded data. The sampler restarts its iterable sequence; this is not bitwise replay of prefetched samples. No weights-only restart or scheduler reset is intended. The explicit dataset-transition manifest allows only the verified receipt change and preserves microbatch4,effective batch32,chunk24 and15FPS.

Public final+best upload to Dongkkka remains chained after successful50k completion, including both phases' recipes/source snapshots, recovery evidence and resume state. Cleanup remains gated on successful remote size/hash verification. Checkpoint-specific lineage is preserved if best predates the transition.

```bash
tmux -S /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/.tmux/taskset.sock attach -t hero_pt_20261015_110700
```

[W&B](https://wandb.ai/donggunkim-kyung-hee-university/hero-groot-paper-towel/runs/2ede09099398). Use Ctrl+B then D to detach without stopping training.

## Primary evidence and reproduction

- [Expanded input receipt](../data/taskset_784_809/prepared_recovered/receipt.json)
- [Task809 recovery audit](../taskset_784_809/recovery_809/audit.json)
- [Composition code](../taskset_784_809/apply_recovered_data.py)
- [PID-scoped transition code](../taskset_784_809/switch_recovered_run.py)
- [Focused test output](../taskset_784_809/recovery_809/transition_tests.log)
- [Run directory](../groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k) — recovery_transition_plan.json, dataset_transition_status.json, recovery_transition.log; training/dataset_transition.json records the actual checkpoint.

The original GR00T loader and frozen local source remain the authoritative preprocessing implementation. See the saved recipe/native commit, unchanged inference_contract.json, original code/ and code_recovered_809/ snapshots. No robot deployment or powered execution was performed.
