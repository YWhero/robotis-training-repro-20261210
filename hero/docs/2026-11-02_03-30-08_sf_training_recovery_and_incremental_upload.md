# SF training recovery and incremental checkpoint publication

Created: 2026-11-02 03-30-08 KST. This is a live recovery record, not a completion report.

## Verified facts

- The SF first phase completed 50,000 optimizer steps. Its phase-2 attempts reached a complete 74,000-step checkpoint, then failed at checkpoint save with `NameError: name 'args' is not defined` in `taskset_786_790_864_866_unified/train.py`. The continuation log contains 24 occurrences. The two-view queued trainer contained the same latent defect.
- The requested 60,000-step milestone was not preserved. Complete milestone bundles exist at 20,000 and 40,000. Complete checkpoints at 44,000 and 74,000 were validated and hardlinked to `training/recovery_archive/` before recovery.
- An early alias cleanup condition treated the old 74,000-step checkpoint as evidence of a new replay checkpoint, removing `continuation_resume/checkpoint-50000` before it could be loaded. The original 44,000-step first-phase checkpoint remains valid.
- Both corrected trainers completed fresh two-step smoke tests including checkpoint save. Peak reserved memory was about 38.0 GiB for SF and 36.0 GiB for two-view. Temporary smoke checkpoint payloads were removed after validation; their logs remain.

## Decisions and current automation

- The SF trainer's nested checkpoint method now uses its `smoke` closure parameter. The phase-2 alias is retained until a validated new 60,000-step milestone exists.
- Reconstruct 50,000 from the complete 44,000 checkpoint under the same experiment, then replay phase 2 to create a genuine 60,000 milestone before proceeding to 100,000. The 74,000 rollback artifact stays separate from Trainer's checkpoint rotation. The replay is not bitwise identical because the iterable sampler reseeds on resume.
- `milestone_uploader.py` uploads complete 20k, 40k, 60k and 100k bundles individually to the public `Dongkkka` repository as they appear, verifies remote size and content hashes, and writes per-step receipts. The final publication uploads final and best validation bundles, verifies all milestones, then runs its existing cleanup. The queued two-view job remains gated on the SF 100k completion, verified upload, and cleanup receipts.

## Evidence and unresolved status

- Primary logs: `groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k/continuation_50k_to_100k.log`, `rebuild_44k_to_50k.log`, and `milestone_upload.log` in the same run root.
- State/receipts: `training/recovery_rewind.json`, `training/milestone_uploads/step_*.json`, `training/continuation_status.json`, and the two experiments' `extension_plan.json` / `queue_plan.json`.
- W&B: https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/0e90f2f70d24
- Training and publication were still ongoing at this record's creation. The remote per-step receipts, 100k final/best, and queued run results must be checked later. Automatic deletion of the 44k/74k rollback archive was rejected by approval review and remains unresolved; it is retained.
