# Paper towel basket: extend the total target to 210,000 steps

Created 2026-11-06_16-00-27 KST. The additional phase is queued, not yet running.

## Verified facts

- User requested 210,000 total optimizer steps with other training settings unchanged and minimal disruption from changing the schedule. At inspection the existing trainer PID 32954 was around step 145,170; it continues toward its original 150,000 endpoint. No active training, uploader or supervisor was stopped.
- The original 150k cosine is already near zero. Its saved step-120k scheduler has base group LRs [1e-5,1e-5,1e-4,1e-4], absolute scheduler epoch120000 and matching optimizer state. Fixed held-out action loss: 30k .072787, 60k .057277, 90k .052064, 120k .053770. Improvement has plateaued; a benefit from extra steps is not established.
- Three CPU regressions passed: smooth/bounded LR curve, original zero-LR boundary restoring optimizer moments, and an extra-phase checkpoint restoring the exact next LR. Three publication regressions passed. A real source bundle was generated, its hashes checked twice for retry stability, and its resume guide/source members verified.
- tmux window `extend210k` now runs the queued controller. Its status file is `/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_895_896_907_912/2026-11-05_09-46-05_fulltask_right8_150k/extension_status.json`. tmux `progress` ETA now targets210000 while the original recipe remains150000 until the phase transition.

## Decision

- Preserve the entire original 0–150k optimization and final150k checkpoint. Wait for its complete checkpoint, verified public publication, and natural exit of the original processes and cleanup. Resume that exact150k checkpoint, preserving model, optimizer moments, scheduler global step, RNG and the same W&B identity.
- Additional 60k updates use a smooth low-amplitude LR tail. At150000 LR remains0. Over1000 steps, cosine rise reaches action1e-6 / vision1e-7 (1% of the original maximum group LRs); cosine decay then reaches0 at210000. Value and slope are continuous at the boundary and rise/decay join. This conservative choice is a project decision informed by the near-zero current LR and validation plateau, not a claim that this is the optimal extension.
- Batch32, accumulation1, workers0, dataset/whole-recording split, three ordered cameras, absolute right-arm+gripper state/action8, chunk24 at15Hz, vision tail4, frozen LLM, normalization/augmentation and SF-disabled status remain unchanged. Save/evaluate/public-upload at180k and210k, retaining all earlier remote checkpoints and the validation best.
- Same [W&B](https://wandb.ai/youngwoong95-hanyang-university/hero-groot-paper-towel/runs/53ebfec511da) and [public HF repository](https://huggingface.co/Dongkkka/GR00T-N1.7-PaperTowelBasket-895-896-907-912-RightArm8-150k-20261105); the existing path/repository name retains `150k` for link compatibility. New root metadata/model card will identify the210k target when continuation starts.
- Resume source: `/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_895_896_907_912/2026-11-05_09-46-05_fulltask_right8_150k/training/checkpoint-150000`. Original phase metadata is copied to `phases/initial_150k/` before updating active recipe. The publisher uses the tested retry-safe checksum fix without replacing any running publisher. Code and SHA-256 plan: `../taskset_895_896_907_912/train_210k.py`, `continuation_schedule.py`, `publish_210k.py`, `extend_to_210k.py`, and run `extension_plan.json`.
- Free disk measured44GiB. The continuation uses the existing32GiB pre-save reserve rather than the initial launch's conservative90GiB gate. In-place retention keeps best/latest; after each verified new upload, the prior local checkpoint is removed. Training parameters and checkpoint payload completeness are unchanged. Resource checks wait if the continuation cannot safely start.

## Assumptions and unresolved status

- The native iterable sampler reseeds on resume, so exact sample order and bitwise replay are not preserved; optimizer/scheduler/RNG/global-step restoration is explicit and audited. The new phase writes `continuation_resume_audit.json` before the uploader starts.
- The150k boundary, actual GPU continuation,180k/210k checkpoints and final publication have not occurred at this record. The detached controller handles them automatically and reports failures without discarding complete checkpoints. ETA is an estimate and does not predict all future publication time.
- User-authorized goal is210k; the conservative LR tail can limit disruption but cannot guarantee improved held-out or robot performance. Best validation checkpoint remains preserved.

Primary evidence: run `training/validation_history.jsonl`, `extension_plan.json`, `extension_status.json`; [PyTorch LambdaLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html) and [cosine warm restarts paper](https://arxiv.org/abs/1608.03983). The exact implementation and optimizer-state checks are the local pinned runtime tests, not a promise from that paper.
