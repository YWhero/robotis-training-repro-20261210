# Actual v2.1 input restoration and holder-position comparison

> Follow-up implementation: [adaptation experiments and execution guide](2026-10-06_14-17-26_holder_adaptation_experiments.md).
> Separate inputs and four profiles are prepared based on failure reports for both models.
> The following records the original-input comparison stage.

2026-10-06 KST. The two user-supplied ZIP archives were downloaded and restored.
All writes and custom work stayed inside `hero`. Validation used CPU. No training,
trained-checkpoint inference, robot access, shared environment changes, or job
control was performed. This completes the actual-input comparison missing from
the earlier public-v3 sample analysis.

## Verified datasets and reconstruction

| Item | Tasks 726–729 | Tasks 730/732/733 |
| --- | --- | --- |
| Original format / FPS | LeRobot v2.1 / 15 | Same |
| Original episodes / frames | 387 / 82,014 | 323 / 59,834 |
| Historical recipe input | Filtered: 384 / 81,349 | All 323 / 59,834 |
| Original source counts | 726:96, 727:95, 728:97, 729:99 | 730:103, 732:102, 733:118 |
| Raw state / action | 22 dimensions each | Same |
| Selected state / action | Both arms+grippers:16 / right arm+gripper:8 | Same |
| Written goal | Align, **insert**, open gripper, settle, retreat | Align **3–5 cm above**, without contact, release to fall, settle, retreat |
| Training subtask labels | One instruction spanning each whole episode | Same |

All episode arrays, dimensions, indices, lengths, 1/15-second timestamp intervals
and annotation bounds passed checks. Four camera files per episode exist. All
710 initial head frames and 85 temporal frames in 17 representative/excluded
episodes were decoded. This was not an exhaustive review of every video frame.
Training uses left head, left wrist and right wrist; the raw data also has right head.

**Do not silently collapse insertion and drop-from-above into one instruction or
release gate.** The 3–5 cm is a written target, not a calibrated measurement proving
every demonstration complied. Skill annotation spans exist in some episodes, but
the actual training subtask labels do not separately supervise phases.

Untouched source roots: `hero/data/paper_towel_v21/original_726_729` and
`original_730_732_733`. Prepared default profile roots:

```text
hero/groot_workspace/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered
hero/groot_workspace/datasets/Task_000730_000732_000733_Place_PaperTowelRoll_On_Holder_lerobot
```

Media are hardlinked. The 730 numeric payload is also hardlinked; editable metadata
and annotations are private copies. Keep originals and linked payloads immutable.
Original preparation code regenerated modality, subtask, statistics and relative
statistics. **Native LeRobotEpisodeLoader validation succeeded with 384 and 323
episodes and their instructions.** GPU batch capacity and training execution have
not been validated.
Both right-arm profile dry-runs succeeded; logs and
`prepared_profile_validation.json` are under `hero/logs/dataset_restore/`.

The historical 726 manifest has 2,318 files with no missing files in reconstruction.
All 1,536 video and 384 annotation SHA-256 values match. All 384 Parquet tables
equal the supplied source after episode/global index remapping, including schema
metadata, totaling 81,349 frames. **Their serialized byte hashes differ from the
historical Parquet hashes.** Historical files are absent, so the cause is not
proven; writer/runtime differences are possible. README, frame_reuse.parquet and
two filter reports also differ. This is not an exact historical byte clone.

Both restored inputs' float32 state/action min/max/mean/std/q01/q99 match historical
saved normalization statistics within absolute tolerance 1e-7. Small historical
processor/config/statistics files came from fixed model revisions and their hashes
match the preserved download manifest. Trained weights and optimizer states were
not downloaded. ZIP CRC and extracted-file SHA-256 receipts are under
`hero/logs/dataset_restore/`; signed URL queries were not retained.

## Training settings and corrections to the earlier report

Both recipes use GR00T N1.7, frozen vision/LLM, trained projector/action head/VL
normalization, effective batch96, AdamW LR1e-4/cosine/warmup5%/WD1e-5 and state
dropout0.1. Right-arm actions are absolute joint targets, active horizon24, padded
model capacity40×132. `use_relative_action=true` does not convert an ABSOLUTE
group into holder-relative actions. The durable 726 result is a recovery run from
the base at step4,000; 730 completed20,000. No held-out position evaluation was
configured. Training losses are not a generalization comparison.

**Correction: color augmentation was present. Actual crop_fraction is 0.95.**
Both saved processors contain target256×256, shortest edge256, crop size230×230,
crop_fraction0.95 and ColorJitter brightness0.3/contrast0.4/saturation0.5/hue0.08.
Rotation is zero. In the Albumentations path, a provided crop_fraction takes
precedence over crop_size/target_size. Deterministic saved evaluation transforms
on real 1280×720 frames produce256×256. Letterboxing leaves few pixels for the
thin spindle tip, motivating a resolution experiment without proving causality.
Rendered evaluation examples do not apply stochastic training color augmentation.

`Gr00tN1d7Processor.from_pretrained` accepts only non-None overrides in a whitelist.
It does not include image_target_size/image_crop_size/shortest_image_edge/
crop_fraction. Editing conf/wrapper values alone may therefore leave effective
resolution unchanged. A resolution experiment needs explicit propagation changes
and assertions on actual tensors and saved processor settings. Existing runtime
behavior was not changed in this inspection.

Local sources: `hero/Isaac-GR00T/gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py`,
`image_augmentations.py`, experiment `historical_metadata/` and
`actual_preprocessing.json`.

## Position coverage and historical exclusions

The 640×360 initial-frame heuristic estimates a spindle tip and table-hole
landmark. Representative and extreme cases were visually inspected, and four
false detections were rejected. **685 of 710** frames yield usable proxies.
These are not fully manually validated ground truth; occlusions/detection failures
can bias coverage. Relative table-hole coordinates are 2D proxies, not calibrated
3D pose or physical displacement in centimeters.

| Task | Episodes | Usable proxies | Horizontal range(px) | Vertical range(px) |
| --- | ---: | ---: | ---: | ---: |
| 726 | 96 | 96 | 10.2 | 21.1 |
| 727 | 95 | 91 | 67.6 | 46.4 |
| 728 | 97 | 97 | 35.9 | 11.2 |
| 729 | 99 | 94 | 31.8 | 25.4 |
| 730 | 103 | 103 | **5.4** | 12.1 |
| 732 | 102 | 102 | 27.1 | 6.4 |
| 733 | 118 | 102 | 39.8 | 41.3 |

Holder positions vary but cluster by layout, with camera/table variation also
present. “All holders stay at one point” is too strong. Task730's5.4px horizontal
range scales to roughly2.2px at256 width; this is neither physical distance nor an
exact measurement of model feature differences. Initial right-state joints1–6
vary below0.00024rad for726 and0.0031rad for730, showing repeated starts without
proving that the learned model ignores vision. Some730 left-arm configurations
also differ and deserve consideration as a conditioning variable.

Historical726 filtering excludes exactly three episodes:

- Merged117, Task727 source21: no release-command range; sampled roll remains held.
- Merged136, Task727 source40: same.
- Merged274, Task729 source84: manually listed geometry outlier, score6.464 below
  automatic6.5 threshold; sampled images show the roll settling on the holder.

Episode274 merits full-video success review, but its target is near the ordinary
Task729 cluster. **The hypothesis that filtering removed rare holder locations is
not supported by this inspection.** The historical input was reproduced without
automatically reinstating it. A command-derived release marker is not physical
contact/release-onset ground truth.

## Proposed controlled changes

The priority is to test visual target conditioning, then separate holder movement
from correlated camera/table/start conditions. Current evidence contradicts both
the absence-of-color-augmentation explanation and an entirely fixed target.

1. Verify deployed model identity, camera freshness/order/transforms and actual
   executed chunk length. Test non-actuating predictions on real holder-moved
   observations while controlling state/instruction/roll pose/diffusion seed,
   across several conditions. If predictions change but executed paths do not,
   investigate runtime buffering. This trained-model test has not been run.
2. Keep insertion and drop-from-above as separate instructions/profile comparisons.
   Relabeling every drop demonstration as insertion does not make it an insertion
   demonstration. Review or collect consistent examples for the intended behavior.
3. Collect independently varied holder and roll/EEF starts under the same camera/
   table layout, including re-alignment and waiting demonstrations. Hold out entire
   position/session groups; measure position-dependent alignment, premature
   release, settling success and old-position performance.
4. Compare original recipe versus state dropout0.3 on identical task/data/step
   budget, initially keeping vision/LLM frozen and cold-start LR1e-4. Warm-start
   LR5e-5 is a candidate, not optimizer resume. Existing ColorJitter is already
   active. Validate MIG microbatch capacity before choosing accumulation/effective
   batch; do not launch the original two-rank×48 configuration unchanged.
5. Compare head global+ROI features while retaining global coordinates. Resolution
   384/448 requires processor propagation fixes and saved-setting validation.
   Supervise spindle tip/direction and roll-hole keypoints with occlusion/uncertainty
   labels; consider localization auxiliary loss or spatial tokens for the action
   head. Existing trash grounding captions/bboxes are unsuitable unchanged.
6. Only then compare partial late-vision unfreezing or LoRA. Vision LR1e-5 and
   action LR5e-5–1e-4 are candidate experiments. Calibrated relative3D pose or
   holder-frame EEF outputs additionally require data/normalization/IK/runtime
   contract changes. Current wrappers do not implement these capabilities; keep
   the LLM frozen initially.
7. Release readiness should mean insertion for the insertion task, and lateral
   alignment/appropriate height/confidence for the drop task. An insertion-only
   gate conflicts with730's written goal. A24-step prediction at15FPS spans about
   1.6s, but actual runtime execution is unknown. Executing4–6 then replanning is
   a latency/control-rate-dependent candidate. Blocking release alone does not
   solve target localization; robot changes and powered evaluation are separate.

Current shared-volume free space is about49GiB (`df -h`). Original ZIPs are retained.
Size full optimizer checkpoints before adopting a retention policy: the earlier
suggestion to retain3–5 frequent checkpoints is conditional on storage capacity.
No new hyperparameters, training launch or queue were applied.

## Artifacts and unresolved tests

[Experiment and reproduction](../experiments/2026-10-06_12-10-00_holder_v21_comparison/README.md),
[position coverage](../experiments/2026-10-06_12-10-00_holder_v21_comparison/holder_position_coverage.png),
[actual preprocessing](../experiments/2026-10-06_12-10-00_holder_v21_comparison/actual_preprocessing_comparison.png),
[excluded sequences](../experiments/2026-10-06_12-10-00_holder_v21_comparison/excluded_sequences.jpg).

Actual data, exclusions,384-episode reconstruction, statistics and processor
comparison are complete. Trained-model visual sensitivity, deployed identity and
execution window, calibrated3D/contact timing, and measured improvement remain
unverified. No failure cause or improvement rate is established.

Primary design references: [GR00T N1.7](https://huggingface.co/blog/nvidia/gr00t-n1-7),
[Causal Confusion in Imitation Learning](https://papers.neurips.cc/paper/9343-causal-confusion-in-imitation-learning.pdf),
[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/),
[Transporter Networks](https://proceedings.mlr.press/v155/zeng21a/zeng21a.pdf).
These motivate candidate designs, not a confirmed diagnosis or promised benefit.
