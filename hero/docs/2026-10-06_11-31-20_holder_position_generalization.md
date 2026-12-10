# Paper-towel holder position generalization

> Follow-up correction, 2026-10-06: use the [actual v2.1 comparison](2026-10-06_12-29-36_actual_v21_holder_comparison.md)
> as the current conclusion. Both originals and historical384/323-episode inputs
> are now restored and checked. Saved processors use **crop_fraction0.95 and
> ColorJitter**. The public-v3 section below records a different dataset version.
> The730 goal is drop-from-above rather than insertion; the rare-location-removal
> filter hypothesis was not supported by the actual-input inspection.

## Scope and verified historical settings

Inspection date: 2026-10-06 KST. All generated files are inside hero. No training,
checkpoint inference, robot access, shared-environment edits, or job control was performed.

Exact evidence: saved `conf.yaml` files under
`../groot_workspace/training_config_snapshots/`, logs under
`../groot_workspace/logs/`, and the historical upload-verification JSON receipts.

| Setting | Tasks 726–729 | Tasks 730/732/733 |
| --- | --- | --- |
| Training episodes | 384, filtered | 323, merged |
| Base | nvidia/GR00T-N1.7-3B | Same |
| Durable result | Recovery checkpoint 4,000 | Completed 20,000 |
| Original scheduler horizon | 20,000 | 20,000 |
| Effective batch | 96: two ranks × 48, accumulation 1 | Same |
| Optimizer | AdamW, LR 1e-4, cosine, warmup 5%, WD 1e-5 | Same |
| Backbone | Cosmos-Reason2-2B; vision and LLM frozen | Same |
| Trained components | Projector, diffusion action head, VL normalization | Same |
| State dropout | 0.1 | Same |
| Images | left head, left wrist, right wrist; one current frame | Same |
| State | left/right arms, 16 dimensions including grippers | Same |
| Action | right arm only, 8 dimensions, ABSOLUTE NON_EEF | Same |
| Active action target | 24 steps; model capacity padded to 40 × 132 | Same |
| Image transform | Letterbox, crop_fraction0.95, resize256; corrected from saved processor | Same |
| Color/rotation/mask augmentations | ColorJitter B0.3/C0.4/S0.5/H0.08; rotation0; corrected | Same |
| Held-out evaluation | No validation path, eval_strategy=no, open-loop eval off | Same |
| Saving | Initial: every 10k, retain 1; recovery: every 1k, retain 2 | Every 10k, retain 1 |

The unsaved original 726–729 run stopped at 3,836 with SIGSEGV; the recovery
started from the foundation model and produced step 4,000, rather than restoring
that unsaved state. 730/732/733 completion and export are confirmed. Last logged
losses are about 0.04 and 0.01 respectively, but different data and training lengths
make this an unsuitable generalization comparison.

`use_relative_action=true` does not override an ABSOLUTE action group. The actual
processor converts only groups explicitly marked RELATIVE. Joint deltas also would
not introduce a holder-relative reference frame.

The saved processor controls the effective image pipeline. Follow-up inspection
found `model.image_*` overrides absent from the `from_pretrained` whitelist;
configuration values alone therefore do not establish effective resolution.

## Direct data inspection and limitations

[Pinned public derivative](https://huggingface.co/datasets/HYHero/Task_000726_000729_Place_PaperTowelRoll_On_Holder_lerobot_v3_right_arm_filtered/tree/c321431eb3c2f397ea0db4284cfa81e97318627e):
406 episodes, 90,854 frames, 15 FPS, v3.0, raw state/action shape [90854,22].
Retained counts: 726=98, 727=104, 728=103, 729=101. Numeric state/actions are finite.
The public derivative differs from the historical 384-episode v2 input.

Its single subtask instruction describes alignment/insertion, opening the right
gripper and waiting for settling, then retreat. It does not supply separate phase
labels. `meta/tasks.parquet` contains numeric task 0, while episode metadata has a
text task and `meta/subtasks.parquet` has a textual instruction. Validate this
inconsistency and the v3-to-v2 contract before using this derivative for training.

The public quality report excludes eight of 414 original episodes, including four
geometry outliers. Existing local filtering resamples right-arm joint trajectories
to 80 arc-length points, scales by cohort IQR, and flags robust-z distance above
6.5 against a median/10-neighbor cohort. It also rejects fewer than 75 frames or
gripper action range below 0.5. These are trajectory checks; they do not verify
visual alignment or insertion success. The public report explicitly retains one
coherent trajectory variation near score 6.1. An excluded uncommon trajectory is
not proof of a bad demonstration; review geometry outliers against holder position.

The experiment downloads only metadata and numeric Parquet, then extracts 56
frames via remote video seeking. Eight sampled episodes show the holder near the
front-center of the table. Four sampled low-gripper-command events visibly open
the gripper and settle the roll on the holder. The right-wrist view is largely
occupied by the roll; the head views expose relative roll/spindle geometry better.
All 406 episode starts have extremely similar first six right-joint targets
(peak-to-peak below 5e-5); this verifies a repeated start, not fixed holder position.

The then-unknown holder-position distribution, excluded videos, exact384-episode
input and730 raw content are investigated in the follow-up report. Deployed model
identity and inference execution window remain unknown. No model sensitivity test
was run. At the public data's15FPS,
24 action targets span about 1.6 seconds; runtime execution/replanning may differ.

Artifacts and reproduction: [experiment](../experiments/2026-10-06_11-25-32_holder_generalization/README.md).

## Hypotheses and diagnostic order

1. Verify that inference receives fresh images in the trained camera order and
   matching preprocessing; confirm the actual deployed checkpoint and action window.
2. Use non-actuating replay with the same joint state, instruction, diffusion seed,
   and roll pose, but real observations of different holder placements. Repeat over
   several seeds and states. A nearly invariant approach/release is evidence of
   weak target-conditioned behavior; substantial correct action changes followed
   by a fixed robot trajectory instead point to execution/buffering.
3. Compare original images, holder-occluded images, and state-only/image-constant
   diagnostic inputs. Treat off-distribution ablations as supporting evidence.
4. Audit position coverage and whether trajectory filtering removes successful
   rare placements. Compare positions using a calibrated table frame when possible;
   changing camera view alone does not prove a different physical target location.

## Proposed changes; none implemented in training

First priority is actual target diversity. A possible collection design is a safe
5×5 holder-position grid, with 5–10 demonstrations per position, plus small sampled
offsets and correction demonstrations. Randomize roll starting pose independently
of holder placement. Balance by placement, not only by task ID. Hold out entire
placements and recording sessions; include unseen positions within the trained
region separately from outside-region tests. Treat grid size/counts as design
examples, not a guarantee or authorization to move the robot.

Review the quality filter by success and position group before rejecting rare
trajectories. Keep short alignment corrections. If selecting spans, action horizons
must not cross excluded intervals. Preserve raw demonstrations.

Start training ablations with the existing right-arm contract: dropout 0.1 versus
0.3 on the SAME diversified dataset and budget, frozen backbone initially. Keep
the original base/LR for a controlled cold-start comparison. For a distinct
warm-start experiment, 730/732/733 weights and action LR 5e-5 are a candidate,
with fresh optimizer/scheduler and old/new data mixing. This is not native optimizer
resume. Size full checkpoints before setting save frequency/retention; the follow-up
found about49GiB free, so retaining3–5 is not an unconditional recommendation.
Select by held-out localization, alignment and premature-release metrics. Keep effective
batch approximately 96 with validated small microbatches/accumulation; capacity is
not established on the current MIG.

Improve spatial evidence: inspect the fully processed head frames, compare a
384/448 image scale, and add a context-preserving target region or global+ROI
features. Keep ROI coordinates in the original/global frame so moving a crop does
not erase target position. Actual view-specific resolution/ROI wiring requires
code and checkpoint-processor updates. Compare using the right-head view only if
it adds geometry; adding a camera changes the checkpoint/runtime contract.
Photometric/background variation can reduce shortcuts; moving the holder in pixels
without correcting the action labels is not physical position augmentation.

Reuse `grootn1.7_tune/Isaac-GR00T/examples/CYCLO/grounding_stage1/` as scaffolding:
supervise holder tip/axis and roll-hole center, then align/action train. The existing
preparer hardcodes a trash prompt and one bbox mask, and the existing Stage1 source
targets another task; it is not a ready holder detector. Add holder/roll labels,
visibility handling, and localization evaluation. Alternatively train a localization
auxiliary head together with the action loss. Use late visual-block adaptation or
custom LoRA before full VLM tuning, with a candidate visual LR 1e-5 versus action
LR 5e-5–1e-4. Implement parameter groups, verify gradients and checkpoint loading;
neither selective unfreezing nor LoRA is supplied by the current hero wrapper.
Keep LLM frozen initially. Current dual-arm Stage2 wrappers are not drop-in
replacements for the right-arm paper-towel contract.

An advanced option is explicit holder/roll geometry: calibrated 3D spindle pose,
roll-hole/EEF pose, relative position/orientation and uncertainty alongside joint
state. Grounding tokens may improve interpretation with the existing action output;
holder-relative EEF actions require a larger dataset/normalization/IK/runtime
contract change. A camera bbox alone does not uniquely supply 3D position.

Separate prediction horizon from execution window. Compare executing only the
first 4–6 of 24 predicted steps before replanning if measured latency/control rate
permit, especially during alignment. Add supervised release-readiness/settling
signals and correction examples. Readiness means insertion for the insertion task,
but lateral alignment/height/confidence for the730 drop task. An eligibility gate
must specify what happens on uncertain alignment; withholding release alone does
not repair target finding.
Robot-side execution changes require the robot owner's validation and authorization.

Minimal experiment sequence: existing-checkpoint offline sensitivity; position-
diverse data with the original recipe; the same data with dropout 0.3; the same
data with improved head/ROI geometry; grounding/partial-vision adaptation if needed.
Record position-wise alignment error, insertion success/premature release for the
insertion task, drop alignment/height for the drop task, settling success and
nominal-position retention. No asserted improvement until measured.

## Primary sources

- [NVIDIA GR00T N1.7 architecture](https://huggingface.co/blog/nvidia/gr00t-n1-7)
- [Causal Confusion in Imitation Learning](https://papers.neurips.cc/paper/9343-causal-confusion-in-imitation-learning.pdf): supports shortcut/distribution-shift hypotheses, not a diagnosis of this policy.
- [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/): receding-horizon execution.
- [Transporter Networks](https://proceedings.mlr.press/v155/zeng21a/zeng21a.pdf): spatial structure as an inductive bias.
- [3D Diffusion Policy](https://arxiv.org/abs/2403.03954): evidence motivating 3D features; its reported results do not predict gains here.
