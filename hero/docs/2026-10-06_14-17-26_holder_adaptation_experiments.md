# Holder-conditioned GR00T adaptation experiments

2026-10-06 KST. The user reports unchanged target trajectories after moving the
holder for both the726–729 recovery4k and730/732/733 completed20k models. This is
user-provided robot evidence, not a robot test by this server. All work stays in
hero. No GPU training/inference, robot access or other-job control was performed.

## Evidence and decision

Actual v2.1 data contain repeated right-arm starts, clustered layouts and varying
release joint targets. Task730's initial640-wide horizontal holder proxy range is
5.4px; release joint standard deviations are approximately0.07–0.52 in source
units. These do not establish3D EEF/holder displacement. Existing ColorJitter and
crop_fraction0.95 are already active. Insertion and drop-from-above instructions
remain separate.

Prioritize a controlled comparison of state dropout0.3 and adaptation of the last
four vision blocks plus main merger; then compare384 resolution. Independently
varied holder/roll/EEF starts and correction demonstrations are the central data
improvement. More steps or full LLM unfreezing alone are lower-priority choices.
This is a hypothesis and experimental decision, not a proven optimal recipe.
Camera freshness and runtime buffering remain potential explanations.
[Causal Confusion](https://papers.neurips.cc/paper/9343-causal-confusion-in-imitation-learning.pdf)
motivates testing nuisance correlations without diagnosing this checkpoint.

## Prepared inputs and profiles

| Contract | Training | Validation | Entire held-out source task |
| --- | --- | --- | --- |
| Insertion726_729 | 287 episodes /61,486 frames | 97 /19,863 | 728 |
| Drop730_732_733 | 221 /42,162 | 102 /17,672 | 732 |

This tests collection/layout transfer, not calibrated displacement generalization.
Inputs live in `hero/groot_workspace/datasets/holder_adaptation/`. Videos are
hardlinked; numeric indices/private metadata are regenerated. Whole episodes
preserve horizon boundaries. Normalization is train-only, inherited by validation.
Selector/receipt records identify source and episode mappings. All four native
loaders/instructions/action shapes passed, including24 real decoded camera frames
at metadata resolutions: head720×1280, wrist640×480.

| Profile | State dropout | Image size | Vision training |
| --- | ---: | ---: | --- |
| baseline | .1 | 256 | Frozen |
| state_dropout | .3 | 256 | Frozen |
| vision_tail | .3 | 256 | Blocks20–23 + main merger |
| vision_tail_384 | .3 | 384 | Blocks20–23 + main merger |

Vision adaptation is approximately75.6M parameters with LR1e-5; original action
head/projector/VL norm use1e-4. LLM and other vision modules stay frozen. Explicit
transform reconstruction bypasses ignored upstream image overrides; actual Qwen
image features increase from64 to144 tokens. There is no implemented ROI, LoRA,
keypoint auxiliary head or holder-relative EEF action.

Common screening budget: foundation-model cold start,2k optimizer updates,
microbatch1×accumulation32=effective32, seed42, cosine/warmup5%/WD1e-5. This is
smaller than original20k×96, so compare profiles against the same-budget baseline.
Inference retains full state; training uses the existing probabilistic state-feature
dropout. Preserve three ordered cameras,16D state, absolute right-arm8D actions,
active horizon24 and padded40×132 model capacity.

Final model+processor only are saved; no optimizer/RNG resume state. A separate
2-step batch1 CUDA smoke skips weight saves. FP32 weight upper bound12.87GiB plus
8GiB margin determines storage guard. Free space at14:17 KST was44GiB, changing
from36GiB earlier on the shared volume. Do not assume storage for all four models.
Each actual run snapshots source commit, extension code/hashes and dataset selector.

## Implemented validation and remaining execution

[Commands and detailed guide](../holder_adaptation/README.md).
Seven CPU tests pass: real small Qwen3-VL/native flow-matching gradient/optimizer updates through frozen
language layers, frozen-weight retention, separate LRs, actual image token counts,
saved-processor roundtrip, batch/horizon/path checks, separate replay metrics.
Eight dataset×profile native configuration plans also pass. Full-size CUDA step,
memory capacity and robot performance remain unverified.

Offline evaluator reuses the native policy and expert observations, records
per-arm-joint MAE/gripper MAE and low-command timing proxy by seed/episode, and
preserves arrays/plots. These do not measure physical contact or closed-loop
success. Actual holder-only moved observations, alignment/settling/early-release
and nominal-condition retention are still necessary. Prediction versus executed
prefix should be investigated with latency/control rate, as motivated by
[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/); offline evaluation
does not change the robot window.

Follow-up data candidates: reviewed independent holder offsets, roll/EEF starts and
correction demonstrations; position/session holdout; balanced new/old sampling
(50:50 is only a candidate). Global+ROI/keypoints should retain global coordinates
and reviewed visibility/uncertainty labels. Heuristic initial-frame proxies are
not promoted to ground truth. Calibrated relative3D pose/EEF outputs require
normalization/IK/runtime contract changes. Release readiness means insertion for
insertion demonstrations, alignment/height/confidence for drop demonstrations.

Another job PID1228889 used approximately38GiB on the visible MIG. Live inventory
showed4g.90gb, unlike older3g records. The user was asked to choose shared execution
or wait for allocation/availability; CUDA smoke/pilot has not started. No other
process was stopped or automatically reserved.

Primary context: [NVIDIA N1.7](https://huggingface.co/blog/nvidia/gr00t-n1-7).
Reported paper results are not expected gains for this task.
