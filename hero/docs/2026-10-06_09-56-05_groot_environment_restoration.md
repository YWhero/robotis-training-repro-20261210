# GR00T environment restoration

Verified on 2026-10-06T09:56:05.834125+09:00. All setup writes, environments, caches, temporary files and outputs are confined to `hero/`. No training job was started or stopped.

## Verified result

- Original transfer: 3,165 files matched their SHA-256 inventory before setup; the supplied `.tar.gz` also passes its producer checksum. Original scripts, patch payloads and manifests are preserved.
- Main and tune source: independent Git repositories at `626af89d3e914ec92eab5323e23b9ed44a7b26c8`, restored using read-only Git objects from the shared repository. Their distinct 5 main and 23 tune overrides are hash-verified. They have no external Git alternates.
- Runtime: Python 3.10.20, Torch 2.7.1+cu128, Transformers 4.57.3, DeepSpeed 0.17.6, FlashAttention 2.7.4.post1; all 141 original package pins and both installed Transformers patches verified. Exact recorded Python/FFmpeg artifacts are under `runtimes/python310`.
- `nvidia-ml-py==13.580.82` is a documented target addition: DeepSpeed declares it, but the original package inventory omitted it. `pip check` and NVML initialization pass. Original pins were not relaxed.
- GR00T pretrained model: 7 files at `2fc962b973bccdd5d8ce4f67cc63b264d6886495`; Cosmos: 10 files at `9ce19a195e423419c349abfc86fd07178b230561`; sizes and content hashes verified. Cosmos was copied from the existing read-only account cache after anonymous download was gated. No token was copied or printed.
- Both main/tune training launchers accept `--help`; the local Cosmos processor loads offline; TorchCodec decodes four H.264 frames; CUDA matmul and tiny BF16 FlashAttention forward/backward produce valid results.
- Restore safety tests: 9 passed. Original batch settings remain unchanged; launch plans for two profiles are saved in `logs/`.

## Reuse versus private setup

Reuse existing Git, Conda installer, system FFmpeg, and GPU driver. Existing shared GR00T Git objects and the existing HF downloader/cache were used as read-only inputs. No new Conda bootstrap was installed. Existing parent Python environments are not training runtimes for this workspace: their Python/Torch versions differ. Both customized GR00T sources, Python 3.10 runtime, venv, patches, models and writable state therefore live under `hero/`.

The recorded Conda FFmpeg is 8.0.1 and lacks libx264 encoding. The decode check generates its tiny H.264 sample with existing `/usr/bin/ffmpeg` and removes the private LD_LIBRARY_PATH for that subprocess only. It decodes with the restored training environment. No system package changes are needed.

## Usage

```bash
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero
source ./site.sh
python --version
python -m pip check
python restore_tools/check_training.py --gpu
```

`site.sh` selects the private venv and puts cache/tmp/Conda state under hero. It defaults to one CUDA process, two data-loader workers, four OpenMP/MKL threads, foreground execution and disabled WandB. HF access is offline during training. Source it in a fresh shell; use the wrappers to select the correct main/tune source.

After selecting a real private dataset, inspect the command without training:

```bash
DATASET_PATH="$HERO_ROOT/data/YOUR_DATASET" \
  bash groot_workspace/train_groot_n17_3cam_mask_vlm.sh --dry-run
```

For the tune basevision profile use `grootn1.7_tune/train_groot_n17_3cam_arms16_h20_basevision.sh`. Do not run `uv sync` against the shared parent or replace original pins with latest packages. The recorded historical batch 28/96 has not been tested on this MIG; select a bounded smoke configuration before a real run. GLOBAL_BATCH_SIZE and gradient accumulation must be interpreted using the original trainer semantics.

To revalidate the environment:

```bash
python3 -B restore_tools/restore.py --components validate --require-gpu --execute
```

To reproduce package restoration with existing installer/source tools:

```bash
python3 -B restore_tools/restore.py --components source,environment \
  --source-cache "$HERO_ROOT/../Isaac-GR00T" \
  --conda-executable /home/k_humanoid_3/miniconda3/bin/conda --execute
```

The original `verify_hero.py` checks the incoming payload, so it reports intentional edits to the four restoration tools after setup. Do not overwrite the original inventory to hide these changes. `logs/payload_verification_before_setup.json` and `logs/setup_receipt.json` distinguish the original verified transfer from target changes; the original archive remains intact.

## Limits and next inputs

Actual allocation: B200 MIG 4g.90gb, 72 SM, 89 GiB; container RAM limit 100 GiB and CPU time quota 4 cores. Existing unrelated training uses the allocation; no job was stopped. Free shared storage at receipt creation: 77.8 GiB (time-dependent).

No training data, full model inference, training step, optimizer resume, or historical-batch capacity was verified. Choose the dataset and profile next. Stage1vision additionally requires the excluded Stage1 initializer; full resume needs its original data/checkpoint and review of the original two-rank optimizer state. Optional SAM2 workflows require the missing original source. These inputs were deliberately omitted from migration and have not been silently substituted.

## Evidence and primary sources

- [Target setup receipt](../logs/setup_receipt.json), [environment validation](../logs/environment_validation.json), [training entrypoint/video/kernel checks](../logs/training_readiness.json), [model verification](../logs/pretrained_models_restored.json).
- [Original transfer guide](../RESTORE_GUIDE.txt), [original environment pins](../manifests/environment_rebuild_manifest.json), [target addition](../manifests/target_environment_additions.json).
- [Pinned NVIDIA source](https://github.com/NVIDIA/Isaac-GR00T/tree/626af89d3e914ec92eab5323e23b9ed44a7b26c8), [GR00T model revision](https://huggingface.co/nvidia/GR00T-N1.7-3B/tree/2fc962b973bccdd5d8ce4f67cc63b264d6886495), [Cosmos model revision](https://huggingface.co/nvidia/Cosmos-Reason2-2B/tree/9ce19a195e423419c349abfc86fd07178b230561).

## Profile restoration follow-up (2026-10-06T10:16:44.149694+09:00)

All six wrappers now have checked default commands and actual modality registrations.
Camera/state/action order agrees with the JSON mappings. Model headers contain 1,657
tensors across two GR00T shards and one Cosmos file; tensor bounds/shapes and the GR00T
shard index agree. This reads headers only; it does not load weights or run inference.

| Profile | Active steps | Active action dimensions | Original batch argument | Missing inputs |
| --- | --- | --- | --- | --- |
| three_cam | 24 | 16 | 28 | dataset |
| right_arm_730 | 24 | 8 | 96 | dataset |
| right_arm_726 | 24 | 8 | 96 | dataset |
| tune_h20_base | 20 | 16 | 28 | dataset |
| tune_h20_stage1 | 20 | 16 | 28 | dataset, stage1_initializer |
| tune_h40_stage1 | 40 | 16 | 28 | dataset, stage1_initializer |

Every profile has 16 state dimensions and the same ordered three cameras. The base model
pads to 40 x 132; active horizons 20/24 are deliberate. In the original trainer the effective
batch is global_batch_size * gradient_accumulation_steps, with microbatch
= global_batch_size / num_gpus. Original batch arguments were not changed.

Working tune/resume guides now use hero paths and distinguish excluded inputs from
restored settings. The resume setup wrapper reuses existing Conda/Git tools rather than
installing another bootstrap. Its original two-rank optimizer requirement remains enforced;
no single-GPU conversion was attempted. Original guides/scripts remain in originals.

Repeat the CPU-only check with `python3 -B restore_tools/check_profiles.py` from hero.
See [profile readiness](../logs/profile_readiness.json) and
[follow-up receipt](../logs/restoration_followup_receipt.json). No data was downloaded,
no GPU was allocated, and no training process was changed by this follow-up.
