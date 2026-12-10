---
library_name: transformers
pipeline_tag: robotics
---
# White sanitary pad GR00T latent flow + TTG

Best checkpoint: checkpoint-15000, validation composite 0.014518482834790592.
Latest complete checkpoint: checkpoint-20000, validation composite 0.015162898693233728.
Intended35000-step run stopped before saving25000 due to insufficient disk space. This is not a completed35000-step model.

Fresh white sanitary pad prompt mask-KL1000 VLM frozen, action expert/TTG/tactile encoder and latent mode modules trained. Batch128, LR2e-5, horizon40, same156/18 episode split. Composite: action FM +0.1 TTG Huber +0.01 latent recovery NLL. Full resumable checkpoints include optimizer/scheduler/RNG and saved processors/statistics. Use matching custom Isaac-GR00T source; launch source snapshot and manifest included. NVIDIA base model terms continue to apply. No robot evaluation claimed.

VLM export SHA256:2680af55116bdcb578c00f009c6ce107d5e2b3f0f63c74126e06e868b1e51218.
W&B: https://wandb.ai/donggunkim-kyung-hee-university/sh5-latent-flow-matching/runs/whitepad-latent-35k-20261201
