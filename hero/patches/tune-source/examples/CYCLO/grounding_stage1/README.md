# CYCLO Grounding Stage 1

This directory prepares bbox-derived masks and trains the GR00T N1.7 Qwen3-VL visual
blocks 18 through 24 (one-based numbering) with a lightweight grounding head.

Preparation writes `meta/modality.json`, `meta/stats.json`,
`meta/grounding_manifest.jsonl`, dense compressed masks, and GT overlays.

```bash
python3 examples/CYCLO/grounding_stage1/prepare_grounding_data.py \
  --dataset /workspace/data/lerobot/Task_000462_dispose_all_waste_Intern_lerobot \
  --modality-source examples/CYCLO/ffw_sg2_rev1/modality.json \
  --output-dir /workspace/repo/artifacts/groot_grounding_stage1_task000462 \
  --overwrite-masks
```

Stage 1:

```bash
python3 examples/CYCLO/grounding_stage1/train_stage1.py \
  --dataset /workspace/data/lerobot/Task_000462_dispose_all_waste_Intern_lerobot \
  --output-dir /workspace/repo/artifacts/groot_grounding_stage1_task000462/main_balanced \
  --max-steps 100 --batch-size 4 --num-workers 2
```

Stage 2 can load the Stage-1 visual adapter through
`--stage1-grounding-checkpoint`. Set `PYTHONPATH=.` so the local launcher and
pipeline changes are used.
