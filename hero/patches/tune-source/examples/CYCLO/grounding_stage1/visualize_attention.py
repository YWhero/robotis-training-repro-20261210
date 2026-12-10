#!/usr/bin/env python3
"""Visualize grounding-weighted attention rollout for a Stage-1 checkpoint."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

from train_stage1 import GroundingFrames, Stage1Grounder, iou_from_logits, load_visual, targets_for_grids


def restore_checkpoint(model, checkpoint):
    for index in checkpoint["visual_block_indices"]:
        prefix = f"visual.blocks.{index}."
        state = {key[len(prefix) :]: value for key, value in checkpoint["visual_state_dict"].items() if key.startswith(prefix)}
        model.visual.blocks[index].load_state_dict(state, strict=True)
    model.grounding_head.load_state_dict(checkpoint["grounding_head_state_dict"], strict=True)


def ungroup_tokens(values, height, width, merge):
    return values.reshape(height // merge, width // merge, merge, merge).permute(0, 2, 1, 3).reshape(height, width)


def normalize_heat(heat):
    low, high = np.percentile(heat, [1, 99])
    return np.clip((heat - low) / max(high - low, 1e-8), 0, 1)


def heat_overlay(image, heat):
    heat = cv2.resize(normalize_heat(heat), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
    color = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image, 0.52, color, 0.48, 0)


def draw_gt(image, mask):
    result = image.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (0, 255, 0), 3)
    return result


def titled(image, title):
    canvas = np.zeros((image.shape[0] + 42, image.shape[1], 3), dtype=np.uint8)
    canvas[42:] = image
    cv2.putText(canvas, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def select_rows(rows, val_episodes):
    val_start = max(row["episode_index"] for row in rows) - val_episodes + 1
    grouped = defaultdict(list)
    for row in rows:
        if row["episode_index"] >= val_start:
            grouped[row["camera"]].append(row)
    return [sorted(grouped[camera], key=lambda x: (x["episode_index"], x["frame_index"]))[len(grouped[camera]) // 2] for camera in sorted(grouped)]


def visualize_one(model, processor, item, block_numbers, device, dtype):
    proc = processor.image_processor(images=[Image.fromarray(item["image"])], return_tensors="pt")
    grids = proc["image_grid_thw"].to(device)
    pixels = proc["pixel_values"].to(device=device, dtype=dtype)
    _, grid_h, grid_w = [int(value) for value in grids[0]]
    merge = model.spatial_merge_size
    rollout = None
    hooks = []

    def capture(module, args, kwargs):
        nonlocal rollout
        hidden = args[0] if args else kwargs["hidden_states"]
        query, key, _ = module.qkv(hidden).reshape(hidden.shape[0], 3, module.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = kwargs["position_embeddings"]
        query, key = apply_rotary_pos_emb_vision(query, key, cos, sin)
        attention = torch.einsum("qhd,khd->hqk", query.float(), key.float()) * module.scaling
        attention = attention.softmax(dim=-1).mean(dim=0)
        attention = attention + torch.eye(attention.shape[0], device=attention.device)
        attention = attention / attention.sum(dim=-1, keepdim=True)
        rollout = attention if rollout is None else attention @ rollout

    for number in block_numbers:
        hooks.append(model.visual.blocks[number - 1].attn.register_forward_pre_hook(capture, with_kwargs=True))
    try:
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=dtype):
            logits = model(pixels, grids)[0]
    finally:
        for hook in hooks:
            hook.remove()

    probability = logits.sigmoid().float()
    query_weights = probability.repeat_interleave(merge * merge)
    query_weights = query_weights / query_weights.sum().clamp_min(1e-8)
    relevance = (query_weights @ rollout.float()).detach().cpu()
    attention_grid = ungroup_tokens(relevance, grid_h, grid_w, merge).numpy()
    probability_grid = probability.detach().cpu().reshape(grid_h // merge, grid_w // merge).numpy()
    mask_tensor = torch.from_numpy(item["mask"]).float()
    target = targets_for_grids(mask_tensor[None], grids, merge, device)[0]
    iou = iou_from_logits(logits, target)
    patch_target = F.interpolate(mask_tensor[None, None], size=(grid_h, grid_w), mode="area")[0, 0] >= 0.2
    attention_mass = float(attention_grid[patch_target.numpy()].sum() / max(attention_grid.sum(), 1e-8))
    return probability_grid, attention_grid, iou, attention_mass


def main(args):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    block_numbers = tuple(checkpoint["visual_block_numbers"])
    block_indices = tuple(checkpoint["visual_block_indices"])
    visual, config, _ = load_visual(args.base_repo, args.processor_id, args.cache_dir, block_indices)
    model = Stage1Grounder(visual, int(config.spatial_merge_size), int(config.out_hidden_size))
    restore_checkpoint(model, checkpoint)
    model = model.to(device=device, dtype=dtype).eval()
    processor = AutoProcessor.from_pretrained(args.processor_id, cache_dir=args.cache_dir)
    rows = [json.loads(line) for line in (args.dataset / "meta/grounding_manifest.jsonl").read_text().splitlines() if line]
    selected = select_rows(rows, args.val_episodes)
    dataset = GroundingFrames(args.dataset, selected, args.image_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    records = []
    for index, row in enumerate(selected):
        item = dataset[index]
        probability, attention, iou, mass = visualize_one(model, processor, item, block_numbers, device, dtype)
        image, mask = item["image"], item["mask"]
        gt = draw_gt(image, mask)
        prediction = draw_gt(heat_overlay(image, probability), mask)
        rollout = draw_gt(heat_overlay(image, attention), mask)
        camera = row["camera"]
        row_panel = np.concatenate([titled(gt, f"{camera} | GT green"), titled(prediction, f"Grounding prob | IoU {iou:.3f}"), titled(rollout, f"Attention rollout | bbox mass {mass:.3f}")], axis=1)
        panels.append(row_panel)
        output = args.output_dir / f"{camera}_attention.jpg"
        cv2.imwrite(str(output), cv2.cvtColor(row_panel, cv2.COLOR_RGB2BGR))
        records.append({"camera": camera, "episode_index": row["episode_index"], "frame_index": row["frame_index"], "iou": iou, "attention_mass_in_bbox": mass, "output": str(output)})
    composite = np.concatenate(panels, axis=0)
    composite_path = args.output_dir / "attention_rollout_all_cameras.jpg"
    cv2.imwrite(str(composite_path), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    summary = {"checkpoint": str(args.checkpoint), "visual_blocks": list(block_numbers), "method": "grounding-weighted head-mean attention rollout with residual", "samples": records, "composite": str(composite_path)}
    (args.output_dir / "attention_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-repo", default="nvidia/GR00T-N1.7-3B")
    parser.add_argument("--processor-id", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--val-episodes", type=int, default=9)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
