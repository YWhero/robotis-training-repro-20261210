#!/usr/bin/env python3
"""Visualize DINOv2 feature-map foreground responses for every labeled frame.

This intentionally does not use SAM.  DINOv2 patch features outside the bbox
are clustered as local background prototypes.  The displayed foreground score
is each patch's dissimilarity to those prototypes, and the pseudo mask is an
Otsu threshold of that score restricted to the bbox.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from transformers import Dinov2Model

from apply_sam2_bbox_video import extract_frames, keyframe_prompts, load_label, prompt_for_frame
from eval_dinov2_bbox import (
    cosine_kmeans,
    expanded_crop,
    heat_overlay,
    mask_overlay,
    normalized,
    otsu_threshold,
    patch_inside_bbox,
    preprocess,
)


@torch.inference_mode()
def infer_batch(
    model: Dinov2Model,
    pixel_values: torch.Tensor,
    inside_masks: list[torch.Tensor],
) -> list[dict[str, torch.Tensor | float]]:
    output = model(pixel_values, output_hidden_states=True)
    patch_count = output.last_hidden_state.shape[1] - 1
    grid = int(round(patch_count**0.5))
    if grid * grid != patch_count:
        raise RuntimeError(f"Non-square DINO patch grid: {patch_count}")

    batch_features = torch.stack([hidden[:, 1:] for hidden in output.hidden_states[-4:]]).mean(dim=0)
    results = []
    for features, inside in zip(batch_features, inside_masks, strict=True):
        features = F.normalize(features.float(), dim=-1)
        inside_flat = inside.flatten()
        background = features[~inside_flat]
        if not len(background):
            raise RuntimeError("Crop margin produced no outside-bbox background patches")
        centers = cosine_kmeans(background, clusters=4)
        foreground = normalized((1 - (features @ centers.T).max(dim=1).values).reshape(grid, grid))
        threshold = otsu_threshold(foreground[inside].cpu().numpy())
        mask = (foreground >= threshold) & inside
        results.append(
            {
                "foreground": foreground.cpu(),
                "mask": mask.cpu(),
                "threshold": threshold,
                "mask_fill_ratio": float(mask.sum() / inside.sum().clamp_min(1)),
                "foreground_separation": float(foreground[inside].mean() - foreground[~inside].mean()),
            }
        )
    return results


def titled_resized(image: Image.Image, title: str, width: int = 640) -> Image.Image:
    height = round(image.height * width / image.width)
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height + 30), "black")
    canvas.paste(resized, (0, 30))
    ImageDraw.Draw(canvas).text((7, 9), title, fill="white")
    return canvas


def make_panel(
    image: Image.Image,
    row: dict,
    crop_box: tuple[int, int, int, int],
    maps: dict[str, torch.Tensor | float],
    prompt: str,
) -> Image.Image:
    bbox = row["bbox_xyxy"]
    raw = image.copy()
    ImageDraw.Draw(raw).rectangle(tuple(bbox), outline=(0, 255, 80), width=5)
    panels = [
        titled_resized(raw, f"bbox | frame {row['frame']} | {row.get('source', 'unknown')}"),
        titled_resized(
            heat_overlay(image, crop_box, maps["foreground"], bbox),
            f"DINOv2 feature foreground | separation {maps['foreground_separation']:.3f}",
        ),
        titled_resized(
            mask_overlay(image, crop_box, maps["mask"], bbox),
            f"DINO-only pseudo mask | fill {maps['mask_fill_ratio']:.3f} | {prompt}",
        ),
    ]
    canvas = Image.new("RGB", (sum(panel.width for panel in panels), panels[0].height), "black")
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width
    return canvas


def make_contact_sheet(paths: list[Path], output: Path, width: int = 1440) -> None:
    images = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        height = round(image.height * width / image.width)
        images.append(image.resize((width, height), Image.Resampling.LANCZOS))
    canvas = Image.new("RGB", (width, sum(image.height for image in images)), "black")
    y = 0
    for image in images:
        canvas.paste(image, (0, y))
        y += image.height
    canvas.save(output, quality=92)


def main(args: argparse.Namespace) -> None:
    if args.input_size % 14:
        raise ValueError("input-size must be divisible by DINOv2 patch size 14")
    started = time.time()
    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    overlay_dir = output_dir / "overlay_frames"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    label_member, label = load_label(dataset / "labels.zip", args.episode, args.camera)
    rows = sorted(label["frames"], key=lambda row: int(row["frame"]))
    prompts = keyframe_prompts(label)
    video = dataset / "videos" / f"chunk-{args.episode // 1000:03d}" / f"observation.images.rgb.{args.camera}" / f"episode_{args.episode:06d}.mp4"
    model = Dinov2Model.from_pretrained(args.model, local_files_only=args.local_files_only).eval()
    device = torch.device(args.device)
    model.to(device)

    records = []
    keyframe_numbers = {int(row["frame"]) for row in label.get("keyframes", [])}
    contact_paths = []
    with tempfile.TemporaryDirectory(prefix="dinov2_bbox_video_") as temporary:
        frame_paths = extract_frames(video, Path(temporary))
        if len(frame_paths) < len(rows):
            raise RuntimeError(f"Video has {len(frame_paths)} frames but labels contain {len(rows)}")
        if len(frame_paths) != len(rows):
            print(f"Video has {len(frame_paths)} frames; processing {len(rows)} labeled frames", flush=True)

        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            images, crop_boxes, inside_masks, tensors, batch_prompts = [], [], [], [], []
            for row in batch_rows:
                frame_index = int(row["frame"])
                image = Image.open(frame_paths[frame_index]).convert("RGB")
                crop, crop_box, local_bbox = expanded_crop(image, row["bbox_xyxy"], args.margin)
                inside = patch_inside_bbox(local_bbox, crop.size, args.input_size // 14)
                images.append(image)
                crop_boxes.append(crop_box)
                inside_masks.append(inside)
                tensors.append(preprocess(crop, args.input_size)[0])
                batch_prompts.append(prompt_for_frame(row, prompts))

            maps_batch = infer_batch(model, torch.stack(tensors).to(device), [mask.to(device) for mask in inside_masks])
            for row, image, crop_box, maps, prompt in zip(
                batch_rows, images, crop_boxes, maps_batch, batch_prompts, strict=True
            ):
                frame_index = int(row["frame"])
                output_path = overlay_dir / f"{frame_index:06d}.jpg"
                make_panel(image, row, crop_box, maps, prompt).save(output_path, quality=91)
                if frame_index in keyframe_numbers:
                    contact_paths.append(output_path)
                records.append(
                    {
                        "frame": frame_index,
                        "bbox_xyxy": row["bbox_xyxy"],
                        "source": row.get("source"),
                        "prompt": prompt,
                        "mask_fill_ratio": maps["mask_fill_ratio"],
                        "foreground_separation": maps["foreground_separation"],
                        "foreground_threshold": maps["threshold"],
                    }
                )
            print(f"processed {min(start + args.batch_size, len(rows))}/{len(rows)}", flush=True)

    output_video = output_dir / f"dinov2_bbox_ep{args.episode:06d}_{args.camera}.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
            "-i", str(overlay_dir / "%06d.jpg"), "-c:v", "mpeg4", "-q:v", "4",
            "-pix_fmt", "yuv420p", str(output_video),
        ],
        check=True,
    )
    make_contact_sheet(contact_paths, output_dir / "contact_sheet_keyframes.jpg")
    summary = {
        "dataset": str(dataset),
        "episode": args.episode,
        "camera": args.camera,
        "video": str(video),
        "label_member": label_member,
        "model": args.model,
        "method": "DINOv2 last-four-layer patches; outside-bbox background prototypes; Otsu threshold inside bbox; no SAM",
        "input_size": args.input_size,
        "crop_margin": args.margin,
        "frames": len(records),
        "means": {
            key: float(np.mean([record[key] for record in records]))
            for key in ("mask_fill_ratio", "foreground_separation")
        },
        "elapsed_seconds": time.time() - started,
        "records": records,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"video": str(output_video), "means": summary["means"], "elapsed_seconds": summary["elapsed_seconds"]}, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--camera", default="cam_left_head")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="facebook/dinov2-small")
    parser.add_argument("--input-size", type=int, default=280)
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
