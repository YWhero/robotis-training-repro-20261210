#!/usr/bin/env python3
"""Inspect all SAM2 multimask candidates for selected labeled video frames."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import Sam2Model, Sam2Processor

from apply_sam2_bbox_video import extract_frames, frame_metrics, load_label, overlay_mask


def tile(image: Image.Image, title: str, width: int = 480) -> Image.Image:
    height = round(image.height * width / image.width)
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height + 30), "black")
    canvas.paste(resized, (0, 30))
    ImageDraw.Draw(canvas).text((7, 9), title, fill="white")
    return canvas


def main(args: argparse.Namespace) -> None:
    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    processor = Sam2Processor.from_pretrained(args.model, local_files_only=args.local_files_only)
    model = Sam2Model.from_pretrained(args.model, local_files_only=args.local_files_only).eval().to(args.device)
    records = []
    panels = []

    for specification in args.sample:
        episode_text, frame_text = specification.split(":", 1)
        episode, frame_number = int(episode_text), int(frame_text)
        _, label = load_label(dataset / "labels.zip", episode, args.camera)
        row = next(row for row in label["frames"] if int(row["frame"]) == frame_number)
        video = dataset / "videos" / f"chunk-{episode // 1000:03d}" / f"observation.images.rgb.{args.camera}" / f"episode_{episode:06d}.mp4"
        with tempfile.TemporaryDirectory(prefix="sam2_candidate_") as temporary:
            frame_paths = extract_frames(video, Path(temporary))
            image = Image.open(frame_paths[frame_number]).convert("RGB")

        inputs = processor(images=[image], input_boxes=[[row["bbox_xyxy"]]], return_tensors="pt").to(args.device)
        with torch.inference_mode():
            outputs = model(**inputs, multimask_output=True)
        candidates = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"].cpu())[0][0]
        scores = outputs.iou_scores[0, 0].detach().float().cpu()
        candidate_masks = [(mask.numpy() > 0) for mask in candidates]

        bbox_image = image.copy()
        ImageDraw.Draw(bbox_image).rectangle(tuple(row["bbox_xyxy"]), outline=(0, 255, 80), width=5)
        frame_panels = [tile(bbox_image, f"ep{episode} frame {frame_number} | {row.get('source')}")]
        candidate_records = []
        for index, (mask, score) in enumerate(zip(candidate_masks, scores, strict=True)):
            metrics = frame_metrics(mask, row["bbox_xyxy"], float(score), None)
            candidate_records.append({"index": index, **metrics})
            frame_panels.append(
                tile(
                    overlay_mask(image, mask, row["bbox_xyxy"]),
                    f"candidate {index} | score {float(score):.3f} | fill {metrics['mask_to_bbox_area']:.3f}",
                )
            )
        union = np.logical_or.reduce(candidate_masks)
        union_metrics = frame_metrics(union, row["bbox_xyxy"], float(scores.max()), None)
        frame_panels.append(
            tile(
                overlay_mask(image, union, row["bbox_xyxy"]),
                f"union all 3 | fill {union_metrics['mask_to_bbox_area']:.3f}",
            )
        )
        canvas = Image.new("RGB", (sum(panel.width for panel in frame_panels), frame_panels[0].height), "black")
        x = 0
        for panel in frame_panels:
            canvas.paste(panel, (x, 0))
            x += panel.width
        output = output_dir / f"ep{episode:06d}_f{frame_number:06d}.jpg"
        canvas.save(output, quality=93)
        panels.append(output)
        records.append(
            {
                "episode": episode,
                "frame": frame_number,
                "bbox_xyxy": row["bbox_xyxy"],
                "source": row.get("source"),
                "candidates": candidate_records,
                "union": union_metrics,
                "output": str(output),
            }
        )
        print(json.dumps(records[-1]), flush=True)

    sheet_width = 1800
    images = []
    for path in panels:
        image = Image.open(path).convert("RGB")
        images.append(image.resize((sheet_width, round(image.height * sheet_width / image.width)), Image.Resampling.LANCZOS))
    sheet = Image.new("RGB", (sheet_width, sum(image.height for image in images)), "black")
    y = 0
    for image in images:
        sheet.paste(image, (0, y))
        y += image.height
    sheet.save(output_dir / "contact_sheet.jpg", quality=92)
    (output_dir / "summary.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--camera", default="cam_left_head")
    parser.add_argument("--model", default="facebook/sam2.1-hiera-tiny")
    parser.add_argument("--sample", action="append", required=True, help="episode:frame; repeatable")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
