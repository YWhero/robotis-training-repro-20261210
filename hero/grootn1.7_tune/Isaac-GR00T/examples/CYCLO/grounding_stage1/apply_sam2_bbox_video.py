#!/usr/bin/env python3
"""Apply a SAM2 box prompt independently to every labeled video frame."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import Sam2Model, Sam2Processor


def load_label(labels_zip: Path, episode: int, camera: str) -> tuple[str, dict]:
    prefix = f"labels/chunk-{episode // 1000:03d}/episode_{episode:06d}/"
    suffix = f"/{camera}.json"
    with zipfile.ZipFile(labels_zip) as archive:
        matches = [name for name in archive.namelist() if name.startswith(prefix) and name.endswith(suffix)]
        if not matches:
            raise RuntimeError(f"No label found for episode={episode}, camera={camera}")
        labels = [(name, json.loads(archive.read(name))) for name in matches]
    labels.sort(key=lambda item: (len(item[1].get("frames", [])), len(item[1].get("keyframes", []))), reverse=True)
    if len(labels) > 1:
        print(f"Found {len(labels)} labels; using longest: {labels[0][0]}", flush=True)
    return labels[0]


def extract_frames(video: Path, directory: Path) -> list[Path]:
    pattern = directory / "%06d.jpg"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(video), "-q:v", "2", str(pattern)],
        check=True,
    )
    frames = sorted(directory.glob("*.jpg"))
    if not frames:
        raise RuntimeError(f"No frames extracted from {video}")
    return frames


def keyframe_prompts(label: dict) -> dict[int, str]:
    result = {}
    for row in label.get("keyframes", []):
        candidate = row.get("candidate") or {}
        result[int(row["frame"])] = str(row.get("prompt") or candidate.get("prompt") or "unknown")
    return result


def prompt_for_frame(row: dict, prompts: dict[int, str]) -> str:
    # At an exact keyframe, prefer its own prompt over an interpolation endpoint.
    for key in ("frame", "left_keyframe", "right_keyframe"):
        if int(row.get(key, -1)) in prompts:
            return prompts[int(row[key])]
    return "unknown"


def intersection_over_candidate(candidate: list[float], container: list[float]) -> float:
    x1 = max(candidate[0], container[0]); y1 = max(candidate[1], container[1])
    x2 = min(candidate[2], container[2]); y2 = min(candidate[3], container[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(1e-6, (candidate[2] - candidate[0]) * (candidate[3] - candidate[1]))
    return intersection / area


def object_boxes_at_keyframes(label: dict) -> dict[int, list[float]]:
    """Find the held object box inside an arm/gripper keyframe box.

    Grounding labels retain all detection candidates.  When the selected box is
    an arm, choose the non-arm candidate most contained by that arm box.  This
    rejects stationary distractor bottles elsewhere in the frame.
    """
    result = {}
    for keyframe in label.get("keyframes", []):
        frame = int(keyframe["frame"])
        primary = [float(value) for value in keyframe["bbox_xyxy"]]
        prompt = str(keyframe.get("prompt") or "").lower()
        if not any(word in prompt for word in ("arm", "gripper")):
            result[frame] = primary
            continue
        candidates = []
        for candidate in keyframe.get("all_candidates", []):
            candidate_prompt = str(candidate.get("prompt") or "").lower()
            names_an_object = any(
                word in candidate_prompt
                for word in ("bottle", "trash", "waste", "can", "cup", "bag", "object", "caught")
            )
            if any(word in candidate_prompt for word in ("arm", "gripper")) and not names_an_object:
                continue
            box = [float(value) for value in candidate["bbox_xyxy"]]
            containment = intersection_over_candidate(box, primary)
            if containment >= 0.25:
                candidates.append((containment, float(candidate.get("score") or 0.0), box))
        result[frame] = max(candidates, default=(0.0, 0.0, primary))[-1]
    return result


def auxiliary_box_for_frame(row: dict, boxes: dict[int, list[float]]) -> list[float]:
    frame = int(row["frame"])
    if frame in boxes:
        return boxes[frame]
    left = int(row.get("left_keyframe", frame))
    right = int(row.get("right_keyframe", frame))
    left_box, right_box = boxes.get(left), boxes.get(right)
    if left_box is None:
        return right_box or [float(value) for value in row["bbox_xyxy"]]
    if right_box is None or right == left:
        return left_box
    alpha = (frame - left) / (right - left)
    return [(1 - alpha) * a + alpha * b for a, b in zip(left_box, right_box, strict=True)]


def draw_bbox(image: Image.Image, bbox: list[float]) -> Image.Image:
    result = image.copy()
    ImageDraw.Draw(result).rectangle(tuple(bbox), outline=(0, 255, 80), width=5)
    return result


def overlay_mask(image: Image.Image, mask: np.ndarray, bbox: list[float]) -> Image.Image:
    array = np.asarray(image).copy()
    selected = mask.astype(bool)
    color = np.zeros_like(array); color[..., 1] = 255; color[..., 2] = 80
    array[selected] = (0.42 * array[selected] + 0.58 * color[selected]).astype(np.uint8)
    return draw_bbox(Image.fromarray(array), bbox)


def titled(image: Image.Image, title: str, width: int) -> Image.Image:
    height = int(round(image.height * width / image.width))
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height + 38), "black")
    canvas.paste(resized, (0, 38))
    ImageDraw.Draw(canvas).text((8, 12), title, fill="white")
    return canvas


def make_panel(
    image: Image.Image,
    mask: np.ndarray,
    row: dict,
    prompt: str,
    score: float,
    width: int,
    selection_label: str = "best candidate",
) -> Image.Image:
    bbox = row["bbox_xyxy"]
    left = titled(draw_bbox(image, bbox), f"bbox | frame {row['frame']} | {row.get('source', 'unknown')}", width)
    right = titled(
        overlay_mask(image, mask, bbox),
        f"SAM2 {selection_label} | top score {score:.3f} | {prompt}",
        width,
    )
    result = Image.new("RGB", (left.width + right.width, left.height), "black")
    result.paste(left, (0, 0)); result.paste(right, (left.width, 0))
    return result


def frame_metrics(mask: np.ndarray, bbox: list[float], score: float, previous: np.ndarray | None) -> dict:
    height, width = mask.shape
    x1, y1, x2, y2 = bbox
    ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
    ix2, iy2 = min(width, int(math.ceil(x2))), min(height, int(math.ceil(y2)))
    box_mask = np.zeros_like(mask, dtype=bool); box_mask[iy1:iy2, ix1:ix2] = True
    area = int(mask.sum()); box_area = max(1, int(box_mask.sum()))
    outside = int((mask & ~box_mask).sum())
    temporal_iou = None
    if previous is not None:
        union = int((mask | previous).sum()); intersection = int((mask & previous).sum())
        temporal_iou = intersection / max(union, 1)
    return {
        "predicted_iou_score": score,
        "mask_pixels": area,
        "bbox_pixels": box_area,
        "mask_to_bbox_area": area / box_area,
        "outside_bbox_fraction": outside / max(area, 1),
        "temporal_mask_iou": temporal_iou,
    }


def select_candidate_mask(
    candidates: torch.Tensor,
    scores: torch.Tensor,
    bbox: list[float],
    mode: str,
    score_delta: float,
    minimum_score: float,
    clip_union_to_bbox: bool,
) -> tuple[np.ndarray, list[int]]:
    """Select top-1 or union plausible multimask alternatives into one target mask."""
    best = int(scores.argmax())
    if mode == "best":
        return candidates[best].numpy() > 0, [best]

    cutoff = max(float(scores[best]) - score_delta, minimum_score)
    selected = [index for index, score in enumerate(scores) if float(score) >= cutoff]
    if best not in selected:
        selected.append(best)
    mask = np.logical_or.reduce([(candidates[index].numpy() > 0) for index in selected])
    if clip_union_to_bbox:
        height, width = mask.shape
        x1, y1, x2, y2 = bbox
        ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
        ix2, iy2 = min(width, int(math.ceil(x2))), min(height, int(math.ceil(y2)))
        clipped = np.zeros_like(mask)
        clipped[iy1:iy2, ix1:ix2] = mask[iy1:iy2, ix1:ix2]
        mask = clipped
    return mask, sorted(selected)


def contact_sheet(paths: list[Path], output: Path, columns: int = 2) -> None:
    images = [Image.open(path).convert("RGB") for path in paths]
    cell_width = 960
    resized = []
    for image in images:
        cell_height = int(round(image.height * cell_width / image.width))
        resized.append(image.resize((cell_width, cell_height), Image.Resampling.LANCZOS))
    rows = math.ceil(len(resized) / columns)
    cell_height = max(image.height for image in resized)
    canvas = Image.new("RGB", (cell_width * columns, cell_height * rows), "black")
    for index, image in enumerate(resized):
        canvas.paste(image, ((index % columns) * cell_width, (index // columns) * cell_height))
    canvas.save(output, quality=92)


def main(args: argparse.Namespace) -> None:
    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    label_member, label = load_label(dataset / "labels.zip", args.episode, args.camera)
    rows = sorted(label["frames"], key=lambda row: int(row["frame"]))
    prompts = keyframe_prompts(label)
    auxiliary_boxes = object_boxes_at_keyframes(label) if args.add_held_object_box else {}
    video = dataset / "videos" / f"chunk-{args.episode // 1000:03d}" / f"observation.images.rgb.{args.camera}" / f"episode_{args.episode:06d}.mp4"
    fps = float(json.loads((dataset / "meta/info.json").read_text())["fps"])

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = Sam2Model.from_pretrained(args.model, local_files_only=args.local_files_only).to(device).eval()
    processor = Sam2Processor.from_pretrained(args.model, local_files_only=args.local_files_only)
    print(f"device={device} frames={len(rows)} video={video}", flush=True)

    started = time.time()
    records = []
    masks = []
    previous = None
    sample_paths = []
    panel_dir = output_dir / "overlay_frames"; panel_dir.mkdir(exist_ok=True)
    mask_path = output_dir / f"sam2_masks_ep{args.episode:06d}_{args.camera}.npz"
    contact_path = output_dir / "contact_sheet.jpg"
    output_video = output_dir / f"sam2_bbox_ep{args.episode:06d}_{args.camera}.mp4"
    with tempfile.TemporaryDirectory(prefix="sam2_bbox_video_") as temporary:
        temporary = Path(temporary)
        source_dir = temporary / "source"; source_dir.mkdir()
        frame_paths = extract_frames(video, source_dir)
        last_labeled_frame = max(int(row["frame"]) for row in rows)
        if last_labeled_frame >= len(frame_paths):
            raise RuntimeError(
                f"Label references missing video frame {last_labeled_frame}; video has {len(frame_paths)} frames"
            )
        if len(frame_paths) != len(rows):
            print(
                f"Video/label length differs: video={len(frame_paths)} labeled={len(rows)}; "
                "processing labeled frames only",
                flush=True,
            )

        sample_indices = set(np.linspace(0, len(rows) - 1, args.contact_sheet_frames).round().astype(int).tolist())
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            batch_images = [Image.open(frame_paths[int(row["frame"])]).convert("RGB") for row in batch_rows]
            batch_boxes = [
                [row["bbox_xyxy"], auxiliary_box_for_frame(row, auxiliary_boxes)]
                if args.add_held_object_box else [row["bbox_xyxy"]]
                for row in batch_rows
            ]
            inputs = processor(images=batch_images, input_boxes=batch_boxes, return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = model(**inputs, multimask_output=True)
            post_masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"].cpu())
            scores = outputs.iou_scores.detach().float().cpu()

            for local_index, (row, image, candidates) in enumerate(zip(batch_rows, batch_images, post_masks)):
                prompt_masks = []
                prompt_candidate_scores = []
                prompt_selected_candidates = []
                for prompt_index in range(len(batch_boxes[local_index])):
                    candidate_scores = scores[local_index, prompt_index]
                    prompt_mask, selected_candidates = select_candidate_mask(
                        candidates[prompt_index],
                        candidate_scores,
                        row["bbox_xyxy"],
                        args.mask_selection,
                        args.candidate_score_delta,
                        args.min_candidate_score,
                        args.clip_union_to_bbox,
                    )
                    prompt_masks.append(prompt_mask)
                    prompt_candidate_scores.append([float(value) for value in candidate_scores])
                    prompt_selected_candidates.append(selected_candidates)
                mask = np.logical_or.reduce(prompt_masks)
                score = max(max(values) for values in prompt_candidate_scores)
                metrics = frame_metrics(mask, row["bbox_xyxy"], score, previous)
                prompt = prompt_for_frame(row, prompts)
                selection_label = (
                    "best candidate" if args.mask_selection == "best"
                    else f"union candidates {','.join(map(str, selected_candidates))}"
                )
                if args.add_held_object_box:
                    selection_label += " + held-object box"
                record = {
                    "frame": int(row["frame"]),
                    "bbox_xyxy": row["bbox_xyxy"],
                    "source": row.get("source"),
                    "prompt": prompt,
                    "input_boxes": batch_boxes[local_index],
                    "candidate_scores_per_box": prompt_candidate_scores,
                    "selected_candidate_indices_per_box": prompt_selected_candidates,
                    **metrics,
                }
                records.append(record); masks.append(mask.astype(np.uint8)); previous = mask
                panel_path = panel_dir / f"{int(row['frame']):06d}.jpg"
                make_panel(image, mask, row, prompt, score, args.panel_width, selection_label).save(panel_path, quality=92)
                if int(row["frame"]) in sample_indices:
                    copied = output_dir / f"sample_frame_{int(row['frame']):06d}.jpg"
                    make_panel(image, mask, row, prompt, score, args.panel_width, selection_label).save(copied, quality=94)
                    sample_paths.append(copied)
            processed = min(start + args.batch_size, len(rows))
            elapsed = time.time() - started
            print(f"processed={processed}/{len(rows)} elapsed={elapsed:.1f}s", flush=True)

        # Persist expensive inference outputs before attempting video encoding.
        np.savez_compressed(mask_path, masks=np.stack(masks))
        contact_sheet(sorted(sample_paths), contact_path)
        subprocess.run(
            [
                "ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps),
                "-i", str(panel_dir / "%06d.jpg"), "-c:v", "mpeg4", "-pix_fmt", "yuv420p",
                "-q:v", "3", str(output_video),
            ],
            check=True,
        )

    summary = {
        "dataset": str(dataset), "video": str(video), "label_member": label_member,
        "model": args.model, "device": str(device), "frames": len(records), "fps": fps,
        "method": (
            "independent per-frame SAM2.1 box prompt; "
            + (
                "best of three masks by predicted IoU"
                if args.mask_selection == "best"
                else "union multimask candidates within score delta, optionally clipped to bbox"
            )
        ),
        "mask_selection": args.mask_selection,
        "candidate_score_delta": args.candidate_score_delta,
        "min_candidate_score": args.min_candidate_score,
        "clip_union_to_bbox": args.clip_union_to_bbox,
        "add_held_object_box": args.add_held_object_box,
        "output_video": str(output_video), "mask_npz": str(mask_path), "contact_sheet": str(contact_path),
        "elapsed_seconds": time.time() - started,
        "means": {
            key: float(np.mean([row[key] for row in records if row[key] is not None]))
            for key in ("predicted_iou_score", "mask_to_bbox_area", "outside_bbox_fraction", "temporal_mask_iou")
        },
        "records": records,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"outputs": {"video": str(output_video), "contact_sheet": str(contact_path), "summary": str(summary_path)}, "means": summary["means"]}, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=20)
    parser.add_argument("--camera", default="cam_left_head")
    parser.add_argument("--model", default="facebook/sam2.1-hiera-tiny")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--panel-width", type=int, default=640)
    parser.add_argument("--contact-sheet-frames", type=int, default=12)
    parser.add_argument("--mask-selection", choices=("best", "union"), default="best")
    parser.add_argument("--candidate-score-delta", type=float, default=0.15)
    parser.add_argument("--min-candidate-score", type=float, default=0.5)
    parser.add_argument("--clip-union-to-bbox", action="store_true")
    parser.add_argument(
        "--add-held-object-box",
        action="store_true",
        help="Prompt both the primary bbox and an overlapping object candidate retained at arm/gripper keyframes",
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
