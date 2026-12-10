#!/usr/bin/env python3
"""Qualitatively evaluate DINOv2 localization inside GroundingDINO boxes.

The script intentionally has no torchvision/OpenCV dependency. It reads labels
directly from labels.zip, decodes selected video frames with ffmpeg, and writes
four-panel comparisons for object-only and object/robot-interaction keyframes.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from transformers import Dinov2Model


CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist")
INTERACTION_WORDS = ("arm", "gripper", "caught")
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def phase_for_prompt(prompt: str) -> str:
    value = prompt.lower()
    return "interaction" if any(word in value for word in INTERACTION_WORDS) else "object"


def label_keyframes(labels_zip: Path) -> list[dict]:
    rows = []
    with zipfile.ZipFile(labels_zip) as archive:
        for member in sorted(name for name in archive.namelist() if name.endswith(".json")):
            label = json.loads(archive.read(member))
            camera = str(label["camera"]).split(".")[-1]
            if camera not in CAMERAS:
                continue
            for keyframe in label.get("keyframes", []):
                candidate = keyframe.get("candidate") or {}
                prompt = str(keyframe.get("prompt") or candidate.get("prompt") or "unknown")
                rows.append(
                    {
                        "episode_index": int(label["episode_index"]),
                        "camera": camera,
                        "frame": int(keyframe["frame"]),
                        "bbox_xyxy": [float(value) for value in keyframe["bbox_xyxy"]],
                        "prompt": prompt,
                        "score": float(keyframe.get("score") or candidate.get("score") or 0.0),
                        "phase": phase_for_prompt(prompt),
                        "label_member": member,
                    }
                )
    return rows


def evenly_spaced_unique(rows: list[dict], count: int) -> list[dict]:
    unique = []
    seen = set()
    for row in sorted(rows, key=lambda item: (item["episode_index"], item["frame"], -item["score"])):
        key = (row["episode_index"], row["frame"])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    if len(unique) <= count:
        return unique
    positions = np.linspace(0, len(unique) - 1, count + 2)[1:-1]
    return [unique[int(round(position))] for position in positions]


def select_samples(rows: list[dict], per_group: int) -> list[dict]:
    selected = []
    for phase in ("object", "interaction"):
        for camera in CAMERAS:
            group = [row for row in rows if row["phase"] == phase and row["camera"] == camera]
            if not group:
                raise RuntimeError(f"No keyframes for phase={phase}, camera={camera}")
            selected.extend(evenly_spaced_unique(group, per_group))
    return selected


def decode_frame(video: Path, frame: int) -> Image.Image:
    command = [
        "ffmpeg", "-loglevel", "error", "-i", str(video),
        "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1",
        "-f", "image2pipe", "-vcodec", "png", "pipe:1",
    ]
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE)
    if not result.stdout:
        raise RuntimeError(f"ffmpeg returned no frame: {video} frame={frame}")
    return Image.open(BytesIO(result.stdout)).convert("RGB")


def expanded_crop(image: Image.Image, bbox: list[float], margin: float) -> tuple[Image.Image, tuple[int, int, int, int], list[float]]:
    x1, y1, x2, y2 = bbox
    width, height = x2 - x1, y2 - y1
    crop_box = (
        max(0, int(math.floor(x1 - width * margin))),
        max(0, int(math.floor(y1 - height * margin))),
        min(image.width, int(math.ceil(x2 + width * margin))),
        min(image.height, int(math.ceil(y2 + height * margin))),
    )
    if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
        raise RuntimeError(f"Invalid crop for bbox={bbox}")
    local_bbox = [x1 - crop_box[0], y1 - crop_box[1], x2 - crop_box[0], y2 - crop_box[1]]
    return image.crop(crop_box), crop_box, local_bbox


def preprocess(image: Image.Image, size: int) -> torch.Tensor:
    resized = image.resize((size, size), Image.Resampling.BICUBIC)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def patch_inside_bbox(local_bbox: list[float], crop_size: tuple[int, int], grid: int) -> torch.Tensor:
    width, height = crop_size
    x1, y1, x2, y2 = local_bbox
    xs = (torch.arange(grid, dtype=torch.float32) + 0.5) * width / grid
    ys = (torch.arange(grid, dtype=torch.float32) + 0.5) * height / grid
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)


def normalized(values: torch.Tensor) -> torch.Tensor:
    flat = values.float().flatten()
    low, high = torch.quantile(flat, torch.tensor([0.02, 0.98]))
    return ((values.float() - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)


def cosine_kmeans(features: torch.Tensor, clusters: int, iterations: int = 20) -> torch.Tensor:
    features = F.normalize(features.float(), dim=-1)
    clusters = max(1, min(clusters, len(features)))
    centers = [features[0]]
    for _ in range(1, clusters):
        similarity = features @ torch.stack(centers).T
        index = (1 - similarity.max(dim=1).values).argmax()
        centers.append(features[index])
    centers = torch.stack(centers)
    for _ in range(iterations):
        assignment = (features @ centers.T).argmax(dim=1)
        updated = []
        for index in range(clusters):
            members = features[assignment == index]
            updated.append(F.normalize(members.mean(dim=0), dim=0) if len(members) else centers[index])
        new_centers = torch.stack(updated)
        if torch.allclose(new_centers, centers, atol=1e-4):
            break
        centers = new_centers
    return centers


def otsu_threshold(values: np.ndarray) -> float:
    if values.size == 0 or float(values.max() - values.min()) < 1e-6:
        return 0.5
    histogram, edges = np.histogram(values, bins=64, range=(0.0, 1.0))
    probabilities = histogram.astype(np.float64) / max(histogram.sum(), 1)
    centers = (edges[:-1] + edges[1:]) / 2
    omega = np.cumsum(probabilities)
    mean = np.cumsum(probabilities * centers)
    total = mean[-1]
    variance = (total * omega - mean) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return float(centers[int(np.argmax(variance))])


@torch.inference_mode()
def infer_maps(model: Dinov2Model, pixel_values: torch.Tensor, inside: torch.Tensor) -> dict[str, torch.Tensor | float]:
    output = model(pixel_values, output_attentions=True, output_hidden_states=True)
    patch_count = output.last_hidden_state.shape[1] - 1
    grid = int(round(math.sqrt(patch_count)))
    if grid * grid != patch_count:
        raise RuntimeError(f"Non-square DINO patch grid: {patch_count}")

    features = torch.stack([hidden[0, 1:] for hidden in output.hidden_states[-4:]]).mean(dim=0)
    features = F.normalize(features.float(), dim=-1)
    inside_flat = inside.flatten()

    attention = output.attentions[-1][0, :, 0, 1:].mean(dim=0).reshape(grid, grid)
    attention = normalized(attention)

    centered = features - features.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    pca = (centered @ vh[0]).reshape(grid, grid)
    if pca.flatten()[inside_flat].mean() < pca.flatten()[~inside_flat].mean():
        pca = -pca
    pca = normalized(pca)

    background = features[~inside_flat]
    centers = cosine_kmeans(background, clusters=4)
    foreground = (1 - (features @ centers.T).max(dim=1).values).reshape(grid, grid)
    foreground = normalized(foreground)
    threshold = otsu_threshold(foreground[inside].cpu().numpy())
    mask = (foreground >= threshold) & inside

    raw_attention = output.attentions[-1][0, :, 0, 1:].mean(dim=0)
    bbox_attention_mass = float(raw_attention[inside_flat].sum() / raw_attention.sum().clamp_min(1e-8))
    fill_ratio = float(mask.sum() / inside.sum().clamp_min(1))
    separation = float(foreground[inside].mean() - foreground[~inside].mean())
    return {
        "attention": attention,
        "pca": pca,
        "foreground": foreground,
        "mask": mask,
        "threshold": threshold,
        "bbox_attention_mass": bbox_attention_mass,
        "mask_fill_ratio": fill_ratio,
        "foreground_separation": separation,
    }


def jet(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0, 1)
    red = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    return (np.stack((red, green, blue), axis=-1) * 255).astype(np.uint8)


def draw_bbox(image: Image.Image, bbox: list[float], color: tuple[int, int, int] = (0, 255, 80)) -> Image.Image:
    result = image.copy()
    ImageDraw.Draw(result).rectangle(tuple(bbox), outline=color, width=4)
    return result


def heat_overlay(image: Image.Image, crop_box: tuple[int, int, int, int], heat: torch.Tensor, bbox: list[float]) -> Image.Image:
    result = np.asarray(image).copy()
    x1, y1, x2, y2 = crop_box
    heat_image = Image.fromarray((heat.cpu().numpy() * 255).astype(np.uint8)).resize((x2 - x1, y2 - y1), Image.Resampling.BICUBIC)
    colors = jet(np.asarray(heat_image, dtype=np.float32) / 255.0)
    result[y1:y2, x1:x2] = (0.52 * result[y1:y2, x1:x2] + 0.48 * colors).astype(np.uint8)
    return draw_bbox(Image.fromarray(result), bbox)


def mask_overlay(image: Image.Image, crop_box: tuple[int, int, int, int], mask: torch.Tensor, bbox: list[float]) -> Image.Image:
    result = np.asarray(image).copy()
    x1, y1, x2, y2 = crop_box
    mask_image = Image.fromarray((mask.cpu().numpy() * 255).astype(np.uint8)).resize((x2 - x1, y2 - y1), Image.Resampling.NEAREST)
    selected = np.asarray(mask_image) > 0
    region = result[y1:y2, x1:x2]
    green = np.zeros_like(region); green[..., 1] = 255
    region[selected] = (0.45 * region[selected] + 0.55 * green[selected]).astype(np.uint8)
    result[y1:y2, x1:x2] = region
    return draw_bbox(Image.fromarray(result), bbox)


def titled(image: Image.Image, title: str) -> Image.Image:
    canvas = Image.new("RGB", (image.width, image.height + 36), "black")
    canvas.paste(image, (0, 36))
    ImageDraw.Draw(canvas).text((8, 11), title, fill="white")
    return canvas


def make_panel(image: Image.Image, bbox: list[float], crop_box, maps: dict, row: dict) -> Image.Image:
    panels = [
        titled(draw_bbox(image, bbox), f"{row['phase']} | {row['prompt']} | score {row['score']:.2f}"),
        titled(heat_overlay(image, crop_box, maps["attention"], bbox), f"DINO CLS attention | bbox mass {maps['bbox_attention_mass']:.2f}"),
        titled(heat_overlay(image, crop_box, maps["pca"], bbox), "DINO last-4-layer patch PCA"),
        titled(mask_overlay(image, crop_box, maps["mask"], bbox), f"DINO bg-seeded mask | fill {maps['mask_fill_ratio']:.2f}"),
    ]
    canvas = Image.new("RGB", (sum(panel.width for panel in panels), panels[0].height), "black")
    offset = 0
    for panel in panels:
        canvas.paste(panel, (offset, 0)); offset += panel.width
    return canvas


def contact_sheet(paths: list[Path], output: Path, width: int = 1200) -> None:
    images = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        height = int(round(image.height * width / image.width))
        images.append(image.resize((width, height), Image.Resampling.LANCZOS))
    canvas = Image.new("RGB", (width, sum(image.height for image in images)), "black")
    offset = 0
    for image in images:
        canvas.paste(image, (0, offset)); offset += image.height
    canvas.save(output, quality=92)


def main(args: argparse.Namespace) -> None:
    if args.input_size % 14:
        raise ValueError("input-size must be divisible by DINOv2 patch size 14")
    dataset = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = label_keyframes(dataset / "labels.zip")
    selected = select_samples(rows, args.samples_per_group)

    model = Dinov2Model.from_pretrained(
        args.model, local_files_only=args.local_files_only, attn_implementation="eager"
    ).eval()
    records = []
    phase_outputs: dict[str, list[Path]] = {"object": [], "interaction": []}
    for index, row in enumerate(selected):
        video = dataset / "videos/chunk-000" / f"observation.images.rgb.{row['camera']}" / f"episode_{row['episode_index']:06d}.mp4"
        image = decode_frame(video, row["frame"])
        crop, crop_box, local_bbox = expanded_crop(image, row["bbox_xyxy"], args.margin)
        inside = patch_inside_bbox(local_bbox, crop.size, args.input_size // 14)
        maps = infer_maps(model, preprocess(crop, args.input_size), inside)
        filename = f"{index:02d}_{row['phase']}_{row['camera']}_ep{row['episode_index']:06d}_f{row['frame']:06d}.jpg"
        output_path = output_dir / filename
        make_panel(image, row["bbox_xyxy"], crop_box, maps, row).save(output_path, quality=94)
        phase_outputs[row["phase"]].append(output_path)
        record = {
            **row,
            "video": str(video),
            "output": str(output_path),
            "bbox_attention_mass": maps["bbox_attention_mass"],
            "mask_fill_ratio": maps["mask_fill_ratio"],
            "foreground_separation": maps["foreground_separation"],
            "foreground_threshold": maps["threshold"],
        }
        records.append(record)
        print(json.dumps({key: record[key] for key in ("camera", "episode_index", "frame", "phase", "prompt", "mask_fill_ratio", "output")}), flush=True)

    for phase, paths in phase_outputs.items():
        contact_sheet(paths, output_dir / f"contact_sheet_{phase}.jpg")
    summary = {
        "dataset": str(dataset),
        "model": args.model,
        "input_size": args.input_size,
        "crop_margin": args.margin,
        "method": "last-layer CLS attention; last-four-layer PCA; outside-bbox cosine-kmeans background prototypes plus Otsu",
        "samples": records,
        "phase_means": {
            phase: {
                metric: float(np.mean([row[metric] for row in records if row["phase"] == phase]))
                for metric in ("bbox_attention_mass", "mask_fill_ratio", "foreground_separation")
            }
            for phase in ("object", "interaction")
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["phase_means"], indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="facebook/dinov2-small")
    parser.add_argument("--input-size", type=int, default=280)
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--samples-per-group", type=int, default=2)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
