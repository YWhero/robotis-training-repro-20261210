#!/usr/bin/env python3
"""Prepare a LeRobot v2.1 dataset for CYCLO GR00T grounding Stage 1."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import cv2
from decord import VideoReader, cpu
import numpy as np
import pandas as pd

CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist")
VIDEO_PREFIX = "observation.images.rgb."

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False, encoding="utf-8") as handle:
        tmp = Path(handle.name)
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)

def write_json(path: Path, payload) -> None:
    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

def vector_matrix(series: pd.Series) -> np.ndarray:
    return np.stack([np.asarray(value, dtype=np.float64) for value in series.to_numpy()])

def statistics(values: np.ndarray) -> dict[str, list[float]]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return {
        "mean": arr.mean(axis=0).tolist(), "std": arr.std(axis=0).tolist(),
        "min": arr.min(axis=0).tolist(), "max": arr.max(axis=0).tolist(),
        "q01": np.quantile(arr, 0.01, axis=0).tolist(),
        "q99": np.quantile(arr, 0.99, axis=0).tolist(),
    }

def find_label(dataset: Path, episode: int, camera: str) -> Path:
    matches = list((dataset / "labels/chunk-000" / f"episode_{episode:06d}").rglob(f"{camera}.json"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one label for episode={episode} camera={camera}, found {len(matches)}")
    return matches[0]

def prompt_values(obj) -> list[str]:
    values = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if "prompt" in key.lower():
                if isinstance(value, str):
                    values.append(value)
                elif isinstance(value, list):
                    values.extend(item for item in value if isinstance(item, str))
            values.extend(prompt_values(value))
    elif isinstance(obj, list):
        for value in obj:
            values.extend(prompt_values(value))
    return values

def video_metadata(path: Path) -> tuple[int, int, int]:
    video = VideoReader(str(path), ctx=cpu(0), num_threads=1)
    if len(video) <= 0:
        raise RuntimeError(f"Invalid video metadata: {path}")
    height, width = video[0].shape[:2]
    return len(video), int(width), int(height)

def render_overlay(video_path: Path, frame_index: int, bbox, output_path: Path) -> None:
    video = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
    if frame_index < 0 or frame_index >= len(video):
        raise RuntimeError(f"Cannot decode {video_path} frame {frame_index}")
    frame = cv2.cvtColor(video[frame_index].asnumpy(), cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
    x1, x2 = max(0, min(frame.shape[1]-1, x1)), max(x1+1, min(frame.shape[1], x2))
    y1, y2 = max(0, min(frame.shape[0]-1, y1)), max(y1+1, min(frame.shape[0], y2))
    tint = frame.copy()
    tint[y1:y2, x1:x2, 1] = 255
    frame = cv2.addWeighted(frame, 0.72, tint, 0.28, 0)
    cv2.rectangle(frame, (x1, y1), (x2-1, y2-1), (0, 255, 255), 3)
    cv2.putText(frame, f"GT trash | frame {frame_index}", (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), frame):
        raise RuntimeError(f"Cannot write overlay: {output_path}")

def prepare(args: argparse.Namespace) -> dict:
    dataset = args.dataset.expanduser().resolve()
    meta = dataset / "meta"
    info_path = meta / "info.json"
    info = read_json(info_path)
    episodes = [json.loads(line) for line in (meta/"episodes.jsonl").read_text().splitlines() if line.strip()]
    indices = [int(row["episode_index"]) for row in episodes]
    if indices != list(range(len(episodes))):
        raise RuntimeError("Episode metadata must be contiguous")

    modality = read_json(args.modality_source.expanduser().resolve())
    configured = tuple(modality.get("video", {}).keys())
    if configured != CAMERAS:
        raise RuntimeError(f"Camera config mismatch: {configured} != {CAMERAS}")
    modality["mask"] = {camera: {"original_key": VIDEO_PREFIX+camera} for camera in CAMERAS}
    write_json(meta/"modality.json", modality)

    parquet_frames = []
    for row in episodes:
        episode = int(row["episode_index"])
        path = dataset / info["data_path"].format(
            episode_chunk=episode//int(info["chunks_size"]), episode_index=episode)
        parquet_frames.append(pd.read_parquet(path))
    all_data = pd.concat(parquet_frames, ignore_index=True)
    write_json(meta/"stats.json", {
        "action": statistics(vector_matrix(all_data["action"])),
        "observation.state": statistics(vector_matrix(all_data["observation.state"])),
        "timestamp": statistics(all_data["timestamp"].to_numpy()),
    })

    manifest = []
    prompt_counter = Counter()
    overlays = Counter()
    mask_count = valid_frames = ignored_frames = 0
    for row in episodes:
        episode = int(row["episode_index"])
        expected_length = int(row["length"])
        for camera in CAMERAS:
            video_key = VIDEO_PREFIX + camera
            video_path = dataset / info["video_path"].format(
                episode_chunk=episode//int(info["chunks_size"]),
                episode_index=episode, video_key=video_key)
            frame_count, width, height = video_metadata(video_path)
            if frame_count != expected_length:
                raise RuntimeError(f"Video/data mismatch ep={episode} camera={camera}: {frame_count}!={expected_length}")
            label_path = find_label(dataset, episode, camera)
            label = read_json(label_path)
            if int(label["episode_index"]) != episode or label["camera"] != video_key:
                raise RuntimeError(f"Label identity mismatch: {label_path}")
            prompt_counter.update(prompt_values(label))
            by_frame = {int(item["frame"]): item["bbox_xyxy"] for item in label["frames"]}
            invalid = [index for index in by_frame if index < 0 or index >= frame_count]
            if invalid:
                raise RuntimeError(f"Out-of-range label frames in {label_path}: {invalid[:5]}")
            masks = np.full((frame_count, height, width), 255, dtype=np.uint8)
            rel_mask = (f"masks/chunk-{episode//int(info['chunks_size']):03d}/"
                        f"{video_key}/episode_{episode:06d}_masks.npz")
            for frame_index, bbox in sorted(by_frame.items()):
                x1,y1,x2,y2 = bbox
                ix1, ix2 = max(0,min(width-1,int(np.floor(x1)))), max(1,min(width,int(np.ceil(x2))))
                iy1, iy2 = max(0,min(height-1,int(np.floor(y1)))), max(1,min(height,int(np.ceil(y2))))
                ix2, iy2 = max(ix1+1,ix2), max(iy1+1,iy2)
                masks[frame_index].fill(0)
                masks[frame_index,iy1:iy2,ix1:ix2] = 1
                manifest.append({
                    "episode_index": episode, "camera": camera, "video_key": video_key,
                    "frame_index": frame_index, "bbox_xyxy": [float(v) for v in bbox],
                    "width": width, "height": height,
                    "video_path": str(video_path.relative_to(dataset)),
                    "mask_path": rel_mask, "prompt": "trash",
                })
                if overlays[camera] < args.preparation_overlays_per_camera:
                    render_overlay(video_path, frame_index, bbox,
                        args.output_dir/"preparation_overlays"/camera/
                        f"episode_{episode:06d}_frame_{frame_index:06d}.jpg")
                    overlays[camera] += 1
            mask_path = dataset / rel_mask
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            if args.overwrite_masks or not mask_path.exists():
                tmp = mask_path.with_name(mask_path.stem+".tmp.npz")
                np.savez_compressed(tmp, masks)
                os.replace(tmp, mask_path)
            with np.load(mask_path) as payload:
                stored = payload["arr_0"]
                if stored.shape != masks.shape or stored.dtype != np.uint8:
                    raise RuntimeError(f"Stored mask failed validation: {mask_path}")
            mask_count += 1
            valid_frames += len(by_frame)
            ignored_frames += frame_count-len(by_frame)

    if set(prompt_counter) != {"trash"}:
        raise RuntimeError(f"All prompts must be trash, found {sorted(prompt_counter)}")
    info["mask_path"] = "masks/chunk-{episode_chunk:03d}/{mask_key}/episode_{episode_index:06d}_masks.npz"
    write_json(info_path, info)
    root_info_path = dataset/"info.json"
    if root_info_path.exists():
        root_info = read_json(root_info_path)
        root_info["mask_path"] = info["mask_path"]
        write_json(root_info_path, root_info)
    manifest_path = meta/"grounding_manifest.jsonl"
    atomic_text(manifest_path, "".join(json.dumps(item,separators=(",",":"))+"\n" for item in manifest))
    summary = {
        "dataset": str(dataset), "episodes": len(episodes), "cameras": list(CAMERAS),
        "mask_files": mask_count, "valid_labeled_frames": valid_frames,
        "ignored_unlabeled_frames": ignored_frames, "manifest_rows": len(manifest),
        "prompt_values": sorted(prompt_counter),
        "prompt_occurrences": int(sum(prompt_counter.values())),
        "stats_path": str(meta/"stats.json"), "modality_path": str(meta/"modality.json"),
        "manifest_path": str(manifest_path),
        "overlay_dir": str(args.output_dir/"preparation_overlays"),
    }
    write_json(args.output_dir/"preparation_summary.json", summary)
    return summary

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--modality-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite-masks", action="store_true")
    parser.add_argument("--preparation-overlays-per-camera", type=int, default=3)
    return parser.parse_args()

if __name__ == "__main__":
    print(json.dumps(prepare(parse_args()), ensure_ascii=False, indent=2))
