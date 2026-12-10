#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


VIDEO_KEYS = [
    "observation.images.rgb.cam_left_head",
    "observation.images.rgb.cam_left_wrist",
    "observation.images.rgb.cam_right_head",
    "observation.images.rgb.cam_right_wrist",
]

STITCHED_CAMERA_NAMES = [
    "cam_left_head",
    "cam_left_wrist",
    "cam_right_head",
    "cam_right_wrist",
]


def load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def dump_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=4)
        f.write("\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def vector_column(df: pd.DataFrame, name: str) -> np.ndarray:
    return np.vstack(df[name].to_numpy()).astype(np.float32)


def find_static_runs(df: pd.DataFrame, threshold: float, min_frames: int) -> list[tuple[int, int]]:
    state = vector_column(df, "observation.state")
    action = vector_column(df, "action")
    delta = np.maximum(
        np.abs(np.diff(state, axis=0)).max(axis=1),
        np.abs(np.diff(action, axis=0)).max(axis=1),
    )
    static_pair = delta <= threshold

    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(static_pair):
        if not static_pair[i]:
            i += 1
            continue
        j = i
        while j < len(static_pair) and static_pair[j]:
            j += 1
        # Static pairs i..j-1 correspond to static frames i..j inclusive.
        start, end = i, j + 1
        if end - start >= min_frames:
            runs.append((start, end))
        i = j
    return runs


def mask_from_runs(length: int, runs: list[tuple[int, int]]) -> np.ndarray:
    keep = np.ones(length, dtype=bool)
    for start, end in runs:
        keep[start:end] = False
    if not keep.any():
        raise ValueError("Static trimming removed every frame")
    return keep


def contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < len(mask) and mask[j]:
            j += 1
        runs.append((i, j))
        i = j
    return runs


def ffmpeg_select_expr(keep: np.ndarray) -> str:
    parts = []
    for start, end in contiguous_true_runs(keep):
        parts.append(f"between(n\\,{start}\\,{end - 1})")
    return "+".join(parts)


def trim_video(src: Path, dst: Path, keep: np.ndarray, fps: int, encoder: str, bitrate: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    expr = ffmpeg_select_expr(keep)
    vf = f"select='{expr}',setpts=N/FRAME_RATE/TB"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        vf,
        "-an",
        "-r",
        str(fps),
        "-c:v",
        encoder,
        "-b:v",
        bitrate,
        "-pix_fmt",
        "yuv420p",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def ffprobe_frame_count(path: Path) -> int:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "default=nokey=1:noprint_wrappers=1",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return int(out)


def stats_for_array(arr: np.ndarray) -> dict:
    return {
        "mean": arr.mean(axis=0).astype(float).tolist(),
        "std": arr.std(axis=0).astype(float).tolist(),
        "min": arr.min(axis=0).astype(float).tolist(),
        "max": arr.max(axis=0).astype(float).tolist(),
        "q01": np.quantile(arr, 0.01, axis=0).astype(float).tolist(),
        "q99": np.quantile(arr, 0.99, axis=0).astype(float).tolist(),
    }


def episode_stats(df: pd.DataFrame) -> dict:
    stats = {}
    for key in ["observation.state", "action"]:
        arr = vector_column(df, key)
        item = stats_for_array(arr)
        item["count"] = [int(len(df))]
        stats[key] = item
    ts = df["timestamp"].to_numpy(dtype=np.float64).reshape(-1, 1)
    item = stats_for_array(ts)
    item["count"] = [int(len(df))]
    stats["timestamp"] = item
    return stats


def subtask_ranges(df: pd.DataFrame, texts: dict[int, str]) -> list[dict]:
    ranges = []
    cursor = 0
    for subtask_index in sorted(df["subtask_index"].unique().tolist()):
        count = int((df["subtask_index"] == subtask_index).sum())
        ranges.append(
            {
                "start": cursor,
                "end": cursor + count,
                "text": texts[int(subtask_index)],
            }
        )
        cursor += count
    return ranges


def annotation_ranges(subtasks: list[dict]) -> list[dict]:
    return [
        {
            "sub_task_idx": int(item["start_index"]),
            "sub_task_instruction": item["text"],
            "frame_duration": [int(item["start"]), int(item["end"])],
        }
        for item in subtasks
    ]


def prepare_output(src: Path, dst: Path, overwrite: bool) -> None:
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"{dst} already exists; pass --overwrite to replace it")
        shutil.rmtree(dst)

    def ignore(_dir: str, names: list[str]) -> set[str]:
        return {"data", "videos", "_stitched_subtasks"} & set(names)

    shutil.copytree(src, dst, ignore=ignore)


def process_dataset(args: argparse.Namespace) -> None:
    src = args.source.expanduser().resolve()
    dst = args.output.expanduser().resolve()
    fps = int(load_json(src / "meta" / "info.json")["fps"])
    min_static_frames = max(1, int(math.ceil(args.min_static_seconds * fps)))

    prepare_output(src, dst, args.overwrite)

    episodes = read_jsonl(src / "meta" / "episodes.jsonl")
    episode_by_index = {int(ep["episode_index"]): ep for ep in episodes}

    frame_reuse_path = src / "meta" / "frame_reuse.parquet"
    frame_reuse = pd.read_parquet(frame_reuse_path) if frame_reuse_path.exists() else None
    frame_reuse_rows = []

    new_episodes = []
    episode_stats_rows = []
    all_state = []
    all_action = []
    all_timestamp = []
    global_index = 0
    report_rows = []

    data_files = sorted((src / "data" / "chunk-000").glob("episode_*.parquet"))
    for parquet_path in data_files:
        episode_index = int(parquet_path.stem.split("_")[-1])
        df = pd.read_parquet(parquet_path)
        original_len = len(df)
        runs = find_static_runs(df, args.threshold, min_static_frames)
        keep = mask_from_runs(original_len, runs)

        new_df = df.loc[keep].copy().reset_index(drop=True)
        new_len = len(new_df)
        new_df["index"] = np.arange(global_index, global_index + new_len, dtype=np.int64)
        new_df["timestamp"] = np.arange(new_len, dtype=np.float64) / fps
        global_index += new_len

        out_parquet = dst / "data" / "chunk-000" / parquet_path.name
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        new_df.to_parquet(out_parquet, index=False)

        source_episode = episode_by_index[episode_index]
        text_by_subtask = {
            int(i): item["text"] for i, item in enumerate(source_episode["sub_tasks"])
        }
        ranges = subtask_ranges(new_df, text_by_subtask)
        episode_entry = {
            "episode_index": episode_index,
            "tasks": source_episode["tasks"],
            "length": new_len,
            "sub_tasks": [
                {"start": item["start"], "end": item["end"], "text": item["text"]}
                for item in ranges
            ],
        }
        new_episodes.append(episode_entry)

        ann = load_json(src / "annotations" / "chunk-000" / f"episode_{episode_index:06d}.json")
        ann["meta_data"]["task_duration"] = new_len
        ann["meta_data"]["valid_duration"] = [0, new_len]
        ann["sub_task_annotation"] = [
            {
                "sub_task_idx": idx,
                "sub_task_instruction": item["text"],
                "frame_duration": [item["start"], item["end"]],
            }
            for idx, item in enumerate(ranges)
        ]
        dump_json(dst / "annotations" / "chunk-000" / f"episode_{episode_index:06d}.json", ann)

        if frame_reuse is not None:
            original_to_new = np.full(original_len, -1, dtype=np.int64)
            original_to_new[np.flatnonzero(keep)] = np.arange(new_len, dtype=np.int64)
            subset = frame_reuse[frame_reuse["episode_index"] == episode_index].copy()
            for _, row in subset.iterrows():
                old_target = int(row["target_frame_index"])
                if 0 <= old_target < original_len and original_to_new[old_target] >= 0:
                    frame_reuse_rows.append(
                        {
                            "episode_index": episode_index,
                            "camera": row["camera"],
                            "target_frame_index": int(original_to_new[old_target]),
                        }
                    )

        episode_stats_rows.append({"episode_index": episode_index, "stats": episode_stats(new_df)})
        all_state.append(vector_column(new_df, "observation.state"))
        all_action.append(vector_column(new_df, "action"))
        all_timestamp.append(new_df["timestamp"].to_numpy(dtype=np.float64).reshape(-1, 1))

        video_jobs = []
        for video_key in VIDEO_KEYS:
            video_jobs.append(
                (
                    src / "videos" / "chunk-000" / video_key / f"episode_{episode_index:06d}.mp4",
                    dst / "videos" / "chunk-000" / video_key / f"episode_{episode_index:06d}.mp4",
                )
            )

        if args.include_stitched:
            stitched_dir = src / "_stitched_subtasks" / f"full_{episode_index:06d}"
            for camera in STITCHED_CAMERA_NAMES:
                video_jobs.append(
                    (
                        stitched_dir / f"{camera}.mp4",
                        dst / "_stitched_subtasks" / f"full_{episode_index:06d}" / f"{camera}.mp4",
                    )
                )
            stats_path = stitched_dir / "video_stats.json"
            if stats_path.exists():
                stats_dst = dst / "_stitched_subtasks" / f"full_{episode_index:06d}" / "video_stats.json"
                stats_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(stats_path, stats_dst)

        with ThreadPoolExecutor(max_workers=args.video_workers) as executor:
            futures = [
                executor.submit(trim_video, src_video, dst_video, keep, fps, args.encoder, args.bitrate)
                for src_video, dst_video in video_jobs
            ]
            for future in as_completed(futures):
                future.result()

        for _, dst_video in video_jobs:
            count = ffprobe_frame_count(dst_video)
            if count != new_len:
                raise RuntimeError(f"{dst_video} has {count} frames, expected {new_len}")

        removed = original_len - new_len
        report_rows.append(
            {
                "episode_index": episode_index,
                "original_length": original_len,
                "new_length": new_len,
                "removed_frames": removed,
                "removed_seconds": removed / fps,
                "static_runs": [[int(a), int(b)] for a, b in runs],
            }
        )
        print(
            f"episode {episode_index:06d}: {original_len} -> {new_len} "
            f"(-{removed} frames, {removed / fps:.2f}s)",
            flush=True,
        )

    write_jsonl(dst / "meta" / "episodes.jsonl", new_episodes)
    write_jsonl(dst / "meta" / "episodes_stats.jsonl", episode_stats_rows)
    if frame_reuse is not None:
        pd.DataFrame(frame_reuse_rows).to_parquet(dst / "meta" / "frame_reuse.parquet", index=False)

    info = load_json(dst / "meta" / "info.json")
    info["total_frames"] = int(global_index)
    info["total_videos"] = int(len(VIDEO_KEYS) * len(data_files))
    dump_json(dst / "meta" / "info.json", info)

    stats = {
        "observation.state": stats_for_array(np.vstack(all_state)),
        "action": stats_for_array(np.vstack(all_action)),
        "timestamp": stats_for_array(np.vstack(all_timestamp)),
    }
    dump_json(dst / "meta" / "stats.json", stats)
    dump_json(dst / "trim_static_report.json", {"threshold": args.threshold, "min_static_seconds": args.min_static_seconds, "fps": fps, "episodes": report_rows})

    root_info = load_json(dst / "info.json")
    root_info["static_trim"] = {
        "source_dataset": str(src),
        "threshold": args.threshold,
        "min_static_seconds": args.min_static_seconds,
        "removed_frames": int(sum(row["removed_frames"] for row in report_rows)),
        "original_frames": int(sum(row["original_length"] for row in report_rows)),
        "new_frames": int(global_index),
    }
    dump_json(dst / "info.json", root_info)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=1e-3)
    parser.add_argument("--min-static-seconds", type=float, default=1.0)
    parser.add_argument("--encoder", default="libopenh264")
    parser.add_argument("--bitrate", default="8M")
    parser.add_argument("--video-workers", type=int, default=4)
    parser.add_argument("--include-stitched", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    process_dataset(args)


if __name__ == "__main__":
    main()
