#!/usr/bin/env python3
"""Merge Tasks 347, 433, 462, 480, and 90000 into one GR00T LeRobot v2.1 dataset."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
DATASETS = ROOT / "datasets"
SOURCES = [
    DATASETS / "Task_000347_dispose_general_waste_KHM_LJC_lerobot",
    DATASETS / "Task_000433_dispose_all_waste_Intern_lerobot",
    DATASETS / "Task_000462_dispose_all_waste_Intern_lerobot",
    DATASETS / "Task_000480_dispose_all_waste_KWT_JHJ_lerobot",
    DATASETS / "Task_90000_Pick_UP_Trash_Stay_MCAP_lerobot_v21",
]
DEST = (
    DATASETS
    / "Task_000347_000433_000462_000480_90000_Pick_Up_Trash_Middle_Table_merged_lerobot"
)
VIDEO_KEYS = (
    "observation.images.rgb.cam_left_head",
    "observation.images.rgb.cam_left_wrist",
    "observation.images.rgb.cam_right_head",
    "observation.images.rgb.cam_right_wrist",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def source_path(source: Path, pattern: str, episode: int, chunk_size: int, **kwargs) -> Path:
    return source / pattern.format(
        episode_chunk=episode // chunk_size,
        episode_index=episode,
        **kwargs,
    )


def normalize_table(
    table: pa.Table,
    episode_index: int,
    frame_offset: int,
    task_index: int,
) -> pa.Table:
    vector_type = pa.list_(pa.float32(), 22)
    for name in ("action", "observation.state"):
        pos = table.schema.get_field_index(name)
        if pos < 0:
            raise ValueError(f"missing parquet column: {name}")
        if table.schema.field(pos).type != vector_type:
            table = table.set_column(pos, name, pc.cast(table.column(pos), vector_type))

    replacements = {
        "episode_index": pa.array([episode_index] * table.num_rows, type=pa.int64()),
        "task_index": pa.array([task_index] * table.num_rows, type=pa.int64()),
        "subtask_index": pa.array([task_index] * table.num_rows, type=pa.int64()),
        "index": pc.add(
            table.column("index").combine_chunks(),
            pa.scalar(frame_offset, pa.int64()),
        ),
    }
    for name, values in replacements.items():
        pos = table.schema.get_field_index(name)
        if pos < 0:
            raise ValueError(f"missing parquet column: {name}")
        table = table.set_column(pos, name, values)
    return table.replace_schema_metadata(None)


def normalize_annotation(annotation: dict, episode_length: int) -> dict:
    for key in ("sub_task_annotation", "skill_annotation"):
        for row in annotation.get(key, []):
            if "frame_duration" not in row:
                continue
            start, end = (int(value) for value in row["frame_duration"])
            start = min(max(start, 0), episode_length)
            end = min(max(end, start), episode_length)
            row["frame_duration"] = [start, end]
    meta = annotation.get("meta_data", {})
    if "valid_duration" in meta:
        start, end = (int(value) for value in meta["valid_duration"])
        start = min(max(start, 0), episode_length)
        end = min(max(end, start), episode_length)
        meta["valid_duration"] = [start, end]
    if "task_duration" in meta:
        meta["task_duration"] = episode_length
    return annotation


def main() -> None:
    if DEST.exists():
        raise SystemExit(f"destination already exists: {DEST}")

    infos = [read_json(source / "meta/info.json") for source in SOURCES]
    compatible = ("codebase_version", "robot_type", "fps", "data_path", "video_path", "features")
    for key in compatible:
        if any(info.get(key) != infos[0].get(key) for info in infos[1:]):
            raise ValueError(f"incompatible source metadata field: {key}")

    source_tasks = []
    for source in SOURCES:
        rows = [json.loads(line) for line in (source / "meta/tasks.jsonl").read_text().splitlines()]
        if len(rows) != 1:
            raise ValueError(f"expected exactly one task in {source}")
        source_tasks.append(rows[0]["task"])
    tasks = list(dict.fromkeys(source_tasks))
    task_indices = [tasks.index(task) for task in source_tasks]

    DEST.mkdir(parents=True)
    episode_offset = 0
    frame_offset = 0
    episodes: list[dict] = []
    episode_stats: list[dict] = []
    frame_reuse_tables: list[pa.Table] = []

    for source, info, task, task_index in zip(SOURCES, infos, source_tasks, task_indices):
        chunk_size = int(info["chunks_size"])
        source_episodes = [
            json.loads(line) for line in (source / "meta/episodes.jsonl").read_text().splitlines()
        ]
        source_stats = [
            json.loads(line)
            for line in (source / "meta/episodes_stats.jsonl").read_text().splitlines()
        ]
        if len(source_episodes) != info["total_episodes"] or len(source_stats) != info["total_episodes"]:
            raise ValueError(f"metadata episode count mismatch in {source}")

        for old_episode in range(info["total_episodes"]):
            new_episode = episode_offset + old_episode
            src_data = source_path(source, info["data_path"], old_episode, chunk_size)
            table = normalize_table(
                pq.read_table(src_data), new_episode, frame_offset, task_index
            )
            episode_length = table.num_rows
            if episode_length != int(source_episodes[old_episode]["length"]):
                raise ValueError(f"episode length mismatch: {src_data}")

            dst_data = DEST / info["data_path"].format(
                episode_chunk=0, episode_index=new_episode
            )
            dst_data.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, dst_data)

            for video_key in VIDEO_KEYS:
                src_video = source_path(
                    source,
                    info["video_path"],
                    old_episode,
                    chunk_size,
                    video_key=video_key,
                )
                dst_video = DEST / info["video_path"].format(
                    episode_chunk=0,
                    episode_index=new_episode,
                    video_key=video_key,
                )
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                os.link(src_video, dst_video)

            src_annotation = (
                source
                / "annotations"
                / f"chunk-{old_episode // chunk_size:03d}"
                / f"episode_{old_episode:06d}.json"
            )
            annotation = normalize_annotation(read_json(src_annotation), episode_length)
            dst_annotation = DEST / f"annotations/chunk-000/episode_{new_episode:06d}.json"
            write_json(dst_annotation, annotation)

            episode = dict(source_episodes[old_episode])
            episode["episode_index"] = new_episode
            episode["tasks"] = [task]
            episode["sub_tasks"] = [
                {
                    "start": row["frame_duration"][0],
                    "end": row["frame_duration"][1],
                    "text": row["sub_task_instruction"],
                }
                for row in annotation.get("sub_task_annotation", [])
            ]
            episodes.append(episode)

            stat = dict(source_stats[old_episode])
            stat["episode_index"] = new_episode
            episode_stats.append(stat)

        reuse = pq.read_table(source / "meta/frame_reuse.parquet")
        shifted = pc.add(pc.cast(reuse.column("episode_index"), pa.int64()), episode_offset)
        reuse = reuse.set_column(
            reuse.schema.get_field_index("episode_index"), "episode_index", shifted
        )
        frame_reuse_tables.append(reuse.replace_schema_metadata(None))

        episode_offset += info["total_episodes"]
        frame_offset += info["total_frames"]

    meta = DEST / "meta"
    meta.mkdir(exist_ok=True)
    (meta / "episodes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in episodes),
        encoding="utf-8",
    )
    (meta / "episodes_stats.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in episode_stats),
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        "".join(
            json.dumps({"task_index": i, "task_name": task, "task": task}) + "\n"
            for i, task in enumerate(tasks)
        ),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table({"subtask_index": pa.array(range(len(tasks)), type=pa.int64()), "subtask": tasks}),
        meta / "subtasks.parquet",
    )
    pq.write_table(pa.concat_tables(frame_reuse_tables), meta / "frame_reuse.parquet")

    merged_info = dict(infos[0])
    merged_info.update(
        total_episodes=episode_offset,
        total_frames=frame_offset,
        total_tasks=len(tasks),
        total_videos=episode_offset * len(VIDEO_KEYS),
        total_chunks=1,
        chunks_size=10000,
        splits={"train": f"0:{episode_offset}"},
    )
    write_json(meta / "info.json", merged_info)
    write_json(DEST / "info.json", merged_info)
    (DEST / "README.md").write_text(
        "# Merged trash-pickup dataset\n\n"
        "Merged from Tasks 000347, 000433, 000462, 000480, and 90000. "
        "Source datasets are unchanged; videos are hard-linked.\n",
        encoding="utf-8",
    )
    print(DEST)
    print(
        f"episodes={episode_offset} frames={frame_offset} "
        f"videos={episode_offset * len(VIDEO_KEYS)} tasks={len(tasks)}"
    )


if __name__ == "__main__":
    main()
