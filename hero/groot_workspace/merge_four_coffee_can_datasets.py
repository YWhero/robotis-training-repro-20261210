#!/usr/bin/env python3
"""Merge coffee-can LeRobot v2.1 datasets into one GR00T-ready dataset."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
DATASETS = ROOT / "datasets"
DEST = DATASETS / "Task_000371_000373_000374_000379_Pick_CoffeeCans_WhiteShelf_Lift0_lerobot"
SOURCES = [
    (DATASETS / "Task_000371_Pick_OrangeCoffeeCan_WhiteShelf_Lift0_LJC_lerobot", 1),
    (DATASETS / "Task_000373_Pick_GreenCoffeeCan_WhiteShelf_Lift0_KHM_lerobot", 0),
    (DATASETS / "Task_000374_Pick_BlackCoffeeCan_WhiteShelf_Lift0_LJC_KHM_lerobot", 2),
    (DATASETS / "Task_000379_Pick_GreenCoffeeCan_WhiteShelf_Lift0_KHM_lerobot", 0),
]
TASKS = [
    "Pick up the green coffee can.",
    "Pick up the orange coffee can.",
    "Pick up the black coffee can.",
]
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


def normalize_table(table: pa.Table, episode: int, frame_offset: int, task: int) -> pa.Table:
    vector_type = pa.list_(pa.float32(), 22)
    for name in ("action", "observation.state"):
        pos = table.schema.get_field_index(name)
        if table.schema.field(pos).type != vector_type:
            table = table.set_column(pos, name, pc.cast(table.column(pos), vector_type))

    replacements = {
        "episode_index": pa.array([episode] * table.num_rows, type=pa.int64()),
        "task_index": pa.array([task] * table.num_rows, type=pa.int64()),
        "subtask_index": pa.array([task] * table.num_rows, type=pa.int64()),
        "index": pc.add(table.column("index").combine_chunks(), pa.scalar(frame_offset, pa.int64())),
    }
    for name, column in replacements.items():
        table = table.set_column(table.schema.get_field_index(name), name, column)
    return table.replace_schema_metadata(None)


def validate_sources(infos: list[dict]) -> None:
    keys = ("codebase_version", "robot_type", "fps", "data_path", "video_path", "features")
    for key in keys:
        if any(info.get(key) != infos[0].get(key) for info in infos[1:]):
            raise ValueError(f"incompatible source metadata field: {key}")
    for source, task_index in SOURCES:
        task_rows = [json.loads(line) for line in (source / "meta/tasks.jsonl").read_text().splitlines()]
        if len(task_rows) != 1 or task_rows[0].get("task") != TASKS[task_index]:
            raise ValueError(f"unexpected task instruction in {source}")


def main() -> None:
    if DEST.exists():
        raise SystemExit(f"destination already exists: {DEST}")
    infos = [read_json(source / "meta/info.json") for source, _ in SOURCES]
    validate_sources(infos)
    DEST.mkdir(parents=True)

    episode_offset = 0
    frame_offset = 0
    episodes: list[dict] = []
    episode_stats: list[dict] = []
    frame_reuse: list[pa.Table] = []

    for (source, task_index), info in zip(SOURCES, infos):
        for old_episode in range(info["total_episodes"]):
            new_episode = episode_offset + old_episode
            src_data = source / info["data_path"].format(episode_chunk=0, episode_index=old_episode)
            dst_data = DEST / info["data_path"].format(episode_chunk=0, episode_index=new_episode)
            dst_data.parent.mkdir(parents=True, exist_ok=True)
            table = normalize_table(pq.read_table(src_data), new_episode, frame_offset, task_index)
            pq.write_table(table, dst_data)

            for video_key in VIDEO_KEYS:
                src = source / info["video_path"].format(
                    episode_chunk=0, video_key=video_key, episode_index=old_episode
                )
                dst = DEST / info["video_path"].format(
                    episode_chunk=0, video_key=video_key, episode_index=new_episode
                )
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(src, dst)

            src = source / f"annotations/chunk-000/episode_{old_episode:06d}.json"
            dst = DEST / f"annotations/chunk-000/episode_{new_episode:06d}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        for line in (source / "meta/episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["episode_index"] += episode_offset
            row["tasks"] = [TASKS[task_index]]
            episodes.append(row)
        for line in (source / "meta/episodes_stats.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["episode_index"] += episode_offset
            episode_stats.append(row)

        reuse = pq.read_table(source / "meta/frame_reuse.parquet")
        shifted = pc.add(pc.cast(reuse.column("episode_index"), pa.int64()), episode_offset)
        reuse = reuse.set_column(reuse.schema.get_field_index("episode_index"), "episode_index", shifted)
        frame_reuse.append(reuse.replace_schema_metadata(None))
        episode_offset += info["total_episodes"]
        frame_offset += info["total_frames"]

    meta = DEST / "meta"
    meta.mkdir(exist_ok=True)
    (meta / "episodes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in episodes), encoding="utf-8"
    )
    (meta / "episodes_stats.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in episode_stats), encoding="utf-8"
    )
    (meta / "tasks.jsonl").write_text(
        "".join(
            json.dumps({"task_index": i, "task_name": task, "task": task}) + "\n"
            for i, task in enumerate(TASKS)
        ),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table({"subtask_index": pa.array(range(3), type=pa.int64()), "subtask": TASKS}),
        meta / "subtasks.parquet",
    )
    pq.write_table(pa.concat_tables(frame_reuse), meta / "frame_reuse.parquet")

    info = dict(infos[0])
    info.update(
        total_episodes=episode_offset,
        total_frames=frame_offset,
        total_tasks=len(TASKS),
        total_videos=episode_offset * len(VIDEO_KEYS),
        total_chunks=1,
        splits={"train": f"0:{episode_offset}"},
    )
    write_json(meta / "info.json", info)
    write_json(DEST / "info.json", info)
    (DEST / "README.md").write_text(
        "# Merged coffee-can dataset\n\n"
        "Merged from Tasks 000371, 000373, 000374, and 000379. "
        "Language and task indices distinguish green, orange, and black cans.\n",
        encoding="utf-8",
    )
    print(DEST)
    print(f"episodes={episode_offset} frames={frame_offset} tasks={len(TASKS)}")


if __name__ == "__main__":
    main()
