#!/usr/bin/env python3
"""Merge Tasks 371 and 372 as one orange-coffee-can GR00T dataset."""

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
    DATASETS / "Task_000371_Pick_OrangeCoffeeCan_WhiteShelf_Lift0_LJC_lerobot",
    DATASETS / "Task_000372_Pick_IvoryCoffeeCan_WhiteShelf_Lift0_KHM_org_lerobot_orange_video_swap",
]
DEST = DATASETS / "Task_000371_000372_Pick_OrangeCoffeeCan_WhiteShelf_Lift0_lerobot"
INSTRUCTION = "Pick up the orange coffee can."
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


def normalize_table(table: pa.Table, episode: int, frame_offset: int) -> pa.Table:
    vector_type = pa.list_(pa.float32(), 22)
    for name in ("action", "observation.state"):
        pos = table.schema.get_field_index(name)
        if table.schema.field(pos).type != vector_type:
            table = table.set_column(pos, name, pc.cast(table.column(pos), vector_type))
    values = {
        "episode_index": pa.array([episode] * table.num_rows, type=pa.int64()),
        "task_index": pa.array([0] * table.num_rows, type=pa.int64()),
        "subtask_index": pa.array([0] * table.num_rows, type=pa.int64()),
        "index": pc.add(table.column("index").combine_chunks(), pa.scalar(frame_offset, pa.int64())),
    }
    for name, column in values.items():
        table = table.set_column(table.schema.get_field_index(name), name, column)
    return table.replace_schema_metadata(None)


def normalize_annotation(source: Path, destination: Path) -> None:
    annotation = read_json(source)
    annotation["task_name"] = INSTRUCTION
    for row in annotation.get("sub_task_annotation", []):
        row["sub_task_instruction"] = INSTRUCTION
    write_json(destination, annotation)


def main() -> None:
    if DEST.exists():
        raise SystemExit(f"destination already exists: {DEST}")
    infos = [read_json(source / "meta/info.json") for source in SOURCES]
    compatible = ("codebase_version", "robot_type", "fps", "data_path", "video_path", "features")
    for key in compatible:
        if infos[0].get(key) != infos[1].get(key):
            raise ValueError(f"incompatible metadata field: {key}")

    DEST.mkdir(parents=True)
    episode_offset = 0
    frame_offset = 0
    episodes: list[dict] = []
    stats: list[dict] = []
    reuse_tables: list[pa.Table] = []

    for source, info in zip(SOURCES, infos):
        for old_episode in range(info["total_episodes"]):
            new_episode = episode_offset + old_episode
            src_data = source / info["data_path"].format(episode_chunk=0, episode_index=old_episode)
            dst_data = DEST / info["data_path"].format(episode_chunk=0, episode_index=new_episode)
            dst_data.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(normalize_table(pq.read_table(src_data), new_episode, frame_offset), dst_data)

            for key in VIDEO_KEYS:
                src_video = source / info["video_path"].format(
                    episode_chunk=0, video_key=key, episode_index=old_episode
                )
                dst_video = DEST / info["video_path"].format(
                    episode_chunk=0, video_key=key, episode_index=new_episode
                )
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                os.link(src_video, dst_video)

            normalize_annotation(
                source / f"annotations/chunk-000/episode_{old_episode:06d}.json",
                DEST / f"annotations/chunk-000/episode_{new_episode:06d}.json",
            )

        for line in (source / "meta/episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["episode_index"] += episode_offset
            row["tasks"] = [INSTRUCTION]
            # GR00T preparation will rebuild these from normalized annotations.
            row.pop("sub_tasks", None)
            episodes.append(row)
        for line in (source / "meta/episodes_stats.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["episode_index"] += episode_offset
            stats.append(row)

        reuse = pq.read_table(source / "meta/frame_reuse.parquet")
        shifted = pc.add(pc.cast(reuse.column("episode_index"), pa.int64()), episode_offset)
        reuse = reuse.set_column(reuse.schema.get_field_index("episode_index"), "episode_index", shifted)
        reuse_tables.append(reuse.replace_schema_metadata(None))
        episode_offset += info["total_episodes"]
        frame_offset += info["total_frames"]

    meta = DEST / "meta"
    meta.mkdir(exist_ok=True)
    (meta / "episodes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in episodes), encoding="utf-8"
    )
    (meta / "episodes_stats.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in stats), encoding="utf-8"
    )
    task = {"task_index": 0, "task_name": INSTRUCTION, "task": INSTRUCTION}
    (meta / "tasks.jsonl").write_text(json.dumps(task) + "\n", encoding="utf-8")
    pq.write_table(
        pa.table({"subtask_index": pa.array([0], type=pa.int64()), "subtask": [INSTRUCTION]}),
        meta / "subtasks.parquet",
    )
    pq.write_table(pa.concat_tables(reuse_tables), meta / "frame_reuse.parquet")

    merged_info = dict(infos[0])
    merged_info.update(
        total_episodes=episode_offset,
        total_frames=frame_offset,
        total_tasks=1,
        total_videos=episode_offset * len(VIDEO_KEYS),
        total_chunks=1,
        splits={"train": f"0:{episode_offset}"},
    )
    write_json(meta / "info.json", merged_info)
    write_json(DEST / "info.json", merged_info)
    (DEST / "README.md").write_text(
        "# Merged orange coffee-can dataset\n\n"
        "Tasks 000371 and 000372 (orange-video swap) merged as one language task. "
        "Stale ivory instructions from Task 000372 were normalized to orange in this merged copy.\n",
        encoding="utf-8",
    )
    print(DEST)
    print(f"episodes={episode_offset} frames={frame_offset} tasks=1")


if __name__ == "__main__":
    main()
