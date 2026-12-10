#!/usr/bin/env python3
"""Merge the two GreenCoffeeCan LeRobot v2.1 datasets without altering sources."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
SOURCES = [
    ROOT / "datasets/Task_000730_Place_PaperTowelRoll_On_Holder_KJM_WJW_lerobot",
    ROOT / "datasets/Task_000732_Place_PaperTowelRoll_On_Holder_KJM_WJW_lerobot",
    ROOT / "datasets/Task_000733_Place_PaperTowelRoll_On_Holder_KJM_WJW_lerobot",
]
DEST = ROOT / "datasets/Task_000730_000732_000733_Place_PaperTowelRoll_On_Holder_lerobot"
VIDEO_KEYS = (
    "observation.images.rgb.cam_left_head",
    "observation.images.rgb.cam_left_wrist",
    "observation.images.rgb.cam_right_head",
    "observation.images.rgb.cam_right_wrist",
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def normalize_vectors(table: pa.Table) -> pa.Table:
    """Use one Arrow type across inputs (the source archives differ here)."""
    target = pa.list_(pa.float32(), 22)
    for name in ("action", "observation.state"):
        idx = table.schema.get_field_index(name)
        if idx >= 0 and table.schema.field(idx).type != target:
            table = table.set_column(idx, name, pc.cast(table.column(idx), target))
    return table.replace_schema_metadata(None)


def main() -> None:
    if DEST.exists():
        raise SystemExit(f"destination already exists: {DEST}")

    infos = [load_json(source / "meta/info.json") for source in SOURCES]
    comparable = ("codebase_version", "robot_type", "fps", "data_path", "video_path", "features")
    for key in comparable:
        if infos[0].get(key) != infos[1].get(key):
            raise SystemExit(f"incompatible datasets: meta/info.json field {key!r} differs")

    DEST.mkdir(parents=True)
    episode_offset = 0
    frame_offset = 0
    merged_episodes: list[dict] = []
    merged_stats: list[dict] = []
    frame_reuse_tables: list[pa.Table] = []

    for source, info in zip(SOURCES, infos):
        episode_count = info["total_episodes"]
        for old_episode in range(episode_count):
            new_episode = episode_offset + old_episode

            src_data = source / info["data_path"].format(episode_chunk=0, episode_index=old_episode)
            dst_data = DEST / info["data_path"].format(episode_chunk=0, episode_index=new_episode)
            dst_data.parent.mkdir(parents=True, exist_ok=True)
            table = normalize_vectors(pq.read_table(src_data))
            table = table.set_column(
                table.schema.get_field_index("episode_index"),
                "episode_index",
                pa.array([new_episode] * table.num_rows, type=pa.int64()),
            )
            old_index = table.column("index").combine_chunks()
            table = table.set_column(
                table.schema.get_field_index("index"),
                "index",
                pc.add(old_index, pa.scalar(frame_offset, pa.int64())),
            )
            pq.write_table(table, dst_data)

            for video_key in VIDEO_KEYS:
                src_video = source / info["video_path"].format(
                    episode_chunk=0, video_key=video_key, episode_index=old_episode
                )
                dst_video = DEST / info["video_path"].format(
                    episode_chunk=0, video_key=video_key, episode_index=new_episode
                )
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                os.link(src_video, dst_video)

            src_annotation = source / f"annotations/chunk-000/episode_{old_episode:06d}.json"
            if src_annotation.exists():
                dst_annotation = DEST / f"annotations/chunk-000/episode_{new_episode:06d}.json"
                dst_annotation.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_annotation, dst_annotation)

        for line in (source / "meta/episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["episode_index"] += episode_offset
            merged_episodes.append(row)
        for line in (source / "meta/episodes_stats.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["episode_index"] += episode_offset
            merged_stats.append(row)

        reuse = pq.read_table(source / "meta/frame_reuse.parquet")
        reuse_episode = pc.add(pc.cast(reuse.column("episode_index"), pa.int64()), episode_offset)
        reuse = reuse.set_column(reuse.schema.get_field_index("episode_index"), "episode_index", reuse_episode)
        frame_reuse_tables.append(reuse.replace_schema_metadata(None))

        episode_offset += episode_count
        frame_offset += info["total_frames"]

    meta = DEST / "meta"
    meta.mkdir(exist_ok=True)
    (meta / "episodes.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in merged_episodes))
    (meta / "episodes_stats.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in merged_stats))
    shutil.copy2(SOURCES[0] / "meta/tasks.jsonl", meta / "tasks.jsonl")
    shutil.copy2(SOURCES[0] / "meta/subtasks.parquet", meta / "subtasks.parquet")
    pq.write_table(pa.concat_tables(frame_reuse_tables), meta / "frame_reuse.parquet")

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
        "# Merged LeRobot dataset\n\n"
        "Sources: Task_000373 and Task_000379. Original source datasets are unchanged.\n"
    )
    print(DEST)
    print(f"episodes={episode_offset} frames={frame_offset} videos={episode_offset * len(VIDEO_KEYS)}")


if __name__ == "__main__":
    main()
