"""Compose five v2.1 datasets with one full-task prompt and three selected views."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from torchcodec.decoders import VideoDecoder

import modality  # Registers the right-arm GR00T modality for relative statistics.
from common import DATA, write

ROOT = DATA.parent
TASKS = ("784", "786", "789", "875", "876")
CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist")
INSTRUCTION = "Insert the paper towel roll onto the holder spindle in smooth attempt, release it, wait until it settles, and retreat the right arm safely."
HORIZON = 24
SOURCE_PROMPTS = {INSTRUCTION, INSTRUCTION.replace("in smooth attempt", "in one smooth attempt")}
ALL_CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_head", "cam_right_wrist")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def source_records():
    infos, records, duplicates = {}, [], []
    seen_numeric, seen_video = {}, {}
    schema = None
    left_low, left_high = np.full(8, np.inf), np.full(8, -np.inf)
    counts = {}
    for task in TASKS:
        source = ROOT / "raw" / f"Task_000{task}_Place_PaperTowelRoll_On_Holder_KJM_lerobot"
        info = json.loads((source / "meta/info.json").read_text())
        if (info["codebase_version"], info["robot_type"], info["fps"]) != ("v2.1", "ffw_sg2_rev1", 15):
            raise ValueError(f"Unexpected source schema: {task}")
        selected_schema = {key: info["features"][key] for key in ("action", "observation.state")}
        if schema is None:
            schema = selected_schema
        if schema != selected_schema or selected_schema["action"]["shape"] != [22]:
            raise ValueError(f"Joint schema/order mismatch: {task}")
        expected_right = [f"arm_r_joint{i}" for i in range(1, 8)] + ["gripper_r_joint1"]
        if selected_schema["action"]["names"][8:16] != expected_right:
            raise ValueError("Right-arm action joint order changed")
        if rows(source / "meta/tasks.jsonl")[0]["task"] not in SOURCE_PROMPTS:
            raise ValueError(f"Full-task instruction differs: {task}")
        episodes = rows(source / "meta/episodes.jsonl")
        if len(episodes) != info["total_episodes"] or not episodes:
            raise ValueError(f"Episode count mismatch: {task}")
        infos[task] = info
        counts[task] = len(episodes)
        for episode in episodes:
            index = episode["episode_index"]
            if len(episode["tasks"]) != 1 or episode["tasks"][0] not in SOURCE_PROMPTS:
                raise ValueError(f"Episode prompt mismatch: {task}/{index}")
            chunk = index // info["chunks_size"]
            parquet = source / info["data_path"].format(episode_chunk=chunk, episode_index=index)
            table = pq.read_table(parquet)
            action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            times = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
            if (action.shape != state.shape or action.shape != (episode["length"], 22)
                    or len(table) < HORIZON or not all(np.isfinite(x).all() for x in (action, state, times))):
                raise ValueError(f"Invalid numeric episode: {task}/{index}")
            if not np.allclose(np.diff(times), 1 / 15, atol=2e-5):
                raise ValueError(f"Timestamp rate mismatch: {task}/{index}")
            if np.any(np.abs(action[:, 19:]) > 1e-5) or np.any(np.ptp(action[:, :8], axis=0)):
                raise ValueError(f"Unexpected non-arm movement command: {task}/{index}")
            left_low = np.minimum(left_low, state[:, :8].min(axis=0))
            left_high = np.maximum(left_high, state[:, :8].max(axis=0))
            phases = np.asarray(table["subtask_index"].to_pylist(), dtype=np.int64)
            cuts = [0] + (np.flatnonzero(np.diff(phases)) + 1).tolist() + [len(table)]
            if cuts[0] != 0 or cuts[-1] != len(table):
                raise ValueError("Subtask boundaries incomplete")
            # The source converter rebases timestamps after joining original segments.
            # The exact raw inter-segment time gap is absent. Keep a single language
            # instruction but conservatively exclude 24-step windows over a join.
            safe = [[start, end - HORIZON + 1] for start, end in zip(cuts[:-1], cuts[1:])
                    if end - start >= HORIZON]
            if not safe:
                raise ValueError(f"No safe 24-step training window: {task}/{index}")
            videos = {}
            for camera in ALL_CAMERAS:
                key = "observation.images.rgb." + camera
                video = source / info["video_path"].format(episode_chunk=chunk,
                    episode_index=index, video_key=key)
                if not video.is_file():
                    raise FileNotFoundError(video)
                decoder = VideoDecoder(str(video), device="cpu", dimension_order="NHWC", num_ffmpeg_threads=1)
                if len(decoder) != len(table) or abs(decoder.metadata.average_fps - 15) > 1e-4:
                    raise ValueError(f"Video alignment mismatch: {task}/{index}/{camera}")
                if camera in CAMERAS:
                    videos[camera] = {"path": str(video), "sha256": digest(video)}
            numeric_hash = hashlib.sha256(action.tobytes() + state.tobytes()).hexdigest()
            video_hash = hashlib.sha256("".join(videos[c]["sha256"] for c in CAMERAS).encode()).hexdigest()
            previous = seen_numeric.get(numeric_hash, seen_video.get(video_hash))
            if previous is not None:
                duplicates.append({"task": task, "source_episode": index, "same_as": previous})
                continue
            identity = {"task": task, "source_episode": index}
            seen_numeric[numeric_hash] = seen_video[video_hash] = identity
            records.append({**identity, "source_index": index, "length": len(table),
                "parquet": str(parquet), "videos": videos, "numeric_sha256": numeric_hash,
                "videos_sha256": video_hash, "safe_starts": safe,
                "former_subtask_boundaries": cuts[1:-1], "original_instruction": episode["tasks"][0]})
        print("AUDITED", task, len(episodes), flush=True)
    return infos, records, duplicates, counts, (left_high - left_low).tolist()


def main():
    if DATA.exists():
        raise FileExistsError(f"Prepared input already exists: {DATA}")
    infos, records, duplicates, counts, left_range = source_records()
    # Left-arm values are audited, but the selected modality never passes them to the model.
    rng = np.random.default_rng(42)
    selected = {"train": [], "validation": []}
    for task in TASKS:
        candidates = [r for r in records if r["task"] == task]
        if len(candidates) < 2:
            raise ValueError(f"Not enough independent recordings: {task}")
        heldout = set(rng.permutation(len(candidates))[:max(1, round(0.1 * len(candidates)))].tolist())
        for index, record in enumerate(candidates):
            selected["validation" if index in heldout else "train"].append(record)
    receipt = {"sources": [int(task) for task in TASKS], "source_episodes": counts,
        "excluded_recordings": [],
        "duplicate_recordings": duplicates, "seed": 42, "validation_fraction": 0.1,
        "split_unit": "whole recording, source-stratified after exact numeric/three-view deduplication",
        "normalization": "training partition only", "action_fps": 15, "action_chunk": HORIZON,
        "unified_task_instruction": INSTRUCTION,
        "language": "one full-task prompt throughout every recording, no subtask conditioning",
        "safe_start_rule": "24-step windows cannot cross former subtask joins because original inter-segment timing is absent",
        "ordered_cameras": list(CAMERAS), "state_dim": 8, "action_dim": 8,
        "left_arm_joint_range": left_range,
        "source_archives": [json.loads((ROOT / "raw" /
            f"Task_000{task}_Place_PaperTowelRoll_On_Holder_KJM_lerobot" / "download_receipt.json").read_text()) for task in TASKS], "splits": {}}
    with tempfile.TemporaryDirectory(prefix=".prepared-", dir=ROOT) as temporary:
        stage = Path(temporary) / "prepared"
        base = infos[TASKS[0]]
        modality_json = {"video": {camera: {"original_key": "observation.images.rgb." + camera}
            for camera in CAMERAS}, "state": {"arm_right": {"start": 8, "end": 16}},
            "action": {"arm_right": {"start": 8, "end": 16}},
            "annotation": {"human.primitive_instruction": {"original_key": "task_index"}}}
        for split, group in selected.items():
            root = stage / split
            meta = root / "meta"
            meta.mkdir(parents=True)
            info = dict(base)
            info["features"] = {key: value for key, value in base["features"].items()
                if not key.startswith("observation.images.rgb.") or key.split(".")[-1] in CAMERAS}
            info["chunks_size"] = 1000
            output_episodes, maps, safe_map, offset = [], [], {}, 0
            for new, record in enumerate(group):
                table = pq.read_table(record["parquet"])
                for key, values in (("index", np.arange(offset, offset + len(table))),
                    ("episode_index", np.full(len(table), new)),
                    ("task_index", np.zeros(len(table), dtype=np.int64)),
                    ("subtask_index", np.zeros(len(table), dtype=np.int64))):
                    field = table.schema.get_field_index(key)
                    if field < 0:
                        raise ValueError(f"Missing Parquet field: {key}")
                    table = table.set_column(field, key, pa.array(values, type=pa.int64()))
                dest = root / info["data_path"].format(episode_chunk=new // 1000, episode_index=new)
                dest.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, dest)
                for camera, video in record["videos"].items():
                    target = root / info["video_path"].format(episode_chunk=new // 1000,
                        episode_index=new, video_key="observation.images.rgb." + camera)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(video["path"], target)
                output_episodes.append({"episode_index": new, "tasks": [INSTRUCTION],
                    "length": len(table), "source_task": record["task"],
                    "source_episode_index": record["source_episode"],
                    "sub_tasks": [{"start": 0, "end": len(table), "text": INSTRUCTION,
                        "subtask_index": 0}]})
                safe_map[str(new)] = record["safe_starts"]
                maps.append({key: value for key, value in record.items()
                    if key not in ("parquet", "videos", "safe_starts")} | {"episode_index": new})
                offset += len(table)
            info.update(total_episodes=len(group), total_frames=offset, total_tasks=1,
                total_videos=len(group) * len(CAMERAS), total_chunks=(len(group) + 999) // 1000,
                splits={"train": f"0:{len(group)}"})
            write(meta / "info.json", info)
            write(meta / "modality.json", modality_json)
            (meta / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in output_episodes))
            (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0,
                "task": INSTRUCTION, "task_name": INSTRUCTION}) + "\n")
            pq.write_table(pa.table({"subtask_index": pa.array([0], type=pa.int64()),
                "subtask": pa.array([INSTRUCTION])}), meta / "subtasks.parquet")
            receipt["splits"][split] = {"episodes": len(group), "frames": offset,
                "source_counts": {task: sum(r["task"] == task for r in group) for task in TASKS},
                "episode_map": maps, "safe_starts": safe_map,
                "safe_windows": sum(end - start for ranges in safe_map.values() for start, end in ranges)}
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.stats import generate_rel_stats, generate_stats
        generate_stats(stage / "train")
        generate_rel_stats(stage / "train", EmbodimentTag.NEW_EMBODIMENT)
        for name in ("stats.json", "relative_stats.json"):
            shutil.copy2(stage / "train/meta" / name, stage / "validation/meta" / name)
        write(stage / "receipt.json", receipt)
        stage.rename(DATA)
    print("PREPARED", {split: (x["episodes"], x["safe_windows"])
        for split, x in receipt["splits"].items()}, flush=True)


if __name__ == "__main__":
    main()
