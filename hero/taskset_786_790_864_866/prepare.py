"""Make one LeRobot v2.1 train/validation input with raw-gap-safe starts."""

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

import modality  # Registers NEW_EMBODIMENT before relative-stats generation.

HERO = Path(__file__).resolve().parents[1]
CODE = Path(__file__).resolve().parent
ROOT = HERO / "data/taskset_786_790_864_866"
OUT = ROOT / "prepared"
TASKS = ("786", "790", "864", "866")
CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist", "cam_right_head")
EXCLUDE_BAD_TIMING = {"786": {25}, "790": {50, 74, 75}, "864": set(), "866": set()}
HORIZON = 24


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def spans_and_safe_ranges(table, vocabulary, raw):
    indices = np.asarray(table["subtask_index"], dtype=np.int64)
    boundaries = [0] + (np.flatnonzero(np.diff(indices)) + 1).tolist() + [len(indices)]
    spans = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        index = int(indices[start])
        spans.append(dict(start=start, end=end, text=vocabulary[index], subtask_index=index))
    if len(spans) != 3 or len(raw["subtasks"]) != 3 or [x["text"] for x in spans] != raw["subtasks"]:
        raise ValueError("Converted subtask spans disagree with original recording")
    # Every original segment is also a language-labeled subtask. Keep all 24
    # action targets within one segment, even if its recording gap is short.
    unsafe = [span["end"] for span in spans[:-1]]
    large_gaps = []
    for segment in range(2):
        gap = max(raw["views"][camera][segment].get("next_segment_gap_s", 0)
                  for camera in CAMERAS[:3])
        if gap > .2:
            large_gaps.append(spans[segment]["end"])
    cuts = [0] + unsafe + [len(indices)]
    safe = [[start, end - HORIZON + 1] for start, end in zip(cuts[:-1], cuts[1:])
            if end - start >= HORIZON]
    if not safe:
        raise ValueError("No 24-step window fits within any original subtask")
    return spans, safe, unsafe, large_gaps


def inspect_sources():
    audit = json.loads((CODE / "raw_audit.json").read_text())
    raw_by_id = {(r["source_task"], r["source_episode"]): r for r in audit["episodes"]}
    records, duplicate, seen_numeric, seen_video = [], [], {}, {}
    infos, vocabularies = {}, {}
    expected_features = None
    left_min, left_max = np.full(8, np.inf), np.full(8, -np.inf)
    for task in TASKS:
        source = ROOT / "converted" / task
        info = json.loads((source / "meta/info.json").read_text())
        if (info["codebase_version"], info["fps"], info["robot_type"]) != ("v2.1", 15, "ffw_sg2_rev1"):
            raise ValueError(f"Unexpected source schema for {task}")
        features = {key: info["features"][key] for key in ("action", "observation.state")}
        if expected_features is None:
            expected_features = features
        if features != expected_features:
            raise ValueError(f"Joint order/size differs for {task}")
        if features["action"]["names"][8:16] != [f"arm_r_joint{i}" for i in range(1, 8)] + ["gripper_r_joint1"]:
            raise ValueError("Right-arm action names differ from the previous GR00T contract")
        infos[task] = info
        source_paths = [Path(x) for x in json.loads((CODE / f"{task}_source_map.json").read_text())]
        episodes = rows(source / "meta/episodes.jsonl")
        if len(episodes) != len(source_paths) or len(episodes) != info["total_episodes"]:
            raise ValueError(f"Conversion episode count/order mismatch for {task}")
        vocabulary = {int(x["subtask_index"]): x["subtask"]
                      for x in pq.read_table(source / "meta/subtasks.parquet").to_pylist()}
        if vocabularies and vocabulary != next(iter(vocabularies.values())):
            raise ValueError("Subtask index/text mapping differs across source datasets")
        vocabularies[task] = vocabulary
        for episode in episodes:
            index = episode["episode_index"]
            original = int(source_paths[index].name)
            if original in EXCLUDE_BAD_TIMING[task]:
                continue
            raw = raw_by_id[(task, original)]
            data = source / info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
            table = pq.read_table(data)
            action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            times = np.asarray(table["timestamp"], dtype=np.float64)
            if action.shape != state.shape or action.shape != (episode["length"], 22) or len(action) < HORIZON:
                raise ValueError(f"Invalid action/state shape: {task}/{index}")
            if not all(np.isfinite(x).all() for x in (action, state, times)):
                raise ValueError(f"Nonfinite action/state/timestamp: {task}/{index}")
            if not np.allclose(np.diff(times), 1 / 15, atol=2e-5):
                raise ValueError(f"Converted FPS differs from 15: {task}/{index}")
            left_min = np.minimum(left_min, state[:, :8].min(axis=0))
            left_max = np.maximum(left_max, state[:, :8].max(axis=0))
            spans, safe, unsafe, large_gaps = spans_and_safe_ranges(table, vocabulary, raw)
            videos = {}
            for camera in CAMERAS:
                video = source / info["video_path"].format(episode_chunk=index // info["chunks_size"],
                    episode_index=index, video_key="observation.images.rgb." + camera)
                if not video.is_file():
                    raise FileNotFoundError(video)
                decoder = VideoDecoder(str(video), device="cpu", dimension_order="NHWC", num_ffmpeg_threads=1)
                if len(decoder) != len(table) or abs(decoder.metadata.average_fps - 15) > 1e-4:
                    raise ValueError(f"Video/Parquet frame mismatch: {task}/{index}/{camera}")
                videos[camera] = dict(path=str(video), sha256=sha256(video))
            numeric_hash = hashlib.sha256(action.tobytes() + state.tobytes()).hexdigest()
            video_hash = hashlib.sha256("".join(videos[x]["sha256"] for x in CAMERAS).encode()).hexdigest()
            previous = seen_numeric.get(numeric_hash, seen_video.get(video_hash))
            if previous is not None:
                duplicate.append(dict(task=task, source_episode=original, same_as=previous))
                continue
            identity = dict(task=task, source_episode=original)
            seen_numeric[numeric_hash] = identity
            seen_video[video_hash] = identity
            records.append(dict(**identity, source_index=index, length=len(table), parquet=str(data),
                                videos=videos, numeric_sha256=numeric_hash, videos_sha256=video_hash,
                                spans=spans, safe_starts=safe, unsafe_boundaries=unsafe,
                                original_gaps_over_0p2s=large_gaps,
                                task_instruction=raw["task_instruction"]))
        print(f"SOURCE_AUDIT {task}: {len(episodes)} converted", flush=True)
    return records, duplicate, infos, vocabularies, (left_max - left_min).tolist()


def compose():
    if OUT.exists():
        raise FileExistsError(f"Training input already exists: {OUT}")
    records, duplicate, infos, vocabularies, left_range = inspect_sources()
    if max(left_range[:7]) > .001:
        raise ValueError(f"Left arm not fixed across data; review right-only state contract: {left_range}")
    rng = np.random.default_rng(42)
    selected = {"train": [], "validation": []}
    for task in TASKS:
        candidates = [r for r in records if r["task"] == task]
        hold = set(rng.permutation(len(candidates))[:max(1, round(.1 * len(candidates)))].tolist())
        for i, record in enumerate(candidates):
            selected["validation" if i in hold else "train"].append(record)
    receipt = dict(sources=[int(t) for t in TASKS], excluded_missing={"864": [30], "866": [67]},
        excluded_bad_timing={k: sorted(v) for k, v in EXCLUDE_BAD_TIMING.items() if v},
        duplicate_recordings=duplicate, seed=42,
        split_unit="whole original MCAP recording, source-stratified, exact duplicate removal before split",
        normalization="train partition only", action_fps=15, action_chunk=HORIZON,
        language="original three subtask texts", state_dim=8, action_dim=8,
        left_arm_joint_range=left_range,
        unsafe_gap_threshold_seconds=.2,
        safe_start_rule="24 actions must fit within one original subtask segment; all boundaries excluded including gaps >0.2s; sharded sampler enforces safe_starts",
        source_archives=[json.loads((ROOT / "raw_download" / f"{task}_extraction_receipt.json").read_text())
                         for task in TASKS], splits={})
    with tempfile.TemporaryDirectory(prefix=".prepared-", dir=ROOT) as temp:
        stage = Path(temp) / "prepared"
        base = infos[TASKS[0]]
        modality = json.loads((HERO / "groot_workspace/modality_3cam_right_arm_only.json").read_text())
        modality["state"] = {"arm_right": modality["state"]["arm_right"]}
        modality["annotation"] = {"human.subtask_instruction": {"original_key": "subtask_index"}}
        task_text = "Insert the paper towel roll onto the holder spindle in one smooth attempt, release it, wait until it settles, and retreat the right arm safely."
        for split, group in selected.items():
            root = stage / split
            meta = root / "meta"
            meta.mkdir(parents=True)
            info = dict(base)
            info["chunks_size"] = 1000
            output_episodes, mappings, offset, safe_by_episode = [], [], 0, {}
            for new, record in enumerate(group):
                table = pq.read_table(record["parquet"])
                for key, values in (("index", np.arange(offset, offset + len(table))),
                                    ("episode_index", np.full(len(table), new)),
                                    ("task_index", np.zeros(len(table), dtype=np.int64))):
                    table = table.set_column(table.schema.get_field_index(key), key,
                                             pa.array(values, type=pa.int64()))
                data = root / info["data_path"].format(episode_chunk=0, episode_index=new)
                data.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, data)
                for camera, video in record["videos"].items():
                    path = root / info["video_path"].format(episode_chunk=0, episode_index=new,
                        video_key="observation.images.rgb." + camera)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    os.link(video["path"], path)
                output_episodes.append(dict(episode_index=new, tasks=[task_text], length=len(table),
                    source_task=record["task"], source_episode_index=record["source_episode"],
                    sub_tasks=record["spans"]))
                safe_by_episode[str(new)] = record["safe_starts"]
                mappings.append({key: value for key, value in record.items()
                                 if key not in ("parquet", "videos", "spans", "safe_starts")}
                                | {"episode_index": new})
                offset += len(table)
            info.update(total_episodes=len(group), total_frames=offset, total_tasks=1,
                        total_videos=len(group) * len(CAMERAS), total_chunks=1,
                        splits={"train": f"0:{len(group)}"})
            write(meta / "info.json", info)
            write(meta / "modality.json", modality)
            (meta / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in output_episodes))
            (meta / "tasks.jsonl").write_text(json.dumps(dict(task_index=0, task=task_text)) + "\n")
            shutil.copy2(ROOT / "converted" / TASKS[0] / "meta/subtasks.parquet", meta / "subtasks.parquet")
            receipt["splits"][split] = dict(episodes=len(group), frames=offset, episode_map=mappings,
                source_counts={task: sum(r["task"] == task for r in group) for task in TASKS},
                safe_starts=safe_by_episode,
                safe_windows=sum(end - start for ranges in safe_by_episode.values() for start, end in ranges))
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.stats import generate_rel_stats, generate_stats
        generate_stats(stage / "train")
        generate_rel_stats(stage / "train", EmbodimentTag.NEW_EMBODIMENT)
        for name in ("stats.json", "relative_stats.json"):
            shutil.copy2(stage / "train/meta" / name, stage / "validation/meta" / name)
        write(stage / "receipt.json", receipt)
        stage.rename(OUT)
    print(json.dumps({split: {key: value for key, value in details.items()
                               if key not in ("episode_map", "safe_starts")}
                      for split, details in receipt["splits"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    compose()
