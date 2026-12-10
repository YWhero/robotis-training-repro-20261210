"""Inspect original camera timestamps and episode metadata before conversion."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERO = Path(__file__).resolve().parents[1]
RAW = HERO / "data/taskset_895_896_907_912/raw"
CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist", "cam_right_head")
TASKS = ("895", "896", "907", "912")


def audit():
    result = {"tasks": {}, "episodes": [], "errors": []}
    for task in TASKS:
        root = RAW / task
        episodes = sorted((p for p in root.iterdir() if p.is_dir() and (p / "episode_info.json").exists()),
                          key=lambda p: int(p.name))
        vocabulary = Counter()
        task_records = []
        for episode in episodes:
            info = json.loads((episode / "episode_info.json").read_text())
            segments = info.get("segments", [])
            expected = [f"{episode.name}_{i}" for i in range(len(segments))]
            found = sorted(p.name for p in (episode / "videos").iterdir() if p.is_dir())
            if sorted(expected) != found:
                result["errors"].append([task, episode.name, "segment_folders", expected, found])
            views = {}
            for camera in CAMERAS:
                camera_segments = []
                for segment in expected:
                    path = episode / "videos" / segment / f"{camera}_timestamps.parquet"
                    video = episode / "videos" / segment / f"{camera}.mp4"
                    if not path.is_file() or not video.is_file():
                        result["errors"].append([task, episode.name, segment, camera, "missing"])
                        continue
                    t = np.asarray(pq.read_table(path, columns=["header_stamp_ns"])["header_stamp_ns"],
                                   dtype=np.int64) / 1e9
                    if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
                        result["errors"].append([task, episode.name, segment, camera, "invalid_timestamps"])
                        continue
                    camera_segments.append({"segment": segment, "frames": len(t), "first_s": float(t[0]),
                                            "last_s": float(t[-1]),
                                            "max_frame_gap_s": float(np.diff(t).max()) if len(t) > 1 else 0})
                for left, right in zip(camera_segments[:-1], camera_segments[1:]):
                    left["next_segment_gap_s"] = right["first_s"] - left["last_s"]
                views[camera] = camera_segments
            for segment in segments:
                vocabulary[segment["sub_task_instruction"]] += 1
            task_records.append({"source_task": task, "source_episode": int(episode.name),
                                 "timestamp": info.get("timestamp"), "robot_type": info.get("robot_type"),
                                 "device_serial": info.get("device_serial"),
                                 "task_instruction": info.get("task_instruction"),
                                 "subtasks": [s["sub_task_instruction"] for s in segments],
                                 "views": views})
        result["episodes"].extend(task_records)
        all_gaps = [s.get("next_segment_gap_s", 0) for r in task_records
                    for view in r["views"].values() for s in view]
        frame_gaps = [s["max_frame_gap_s"] for r in task_records
                      for view in r["views"].values() for s in view]
        result["tasks"][task] = {"episodes": len(episodes), "vocabulary": dict(vocabulary),
                                  "max_inter_segment_gap_s": max(all_gaps, default=0),
                                  "inter_segment_gaps_over_0p2s": sum(x > .2 for x in all_gaps),
                                  "max_intra_segment_frame_gap_s": max(frame_gaps, default=0),
                                  "segments": Counter(len(r["subtasks"]) for r in task_records)}
        print(task, result["tasks"][task], flush=True)
    result["tasks"] = {task: {**details, "segments": dict(details["segments"])}
                       for task, details in result["tasks"].items()}
    output = Path(__file__).with_name("raw_audit.json")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("RAW_AUDIT", len(result["episodes"]), "errors", len(result["errors"]), flush=True)
    if result["errors"]:
        raise ValueError("Raw source problems found; review raw_audit.json")


if __name__ == "__main__":
    audit()
