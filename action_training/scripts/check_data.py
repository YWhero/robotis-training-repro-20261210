"""Check synchronized, already split LeRobot v2.1 episodes. Never edit the input."""

from pathlib import Path
import json
import sys
import cv2
import numpy as np
import pyarrow.parquet as pq

CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist")
JOINTS = ("left_arm", "right_arm", "left_hand", "right_hand")


def check(split):
    def meta(name):
        return (split / "meta" / name).read_text()

    info = json.loads(meta("info.json"))
    mod = json.loads(meta("modality.json"))
    episodes = [json.loads(line) for line in meta("episodes.jsonl").splitlines()]
    tasks = {}
    for entry in map(json.loads, meta("tasks.jsonl").splitlines()):
        idx, text = entry["task_index"], entry["task"]
        if (
            type(idx) is not int
            or idx in tasks
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError(
                f"{split}: invalid instruction or duplicate task_index {idx}"
            )
        tasks[idx] = text
    if not episodes:
        raise ValueError(f"{split}: no episodes")
    if not json.loads(meta("stats.json")):
        raise ValueError(f"{split}: missing normalization statistics")
    if info["fps"] != 30 or len(episodes) != info["total_episodes"]:
        raise ValueError(f"{split}: check the 30 Hz time base and episode count")
    if mod["annotation"]["human.task_description"]["original_key"] != "task_index":
        raise ValueError("Expected task_index for annotation.human.task_description")
    for group in ("action", "state"):
        indices = []
        for name, width in zip(JOINTS, (7, 7, 20, 20)):
            item = mod[group][name]
            if item["end"] - item["start"] != width:
                raise ValueError(f"{group}.{name}: incorrect channel width")
            indices.extend(range(item["start"], item["end"]))
        if sorted(indices) != list(range(54)):
            raise ValueError(f"{group}: overlapping or missing joint channels")
    seen, files = set(), set()
    for ep in episodes:
        i, n = ep["episode_index"], ep["length"]
        fmt = dict(episode_index=i, episode_chunk=i // info.get("chunks_size", 1000))
        path = split / info["data_path"].format(**fmt)
        if n < 1 or path.resolve() in files:
            raise ValueError(f"Duplicate or empty episode: {path}")
        files.add(path.resolve())
        table = pq.read_table(path)
        if len(table) != n or table["time_to_goal"].to_pylist() != list(
            range(n - 1, -1, -1)
        ):
            raise ValueError(f"{path}: invalid TTG countdown")
        indices = set(table["task_index"].to_pylist())
        if not indices.issubset(tasks):
            raise ValueError(f"{path}: unknown task_index {indices - tasks.keys()}")
        prompts = {tasks[j] for j in indices}
        if len(prompts) != 1:
            raise ValueError(f"{path}: expected one instruction per episode")
        seen.update(prompts)
        for group, names in (
            ("state", JOINTS + ("tactile_left", "tactile_right")),
            ("action", JOINTS),
        ):
            for name in names:
                item = mod[group][name]
                x = np.asarray(table[item["original_key"]].to_pylist())[
                    :, item["start"] : item["end"]
                ]
                expected = (
                    45 if name.startswith("tactile") else item["end"] - item["start"]
                )
                if x.shape != (n, expected) or not np.isfinite(x).all():
                    raise ValueError(f"{path}: invalid {group}.{name}")
        videos = set()
        for camera in CAMERAS:
            key = mod["video"][camera]["original_key"]
            video = split / info["video_path"].format(video_key=key, **fmt)
            videos.add(video.resolve())
            cap = cv2.VideoCapture(str(video))
            try:
                if (
                    not cap.isOpened()
                    or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != n
                    or abs(cap.get(cv2.CAP_PROP_FPS) - info["fps"]) > 0.05
                ):
                    raise ValueError(
                        f"{video}: synchronize video with the action time base first"
                    )
            finally:
                cap.release()
        if len(videos) != 3:
            raise ValueError(f"{path}: expected three distinct video streams")
    print(split.name, len(files), "episodes,", len(seen), "instructions")
    return files


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if check(root / "train") & check(root / "validation"):
        raise ValueError("An episode file appears in both splits")
