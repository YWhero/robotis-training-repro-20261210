"""Inspect the public derivative and extract sparse frames via HTTP seeking."""
import concurrent.futures
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from fetch_public_sample import ROOT, REPO, REV

sample = ROOT / "sample"
quality = json.loads((sample / "meta/quality/right_arm_trajectory_report.json").read_text())
manifest = json.loads((sample / "meta/quality/right_arm_filter_manifest.json").read_text())
mapping = manifest["retained_original_to_filtered_episode_index"]
groups = {}
for row in quality["episodes"]:
    filtered = mapping.get(str(row["episode_index"]))
    if filtered is not None:
        groups.setdefault(row["source_task"], []).append((filtered, row["source_episode"]))
episodes = pq.read_table(sample / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
episodes = {row["episode_index"]: row for row in episodes}
data = pq.read_table(sample / "data/chunk-000/file-000.parquet")
action = np.asarray(data["action"].to_pylist())
state = np.asarray(data["observation.state"].to_pylist())
episode_ids = np.asarray(data["episode_index"])
_, episode_starts = np.unique(episode_ids, return_index=True)
report = {
    "repo": REPO, "revision": REV, "episodes": len(episodes), "frames": len(action),
    "retained_by_task": {k: len(v) for k, v in groups.items()},
    "excluded_by_reason": dict(Counter(reason for row in quality["episodes"] if row["exclude"] for reason in row["exclusion_reasons"])),
    "finite_actions": bool(np.isfinite(action).all()),
    "finite_states": bool(np.isfinite(state).all()),
    "action_shape": list(action.shape),
    "state_shape": list(state.shape),
    "right_gripper_action_range": [float(action[:,15].min()), float(action[:,15].max())],
    "left_arm_max_peak_to_peak": float(np.ptp(state[:,:8], axis=0).max()),
    "starting_right_joint_action_peak_to_peak": np.ptp(action[episode_starts,8:15],axis=0).tolist(),
    "starting_right_joint_state_peak_to_peak": np.ptp(state[episode_starts,8:15],axis=0).tolist(),
    "unique_tasks": pq.read_table(sample / "meta/tasks.parquet").to_pylist(),
    "unique_subtasks": pq.read_table(sample / "meta/subtasks.parquet").to_pylist(),
    "limitation": "Public 406-episode derivative differs from the historical 384-episode training set; sparse visual sample does not establish full position coverage.",
}
selections = []
for task, pairs in sorted(groups.items()):
    pairs.sort()
    for filtered, source_episode in [pairs[0], pairs[len(pairs)//2]]:
        selections.append((task, filtered, source_episode))
frames = ROOT / "frames"
frames.mkdir(exist_ok=True)
requests = []
for task, index, source_episode in selections:
    ep = episodes[index]
    # Two trained views plus the omitted right-head view, at start and midpoint.
    for cam in ["cam_left_head", "cam_right_wrist", "cam_right_head"]:
        key = "videos/observation.images.rgb." + cam
        path = f"videos/observation.images.rgb.{cam}/chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
        for fraction in [0.05, 0.5]:
            timestamp = ep[key+"/from_timestamp"] + (ep[key+"/to_timestamp"]-ep[key+"/from_timestamp"])*fraction
            requests.append({"task":task, "episode":index, "source_episode":source_episode,
                             "camera":cam, "fraction":fraction, "timestamp":timestamp,
                             "video_path":path, "output":str(frames/f"ep{index:03d}_{cam}_{fraction}.jpg")})

def extract(item):
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{item['video_path']}"
    command = ["/usr/bin/ffmpeg", "-hide_banner", "-loglevel", "error", "-rw_timeout", "15000000",
               "-ss", str(item["timestamp"]), "-i", url, "-frames:v", "1", "-threads", "1",
               "-vf", "scale=640:-2", "-y", item["output"]]
    try:
        result = subprocess.run(command, env=env, capture_output=True, timeout=60)
        item["ok"] = result.returncode == 0 and Path(item["output"]).exists()
        if not item["ok"]:
            item["error"] = "ffmpeg could not read the remote sample"
    except subprocess.TimeoutExpired:
        item["ok"] = False
        item["error"] = "remote sample timed out"
    print(f"episode {item['episode']} {item['camera']} {item['fraction']}: {item['ok']}", flush=True)
    return item

if __name__ == "__main__":
    print(json.dumps(report, indent=2), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        report["video_samples"] = list(pool.map(extract, requests))
    for cam in ["cam_left_head", "cam_right_wrist", "cam_right_head"]:
        items = [r for r in report["video_samples"] if r["camera"] == cam and r["ok"]]
        sheet = Image.new("RGB", (1280, 395*((len(items)+1)//2)), "white")
        for i, item in enumerate(items):
            img = Image.open(item["output"])
            img.thumbnail((640,360))
            x, y = (i%2)*640, (i//2)*395
            sheet.paste(img, (x,y+25))
            ImageDraw.Draw(sheet).text((x+5,y+4), f"{item['task'][5:11]} ep{item['episode']} source{item['source_episode']} phase{item['fraction']}", fill="black")
        if items:
            sheet.save(ROOT/f"contact_{cam}.jpg")
    (ROOT/"data_inspection.json").write_text(json.dumps(report,indent=2)+"\n")
