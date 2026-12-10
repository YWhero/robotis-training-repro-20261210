"""Compose the existing 905 split and converted 943 episodes for TTG training."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONVERTER = ROOT / "hand_intern/workspaces/task000905/scripts/convert.py"
spec = importlib.util.spec_from_file_location("task905_converter", CONVERTER)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

OLD = ROOT / "hand_intern/workspaces/task000905/datasets"
NEW = ROOT / "hand_intern/data/lerobot/Task_000943_SH5_head_tactile_lerobot_v21"
DEST = ROOT / "Isaac-GR00T-ttg/datasets/task905_943"


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    count = json.loads((NEW / "meta/info.json").read_text())["total_episodes"]
    assert count > 1
    val = set(np.random.default_rng(943).choice(count, max(1, round(count * 0.1)), replace=False).tolist())
    selection = {"task943_validation_ids": sorted(val), "task943_revision": "0d44ef20e8d1521a0c965f74c6118c4c75725cf4"}
    for split in ("train", "validation"):
        out = DEST / split
        out.mkdir(parents=True)
        sources = [(OLD / split, list(range(json.loads((OLD / split / "meta/info.json").read_text())["total_episodes"]))) ,
                   (NEW, [i for i in range(count) if (i in val) == (split == "validation")])]
        records = []
        for source, ids in sources:
            for old_id in ids:
                new_id = len(records)
                source_id = old_id
                receipt_root = source
                if source == OLD / split:
                    source_id = json.loads((source / "selection.json").read_text())["original_episode_ids"][old_id]
                    receipt_root = ROOT / "hand_intern/data/lerobot/Task_000905_SH5_head_tactile_lerobot_v21"
                source_record = json.loads((receipt_root / f"_conversion/episode_{source_id:06d}.json").read_text())
                source_record["episode_index"] = new_id
                src = source / f"data/chunk-{old_id // 1000:03d}/episode_{old_id:06d}.parquet"
                dst = out / f"data/chunk-{new_id // 1000:03d}/episode_{new_id:06d}.parquet"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                key = "observation.images.rgb.cam_left_head"
                src_video = source / f"videos/chunk-{old_id // 1000:03d}/{key}/episode_{old_id:06d}.mp4"
                dst_video = out / f"videos/chunk-{new_id // 1000:03d}/{key}/episode_{new_id:06d}.mp4"
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                os.link(src_video, dst_video)
                records.append(source_record)
        core.finalize(out, records, 30, NEW)
        info_file = out / "meta/info.json"
        info = json.loads(info_file.read_text())
        for record in records:
            ep, n = record["episode_index"], record["length"]
            parquet = out / info["data_path"].format(episode_chunk=ep // 1000, episode_index=ep)
            frame = pd.read_parquet(parquet)
            frame["time_to_goal"] = np.arange(n - 1, -1, -1, dtype=np.int64)
            frame.to_parquet(parquet, index=False)
        info["features"]["time_to_goal"] = {"dtype": "int64", "shape": [1], "names": ["remaining_frames"]}
        info_file.write_text(json.dumps(info, indent=2) + "\n")
        selection[split] = {"episodes": len(records), "frames": info["total_frames"]}
        print(split, selection[split], flush=True)
    (DEST / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


if __name__ == "__main__":
    main()
