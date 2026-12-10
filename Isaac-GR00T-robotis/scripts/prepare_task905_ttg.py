"""Copy metadata/Parquet, hardlink videos, and add exact episode-local TTG labels."""

import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "hand_intern/workspaces/task000905/datasets"
DEST = ROOT / "datasets/task905"


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    receipts = []
    for split in ("train", "validation"):
        src, dst = SOURCE / split, DEST / split
        dst.mkdir(parents=True)
        shutil.copytree(src / "meta", dst / "meta")
        shutil.copytree(src / "videos", dst / "videos", copy_function=os.link)
        info = json.loads((dst / "meta/info.json").read_text())
        episodes = [
            json.loads(line) for line in (src / "meta/episodes.jsonl").read_text().splitlines()
        ]
        for ep in episodes:
            relative = info["data_path"].format(
                episode_chunk=ep["episode_index"] // info["chunks_size"],
                episode_index=ep["episode_index"],
            )
            frame = pd.read_parquet(src / relative)
            n = len(frame)
            assert n == ep["length"] and n > 0
            assert frame["episode_index"].nunique() == 1
            assert np.array_equal(frame["frame_index"], np.arange(n))
            frame["time_to_goal"] = np.arange(n - 1, -1, -1, dtype=np.int64)
            target = dst / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(target, index=False)
            reread = pd.read_parquet(target, columns=["time_to_goal"])["time_to_goal"].to_numpy()
            assert np.array_equal(reread, np.arange(n - 1, -1, -1))
            receipts.append(
                {
                    "split": split,
                    "episode": ep["episode_index"],
                    "length": n,
                    "first_ttg": n - 1,
                    "last_ttg": 0,
                }
            )
        info["features"]["time_to_goal"] = {
            "dtype": "int64",
            "shape": [1],
            "names": ["remaining_frames"],
        }
        (dst / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    receipt = {
        "source": str(SOURCE),
        "destination": str(DEST),
        "formula": "N - 1 - frame_index",
        "units": "frames",
        "episodes": receipts,
    }
    (DEST / "ttg_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Validated {len(receipts)} episodes; {sum(ep['length'] for ep in receipts)} frames")


if __name__ == "__main__":
    main()
