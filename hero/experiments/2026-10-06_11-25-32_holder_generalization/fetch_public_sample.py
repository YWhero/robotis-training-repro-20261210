"""Fetch a bounded, pinned public data sample; never download model weights."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
REPO = "HYHero/Task_000726_000729_Place_PaperTowelRoll_On_Holder_lerobot_v3_right_arm_filtered"
REV = "c321431eb3c2f397ea0db4284cfa81e97318627e"
FILES = [
    "meta/info.json", "meta/episodes/chunk-000/file-000.parquet",
    "meta/tasks.parquet", "meta/subtasks.parquet",
    "meta/quality/right_arm_filter_manifest.json",
    "meta/quality/right_arm_trajectory_report.json",
    "data/chunk-000/file-000.parquet",
]

def fetch(name):
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}"
    limit = 32 * 1024 * 1024
    with urllib.request.urlopen(url, timeout=45) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"File exceeds sample limit: {name}")
    dest = ROOT / "sample" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        receipts = list(pool.map(fetch, FILES))
    report = {"repo": REPO, "revision": REV, "files": receipts,
              "limitation": "406-episode public v3 derivative; historical training used 384 episodes. Not an exact training-data reproduction."}
    (ROOT / "sample_receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
