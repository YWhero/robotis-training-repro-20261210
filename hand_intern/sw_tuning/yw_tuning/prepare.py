"""Build small frame-aligned target sidecars from pinned, individual SAM objects."""

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

WORK = Path(__file__).resolve().parent
SCAN = WORK.parent
REPO = WORK.parents[2] / "Isaac-GR00T-robotis"
BASELINE = REPO / "outputs/visionkl_ttg_20261125"
DATA = REPO / "outputs/masked_sequence_20261120/data"
SIDE = WORK / "prepared"
CAMERA = "observation.images.rgb.cam_left_head"
MASK_HW = (36, 64)


def load(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory():
    rows = load(DATA / "mask_records.json")
    sources = {}
    receipt = SCAN / "data/task905_943/input_receipt.json"
    for dataset in load(receipt)["datasets"]:
        task = int(Path(dataset["input"]).name.split("_")[1])
        sources[task] = {entry["episode_index"]: entry for entry in dataset["masks"]}
    for split in ("train", "validation"):
        root = DATA / split
        meta = lines(root / "meta/episodes.jsonl")
        info = load(root / "meta/info.json")
        rows_for_split = sorted(
            (row for row in rows if row["split"] == split),
            key=lambda row: (row["task"], row["episode"]),
        )
        for merged, (row, ep) in enumerate(zip(rows_for_split, meta, strict=True)):
            job = sources[row["task"]][row["episode"]]
            union = Path(job["source_mask"])
            video = root / info["video_path"].format(
                episode_chunk=merged // info["chunks_size"],
                episode_index=merged,
                video_key=CAMERA,
            )
            if (
                not video.samefile(row["video"])
                or not union.samefile(row["mask"])
                or not (
                    ep["episode_index"] == merged and ep["length"] == row["frames"] == job["frames"]
                )
            ):
                raise ValueError(f"Mask/video mapping mismatch: {split}/{merged}")
            annotation = union.with_name("annotations.json")
            labels = load(annotation)
            pad = [
                str(obj["id"]) for obj in labels["objects"] if obj["name"] == "target_pad_package"
            ]
            if len(pad) != 1 or labels["frames"] != ep["length"]:
                raise ValueError(f"Ambiguous target or frame count: {annotation}")
            yield {
                "task": row["task"],
                "source_episode": row["episode"],
                "merged_episode": merged,
                "split": split,
                "frames": ep["length"],
                "fps": info["fps"],
                "video": str(video),
                "archive": str(union.with_name("object_masks.npz")),
                "job": job["job_id"],
                "target_id": pad[0],
                "annotation": str(annotation),
            }


def build(row, destination):
    archive_path = Path(row["archive"])
    seen = 0
    count = row["frames"]
    age = np.ones(count, dtype=np.float32)
    target = np.empty((count, *MASK_HW), dtype=np.uint8)
    last = None
    with ZipFile(archive_path) as archive, archive.open(row["target_id"] + ".npy") as stream:
        version = np.lib.format.read_magic(stream)
        if version != (1, 0):
            raise ValueError(f"Unsupported NPY format in {archive_path}: {version}")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if len(shape) != 3 or shape[0] != count or fortran or dtype.kind not in "bu":
            raise ValueError(f"Unexpected array in {archive_path}: {shape}, {dtype}, {fortran}")
        height, width = shape[1:]
        size = height * width * dtype.itemsize
        for frame in range(count):
            raw = np.frombuffer(stream.read(size), dtype=dtype).reshape(height, width)
            coverage = cv2.resize(
                (raw != 0).astype(np.float32), MASK_HW[::-1], interpolation=cv2.INTER_AREA
            )
            target[frame] = np.rint(255 * coverage).astype(np.uint8)
            if target[frame].any():
                seen += 1
                last = frame
            if last is not None:
                age[frame] = min((frame - last) / 120, 1)
        if stream.read(1):
            raise ValueError(f"Trailing data in {archive_path}")
    name = f"{row['split']}/{row['merged_episode']:06d}.npz"
    np.savez_compressed(destination / name, mask=target, age=age)
    return {
        **row,
        "file": name,
        "archive_sha256": sha256(archive_path),
        "height": height,
        "width": width,
        "annotation_sha256": sha256(Path(row["annotation"])),
        "nonempty_frames": seen,
    }


@lru_cache(maxsize=1)
def sidecar_index():
    rows = load(SIDE / "manifest.json")["episodes"]
    return {(row["split"], row["merged_episode"]): row for row in rows}


@lru_cache(maxsize=48)
def load_episode(split, episode):
    row = sidecar_index()[split, episode]
    with np.load(SIDE / row["file"], allow_pickle=False) as data:
        return data["mask"], data["age"], row["task"]


def condition_at(split, episode, frame):
    mask, age, task = load_episode(split, episode)
    raster = mask[frame]
    return {
        "yw_mask": raster.astype(np.float32) / 255,
        "yw_status": np.array([raster.any(), age[frame], task == 905], dtype=np.float32),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if (SIDE / "manifest.json").exists():
        manifest = load(SIDE / "manifest.json")
        for record in manifest["episodes"]:
            if not (SIDE / record["file"]).exists():
                raise FileNotFoundError(record["file"])
        print(f"Using {len(manifest['episodes'])} prepared episodes: {SIDE}")
        return
    if SIDE.exists():
        raise FileExistsError(SIDE)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix=".target-build-", dir=WORK) as staging:
        dest = Path(staging) / "prepared"
        for split in ("train", "validation"):
            (dest / split).mkdir(parents=True)
        inputs = list(inventory())
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            episodes = []
            for row in executor.map(lambda item: build(item, dest), inputs):
                episodes.append(row)
                if len(episodes) % 20 == 0:
                    print(f"{len(episodes)}/{len(inputs)} episodes", flush=True)
        manifest = {"camera": CAMERA, "mask_hw": MASK_HW, "episodes": episodes}
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dest.rename(SIDE)
    print(f"Prepared {len(episodes)} episodes and {sum(row['frames'] for row in episodes)} frames")


if __name__ == "__main__":
    main()
