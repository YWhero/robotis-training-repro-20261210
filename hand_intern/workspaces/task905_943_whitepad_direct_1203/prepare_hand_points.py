"""Replay the recorded camera/joint arrival cutoff for the existing action split."""

import argparse
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
import numpy as np
import pyarrow.parquet as pq
import yaml


ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = Path(__file__).resolve().parent
DATA = WORKSPACE / "inputs/data"
sys.path.insert(0, str(ROOT / "experiments/2026-12-03_15-14-52_whitepad_hand_fk_projection"))
from check_projection import fk_at, stamp_ns


def project_episode(job):
    split, target, task, source, episode, n = job
    side = "r" if task == 905 else "l"
    palm_side = "right" if task == 905 else "left"
    conversion = source / "_conversion" / f"episode_{episode:06d}"
    raw = Path(json.loads(conversion.with_suffix(".json").read_text())["source"])
    mapping = pq.read_table(f"{conversion}_alignment.parquet")
    rgb_ns = mapping["cam_left_head_source_ns"].to_numpy()
    frame_ids = mapping["cam_left_head_source_frame"].to_numpy()
    (timestamp_file,) = raw.glob("videos/*/cam_left_head_timestamps.parquet")
    stamps = pq.read_table(timestamp_file)
    capture_ns = stamps["header_stamp_ns"].to_numpy()[frame_ids]
    arrival_ns = stamps["recv_ns"].to_numpy()[frame_ids]
    if (
        len(rgb_ns) != n
        or not np.array_equal(capture_ns, rgb_ns)
        or np.any(arrival_ns < capture_ns)
    ):
        raise ValueError(f"Invalid RGB timestamp mapping for {raw}")

    names = [f"arm_{side}_joint{i}" for i in range(1, 8)] + ["head_joint1", "head_joint2"]
    samples = {}
    for path in sorted(raw.glob("*.mcap")):
        with path.open("rb") as stream:
            reader = make_reader(stream, decoder_factories=[DecoderFactory()])
            for _, _, packet, msg in reader.iter_decoded_messages(topics=["/joint_states"]):
                values = dict(zip(msg.name, msg.position, strict=True))
                if any(name not in values for name in names):
                    continue
                q = np.array([values[name] for name in names])
                timestamp = stamp_ns(msg.header.stamp)
                if timestamp > 0 and np.isfinite(q).all():
                    previous = samples.get(timestamp)
                    if previous is None or packet.log_time < previous[0]:
                        samples[timestamp] = (packet.log_time, q)
    if not samples:
        raise ValueError(f"No complete state for {raw}")
    times = sorted(samples)
    joints = np.zeros((n, len(names)))
    aligned = np.zeros(n, dtype=bool)
    for idx, (capture, arrival) in enumerate(zip(capture_ns, arrival_ns, strict=True)):
        right = bisect_left(times, capture)
        left = right if right < len(times) and times[right] == capture else right - 1
        while left >= 0 and samples[times[left]][0] > arrival:
            left -= 1
        while right < len(times) and samples[times[right]][0] > arrival:
            right += 1
        if left < 0 or right == len(times):
            continue
        width = times[right] - times[left]
        if width > 30_000_000:
            continue
        a, b = samples[times[left]][1], samples[times[right]][1]
        fraction = (capture - times[left]) / width if width else 0
        joints[idx] = a + fraction * (b - a)
        aligned[idx] = True

    calibration = yaml.safe_load((raw / "camera_info/cam_left_head.yaml").read_text())
    camera_meta = yaml.safe_load((raw / "camera_info/camera_metadata.yaml").read_text())
    if (
        calibration["header"]["frame_id"] != "zed_left_camera_optical_frame"
        or any(calibration["d"])
        or camera_meta["cameras"]["cam_left_head"]["rotation_deg"] != 0
    ):
        raise ValueError(f"Unexpected left head camera geometry for {raw}")
    projection = np.array(calibration["p"]).reshape(3, 4)
    tree = ET.parse(raw / "robot.urdf")
    links = {joint.find("child").get("link"): joint for joint in tree.findall("joint")}
    pose, _ = fk_at(links, dict(zip(names, joints.T, strict=True)), n)
    palm = (pose(f"hx5_d20_{palm_side}_base") @ [0, 0, 0.06, 1])[:, :3]
    camera = pose("zedm_left_camera_optical_frame")
    camera_point = np.einsum(
        "nij,nj->ni", camera[:, :3, :3].transpose(0, 2, 1), palm - camera[:, :3, 3]
    )
    homogeneous = camera_point @ projection[:, :3].T + projection[:, 3]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        uv = homogeneous[:, :2] / homogeneous[:, 2:]
        # Pixel centers and image edges match the attention grid's [-1, 1] convention.
        xy = (2 * (uv + 0.5) / [calibration["width"], calibration["height"]] - 1).astype(np.float32)
    valid = aligned & (camera_point[:, 2] > 0) & np.isfinite(xy).all(axis=1)
    result = np.zeros((n, 3), dtype=np.float32)
    result[valid, :2] = xy[valid]
    result[:, 2] = valid
    outside_px = np.linalg.norm(np.maximum(np.abs(xy[valid]) - 1, 0), axis=1) * 128
    metrics = dict(
        split=split,
        episode=target,
        task=task,
        source_episode=episode,
        frames=n,
        aligned=int(aligned.sum()),
        valid=int(valid.sum()),
        in_frame=int((outside_px == 0).sum()),
        within_16px=int((outside_px < 16).sum()),
        raw=str(raw),
    )
    return split, target, result, metrics


def jobs_for_split():
    sources = json.loads(
        (ROOT / "hand_intern/sw_tuning/data/task905_943/input_receipt.json").read_text()
    )["datasets"]
    selection = json.loads((DATA / "receipt.json").read_text())
    video = "videos/chunk-000/observation.images.rgb.cam_left_head"
    for split in ("train", "validation"):
        ids905 = json.loads(
            (
                ROOT / f"hand_intern/workspaces/task000905/datasets/{split}/selection.json"
            ).read_text()
        )["original_episode_ids"]
        ids943 = [
            row["episode_index"]
            for row in sources[1]["masks"]
            if (row["episode_index"] in selection["task943_validation_ids"])
            == (split == "validation")
        ]
        ordered = [(905, 0, ep) for ep in ids905] + [(943, 1, ep) for ep in sorted(ids943)]
        rows = map(json.loads, (DATA / split / "meta/episodes.jsonl").read_text().splitlines())
        for row, (task, source_idx, episode) in zip(rows, ordered, strict=True):
            source = Path(sources[source_idx]["source"])
            target = row["episode_index"]
            actual = DATA / split / video / f"episode_{target:06d}.mp4"
            expected = source / video / f"episode_{episode:06d}.mp4"
            if not actual.samefile(expected):
                raise ValueError(f"Unexpected source video for {actual}")
            yield split, target, task, source, episode, row["length"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    jobs = list(jobs_for_split())
    records = []
    points = {"train": {}, "validation": {}}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for split, target, result, metrics in pool.map(project_episode, jobs):
            records.append(metrics)
            points[split][f"episode_{target:06d}"] = result
            if len(records) % 10 == 0:
                print(f"Projected {len(records)}/{len(jobs)} episodes", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    for split, arrays in points.items():
        assert len(arrays) == {"train": 156, "validation": 18}[split]
        np.savez_compressed(args.output / f"{split}.npz", **arrays)
    receipt = dict(data_root=str(DATA.resolve()), max_joint_gap_ms=30, episodes=records)
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    for split in points:
        rows = [row for row in records if row["split"] == split]
        print(
            split,
            {
                key: sum(row[key] for row in rows)
                for key in ("frames", "aligned", "valid", "in_frame", "within_16px")
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
