"""Add sub_tasks from subtasks.parquet for the legacy arms recipe.

Requires dataset-specific meta/modality.json; never guesses robot channel ranges.
Original episodes.jsonl is backed up before updating. Run explicitly:
    python tools/prepare_dataset.py data/<dataset>
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

def episode_parquet_path(root: Path, info: dict, episode_index: int) -> Path:
    chunk = episode_index // info.get("chunks_size", 1000)
    pattern = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    return root / pattern.format(episode_chunk=chunk, episode_index=episode_index)


def build_sub_tasks(df: pd.DataFrame, subtask_map: dict[int, str]) -> list[dict]:
    """연속된 subtask_index 구간을 [{start, end, text}] 목록으로 묶는다."""
    idx = df["subtask_index"].to_numpy()
    segments = []
    start = 0
    for i in range(1, len(idx) + 1):
        if i == len(idx) or idx[i] != idx[start]:
            segments.append(
                {"start": int(start), "end": int(i), "text": subtask_map[int(idx[start])]}
            )
            start = i
    return segments


def prepare(root: Path) -> None:
    meta = root / "meta"
    episodes_path = meta / "episodes.jsonl"
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines() if line.strip()]

    if not (meta / "modality.json").exists():
        raise ValueError(f"Missing {meta / 'modality.json'}; supply this dataset's channel metadata first")

    if all("sub_tasks" in ep for ep in episodes):
        print(f"  episodes.jsonl 에 sub_tasks 필드가 이미 있음 — 건너뜀")
        return

    subtask_df = pd.read_parquet(meta / "subtasks.parquet")
    subtask_map = dict(zip(subtask_df["subtask_index"], subtask_df["subtask"]))
    info = json.loads((meta / "info.json").read_text())

    for ep in episodes:
        if "sub_tasks" in ep:
            continue
        df = pd.read_parquet(episode_parquet_path(root, info, ep["episode_index"]))
        ep["sub_tasks"] = build_sub_tasks(df, subtask_map)

    shutil.copy(episodes_path, episodes_path.with_suffix(".jsonl.bak"))
    episodes_path.write_text("".join(json.dumps(ep) + "\n" for ep in episodes))
    n_seg = sum(len(ep["sub_tasks"]) for ep in episodes)
    print(f"  sub_tasks 생성 완료: 에피소드 {len(episodes)}개, 구간 {n_seg}개 (원본은 episodes.jsonl.bak)")


def prepare_sam_inputs(sources: list[Path], output: Path, mask_scope: str) -> None:
    """Create small SH5 input views; preserve sources and pin completed SAM jobs."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new SAM input directory: {output}")
    records = []
    for source in sources:
        source = source.resolve()
        info = json.loads((source / "meta/info.json").read_text())
        modality = json.loads((source / "meta/modality.json").read_text())
        if info.get("robot_type") != "ffw_sh5_rev1":
            raise ValueError(f"Expected SH5 data: {source}")
        camera = modality["video"]["cam_left_head"]["original_key"]
        episodes = [json.loads(line) for line in (source / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
        jobs = []
        for ep in episodes:
            index = ep["episode_index"]
            parent = source / "labels/sam2_semantic/jobs" / f"episode_{index:06d}_cam_left_head"
            latest = json.loads((parent / "latest.json").read_text())
            directory = parent / latest["job_id"]
            progress = json.loads((directory / "progress.json").read_text())
            if (progress.get("status") not in ("awaiting_review", "approved")
                    or progress.get("completed") != ep["length"]
                    or progress.get("total") != ep["length"]):
                raise ValueError(f"Incomplete SAM job: {directory}")
            annotations = json.loads((directory / "annotations.json").read_text())
            objects = {o["name"]: str(o["id"]) for o in annotations["objects"]}
            if ("target_pad_package" not in objects or len(objects) != 2
                    or len(set(objects) & {"left_gripper", "right_gripper"}) != 1):
                raise ValueError(f"Unexpected mask labels: {directory}: {objects}")
            target_only = mask_scope == "target"
            mask = directory / ("object_masks.npz" if target_only else "masks.npz")
            if not mask.is_file():
                raise FileNotFoundError(mask)
            jobs.append({"episode_index": index, "frames": ep["length"],
                         "job_id": latest["job_id"], "source_mask": str(mask),
                         "array_key": objects["target_pad_package"] if target_only else "arr_0",
                         "labels": ["target_pad_package"] if target_only else list(objects)})
        if len({job["array_key"] for job in jobs}) != 1:
            raise ValueError("Target object IDs differ across episodes")
        records.append((source, info, modality, camera, jobs))

    receipt = {"mask_scope": mask_scope, "visual_approval": False, "datasets": []}
    for source, info, modality, camera, jobs in records:
        destination = output / source.name
        (destination / "meta").mkdir(parents=True)
        for name in ("episodes.jsonl", "tasks.jsonl", "stats.json", "episodes_stats.jsonl"):
            shutil.copy2(source / "meta" / name, destination / "meta" / name)
        for name in ("data", "videos"):
            (destination / name).symlink_to(source / name, target_is_directory=True)
        pattern = "masks/chunk-{episode_chunk:03d}/{mask_key}/episode_{episode_index:06d}_masks.npz"
        info["mask_path"] = pattern
        modality["mask"] = {"cam_left_head": {"original_key": camera, "array_key": jobs[0]["array_key"]}}
        for name, value in (("info.json", info), ("modality.json", modality)):
            (destination / "meta" / name).write_text(json.dumps(value, indent=2) + "\n")
        for job in jobs:
            mask = destination / pattern.format(episode_chunk=job["episode_index"] // info["chunks_size"],
                                                mask_key=camera, episode_index=job["episode_index"])
            mask.parent.mkdir(parents=True, exist_ok=True)
            os.link(job["source_mask"], mask)
        receipt["datasets"].append({"source": str(source), "input": str(destination),
                                     "episodes": len(jobs), "frames": info["total_frames"], "masks": jobs})
    (output / "input_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("DATASET=" + os.pathsep.join(item["input"] for item in receipt["datasets"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--sam-output", type=Path, help="Create SH5 SAM input views instead of editing source metadata")
    parser.add_argument("--mask-scope", choices=("target", "target-and-hand"), default="target-and-hand")
    args = parser.parse_args()
    if args.sam_output:
        prepare_sam_inputs(args.datasets, args.sam_output, args.mask_scope)
    else:
        for root in args.datasets:
            print(f"처리 중: {root}")
            prepare(root)
