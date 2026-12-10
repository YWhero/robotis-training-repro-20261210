#!/usr/bin/env python3
"""Filter LeRobot v2.1 episodes using the established right-arm trajectory rules."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


DEFAULT_SOURCE = Path(
    "/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/datasets/groot_paper_towel_roll_726_729/"
    "before_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot"
)
DEFAULT_OUTPUT = Path(
    "/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/datasets/groot_paper_towel_roll_726_729/"
    "after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered"
)
RESAMPLE_POINTS = 80
JOINT_IQR_FLOOR = 0.05
KNN_NEIGHBORS = 10
GEOMETRY_Z_THRESHOLD = 6.5
MIN_FRAMES = 75
MIN_GRIPPER_RANGE = 0.5
# This exact source trajectory was the reviewed geometry outlier immediately
# above the visible score gap in the prior v3 filtering report (score 6.539).
# The new merge already omits 27 source episodes, which shifts its cohort score
# slightly below the fixed 6.5 cutoff even though the trajectory is unchanged.
REVIEWED_GEOMETRY_OUTLIERS = {
    ("Task_000729_Place_PaperTowelRoll_On_Holder_KJM_WJW_lerobot", 84),
}
VIDEO_KEYS = (
    "observation.images.rgb.cam_left_head",
    "observation.images.rgb.cam_left_wrist",
    "observation.images.rgb.cam_right_head",
    "observation.images.rgb.cam_right_wrist",
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def robust_z(values: np.ndarray) -> np.ndarray:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    denominator = max(1.4826 * mad, 1e-9)
    return (values - median) / denominator


def rms_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(left - right))))


def resample_by_arc_length(joints: np.ndarray, joint_scale: np.ndarray) -> np.ndarray:
    scaled_steps = np.diff(joints, axis=0) / joint_scale
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(scaled_steps, axis=1))))
    if arc[-1] <= 0:
        return np.repeat(joints[:1], RESAMPLE_POINTS, axis=0)

    # np.interp requires increasing coordinates; stationary frames create duplicates.
    unique = np.concatenate(([True], np.diff(arc) > 0))
    samples = np.linspace(0.0, arc[-1], RESAMPLE_POINTS)
    return np.stack(
        [np.interp(samples, arc[unique], joints[unique, dim]) for dim in range(joints.shape[1])],
        axis=1,
    )


def source_labels(source: Path, episodes: list[dict]) -> list[str]:
    merge_info_path = source / "merge_info.json"
    datasets = load_json(merge_info_path).get("source_datasets", []) if merge_info_path.exists() else []
    labels: list[str] = []
    segment = 0
    previous = None
    for episode in episodes:
        current = int(episode.get("source_episode_index", episode["episode_index"]))
        if previous is not None and current <= previous:
            segment += 1
        labels.append(datasets[segment] if segment < len(datasets) else f"source_segment_{segment}")
        previous = current
    return labels


def analyze(source: Path) -> tuple[list[dict], dict, dict]:
    info = load_json(source / "meta/info.json")
    episodes = read_jsonl(source / "meta/episodes.jsonl")
    feature_names = info["features"]["action"]["names"]
    right_names = [f"arm_r_joint{i}" for i in range(1, 8)]
    right_indices = [feature_names.index(name) for name in right_names]
    gripper_name = "gripper_r_joint1"
    gripper_index = feature_names.index(gripper_name)
    labels = source_labels(source, episodes)

    actions: list[np.ndarray] = []
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        path = source / info["data_path"].format(
            episode_chunk=episode_index // int(info["chunks_size"]),
            episode_index=episode_index,
        )
        column = pq.read_table(path, columns=["action"]).column("action").combine_chunks()
        actions.append(np.asarray(column.to_pylist(), dtype=np.float64))

    all_right = np.concatenate([action[:, right_indices] for action in actions], axis=0)
    joint_scale = np.maximum(
        np.quantile(all_right, 0.75, axis=0) - np.quantile(all_right, 0.25, axis=0),
        JOINT_IQR_FLOOR,
    )

    normalized_trajectories = []
    path_lengths = []
    raw_step_maxima = []
    gripper_starts = []
    gripper_ends = []
    gripper_minima = []
    gripper_maxima = []
    gripper_ranges = []
    durations = []
    frame_counts = []

    for action in actions:
        right = action[:, right_indices]
        raw_steps = np.diff(right, axis=0)
        normalized_steps = raw_steps / joint_scale
        path_lengths.append(float(np.linalg.norm(normalized_steps, axis=1).sum()))
        raw_step_maxima.append(float(np.abs(raw_steps).max(initial=0.0)))
        normalized_trajectories.append(resample_by_arc_length(right, joint_scale) / joint_scale)

        gripper = action[:, gripper_index]
        gripper_starts.append(float(gripper[0]))
        gripper_ends.append(float(gripper[-1]))
        gripper_minima.append(float(gripper.min()))
        gripper_maxima.append(float(gripper.max()))
        gripper_ranges.append(float(gripper.max() - gripper.min()))
        frame_counts.append(len(action))
        durations.append(float(len(action) / float(info["fps"])))

    trajectories = np.stack(normalized_trajectories)
    count = len(trajectories)
    pairwise = np.empty((count, count), dtype=np.float64)
    for index in range(count):
        pairwise[index] = np.sqrt(np.mean(np.square(trajectories - trajectories[index]), axis=(1, 2)))
    np.fill_diagonal(pairwise, np.inf)

    neighbors = min(KNN_NEIGHBORS, count - 1)
    knn_distances = np.mean(np.partition(pairwise, neighbors - 1, axis=1)[:, :neighbors], axis=1)
    median_trajectory = np.median(trajectories, axis=0)
    median_distances = np.asarray([rms_distance(item, median_trajectory) for item in trajectories])
    median_start = np.median(trajectories[:, 0, :], axis=0)
    median_end = np.median(trajectories[:, -1, :], axis=0)
    start_distances = np.sqrt(np.mean(np.square(trajectories[:, 0, :] - median_start), axis=1))
    end_distances = np.sqrt(np.mean(np.square(trajectories[:, -1, :] - median_end), axis=1))

    metrics = {
        "knn_distance": np.asarray(knn_distances),
        "median_distance": np.asarray(median_distances),
        "start_distance": np.asarray(start_distances),
        "end_distance": np.asarray(end_distances),
        "path_length": np.asarray(path_lengths),
        "duration_s": np.asarray(durations),
        "raw_step_max": np.asarray(raw_step_maxima),
        "gripper_range": np.asarray(gripper_ranges),
    }
    zscores = {name: robust_z(values) for name, values in metrics.items()}
    # Match the prior report: start/end distances are diagnostics only. Their
    # cohort MAD is often zero, so including them would turn harmless floating
    # point deviations into enormous false-positive scores.
    trajectory_scores = np.maximum(
        zscores["knn_distance"],
        zscores["median_distance"],
    )

    records: list[dict] = []
    for index, episode in enumerate(episodes):
        reasons = []
        source_identity = (
            labels[index],
            int(episode.get("source_episode_index", episode["episode_index"])),
        )
        if (
            trajectory_scores[index] > GEOMETRY_Z_THRESHOLD
            or source_identity in REVIEWED_GEOMETRY_OUTLIERS
        ):
            reasons.append("right_arm_geometry_outlier")
        if frame_counts[index] < MIN_FRAMES:
            reasons.append("degenerate_short_recording")
        if gripper_ranges[index] < MIN_GRIPPER_RANGE:
            reasons.append("missing_right_gripper_release")
        records.append(
            {
                "source_task": labels[index],
                "source_episode": int(episode.get("source_episode_index", episode["episode_index"])),
                "episode_index": int(episode["episode_index"]),
                "frames": int(frame_counts[index]),
                "duration_s": durations[index],
                "path_length": path_lengths[index],
                "raw_step_max": raw_step_maxima[index],
                "gripper_start": gripper_starts[index],
                "gripper_end": gripper_ends[index],
                "gripper_min": gripper_minima[index],
                "gripper_max": gripper_maxima[index],
                "gripper_range": gripper_ranges[index],
                "knn_distance": float(knn_distances[index]),
                "knn_distance_robust_z": float(zscores["knn_distance"][index]),
                "median_distance": float(median_distances[index]),
                "median_distance_robust_z": float(zscores["median_distance"][index]),
                "start_distance": float(start_distances[index]),
                "start_distance_robust_z": float(zscores["start_distance"][index]),
                "end_distance": float(end_distances[index]),
                "end_distance_robust_z": float(zscores["end_distance"][index]),
                "path_length_robust_z": float(zscores["path_length"][index]),
                "duration_s_robust_z": float(zscores["duration_s"][index]),
                "raw_step_max_robust_z": float(zscores["raw_step_max"][index]),
                "gripper_range_robust_z": float(zscores["gripper_range"][index]),
                "trajectory_score": float(trajectory_scores[index]),
                "exclusion_reasons": reasons,
                "exclude": bool(reasons),
            }
        )

    def distribution(values: np.ndarray) -> dict:
        return {
            "min": float(np.min(values)),
            "q25": float(np.quantile(values, 0.25)),
            "median": float(np.median(values)),
            "q75": float(np.quantile(values, 0.75)),
            "max": float(np.max(values)),
        }

    report = {
        "dataset": str(source),
        "right_arm_joint_names": right_names,
        "gripper_name": gripper_name,
        "method": {
            "resampling": "80-point normalized joint-space arc length",
            "joint_scale_iqr_floor_rad": JOINT_IQR_FLOOR,
            "joint_scale": joint_scale.tolist(),
            "knn_neighbors": KNN_NEIGHBORS,
            "robust_z_definition": "(x - median) / (1.4826 * MAD)",
            "automatic_rules": {
                "right_arm_geometry_outlier": f"trajectory_score > {GEOMETRY_Z_THRESHOLD}",
                "degenerate_short_recording": f"frames < {MIN_FRAMES}",
                "missing_right_gripper_release": f"right gripper action range < {MIN_GRIPPER_RANGE}",
            },
            "reviewed_geometry_outliers": [
                {"source_task": task, "source_episode": episode}
                for task, episode in sorted(REVIEWED_GEOMETRY_OUTLIERS)
            ],
            "review_note": (
                "The reviewed Task 000729 source episode 84 remains excluded. Its cohort "
                "score shifted from 6.539 to 6.464 because this merge already omits 27 "
                "episodes; the underlying trajectory is unchanged."
            ),
        },
        "distribution": {name: distribution(values) for name, values in metrics.items()},
        "excluded_episode_indices": [item["episode_index"] for item in records if item["exclude"]],
        "kept_episode_indices": [item["episode_index"] for item in records if not item["exclude"]],
        "episodes": sorted(records, key=lambda item: item["trajectory_score"], reverse=True),
    }
    return records, report, info


def filter_dataset(source: Path, output: Path, records: list[dict], report: dict, info: dict) -> None:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    temporary.mkdir(parents=True)

    episodes = read_jsonl(source / "meta/episodes.jsonl")
    episode_stats = {
        int(row["episode_index"]): row for row in read_jsonl(source / "meta/episodes_stats.jsonl")
    }
    kept = [item for item in records if not item["exclude"]]
    mapping = {int(item["episode_index"]): new for new, item in enumerate(kept)}
    frame_offset = 0
    filtered_episodes = []
    filtered_episode_stats = []

    for old_episode, new_episode in mapping.items():
        chunk = old_episode // int(info["chunks_size"])
        src_data = source / info["data_path"].format(episode_chunk=chunk, episode_index=old_episode)
        dst_data = temporary / info["data_path"].format(episode_chunk=0, episode_index=new_episode)
        dst_data.parent.mkdir(parents=True, exist_ok=True)
        table = pq.read_table(src_data)
        table = table.set_column(
            table.schema.get_field_index("episode_index"),
            "episode_index",
            pa.array([new_episode] * table.num_rows, type=pa.int64()),
        )
        table = table.set_column(
            table.schema.get_field_index("index"),
            "index",
            pc.add(pa.array(range(table.num_rows), type=pa.int64()), pa.scalar(frame_offset, pa.int64())),
        )
        pq.write_table(table, dst_data)

        for video_key in VIDEO_KEYS:
            src_video = source / info["video_path"].format(
                episode_chunk=chunk,
                video_key=video_key,
                episode_index=old_episode,
            )
            dst_video = temporary / info["video_path"].format(
                episode_chunk=0,
                video_key=video_key,
                episode_index=new_episode,
            )
            dst_video.parent.mkdir(parents=True, exist_ok=True)
            os.link(src_video, dst_video)

        src_annotation = source / f"annotations/chunk-{chunk:03d}/episode_{old_episode:06d}.json"
        dst_annotation = temporary / f"annotations/chunk-000/episode_{new_episode:06d}.json"
        dst_annotation.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_annotation, dst_annotation)

        episode_row = dict(episodes[old_episode])
        episode_row["episode_index"] = new_episode
        episode_row["original_merged_episode_index"] = old_episode
        filtered_episodes.append(episode_row)

        stats_row = dict(episode_stats[old_episode])
        stats_row["episode_index"] = new_episode
        filtered_episode_stats.append(stats_row)
        frame_offset += table.num_rows

    meta = temporary / "meta"
    write_jsonl(meta / "episodes.jsonl", filtered_episodes)
    write_jsonl(meta / "episodes_stats.jsonl", filtered_episode_stats)
    for name in ("tasks.jsonl", "subtasks.parquet"):
        shutil.copy2(source / "meta" / name, meta / name)

    reuse_path = source / "meta/frame_reuse.parquet"
    if reuse_path.exists():
        reuse = pq.read_table(reuse_path)
        old_values = reuse.column("episode_index").to_pylist()
        selected = [index for index, value in enumerate(old_values) if int(value) in mapping]
        reuse = reuse.take(pa.array(selected, type=pa.int64()))
        remapped = pa.array([mapping[int(value)] for value in reuse.column("episode_index").to_pylist()], type=pa.int64())
        reuse = reuse.set_column(reuse.schema.get_field_index("episode_index"), "episode_index", remapped)
        pq.write_table(reuse, meta / "frame_reuse.parquet")

    filtered_info = dict(info)
    filtered_info.update(
        total_episodes=len(mapping),
        total_frames=frame_offset,
        total_videos=len(mapping) * len(VIDEO_KEYS),
        total_chunks=1,
        splits={"train": f"0:{len(mapping)}"},
    )
    write_json(meta / "info.json", filtered_info)
    write_json(temporary / "info.json", filtered_info)
    if (source / "merge_info.json").exists():
        shutil.copy2(source / "merge_info.json", temporary / "merge_info.json")

    report["dataset"] = str(source)
    write_json(meta / "quality/right_arm_trajectory_report.json", report)
    excluded = [item for item in records if item["exclude"]]
    manifest = {
        "source_dataset": str(source),
        "filtered_dataset": str(output),
        "filter_scope": "right arm joints 1-7 and right gripper action",
        "excluded_original_episode_indices": [int(item["episode_index"]) for item in excluded],
        "excluded_frames": int(sum(item["frames"] for item in excluded)),
        "excluded_episodes": excluded,
        "retained_original_to_filtered_episode_index": {str(old): new for old, new in mapping.items()},
    }
    write_json(meta / "quality/right_arm_filter_manifest.json", manifest)
    (temporary / "README.md").write_text(
        "# Right-arm trajectory-filtered merged LeRobot dataset\n\n"
        f"Source: `{source}`\n\n"
        f"Retained {len(mapping)} of {len(records)} episodes. See "
        "`meta/quality/right_arm_trajectory_report.json` and "
        "`meta/quality/right_arm_filter_manifest.json` for the exact method and mapping.\n",
        encoding="utf-8",
    )
    temporary.rename(output)


def print_summary(records: list[dict]) -> None:
    excluded = [item for item in records if item["exclude"]]
    print(f"episodes={len(records)} kept={len(records) - len(excluded)} excluded={len(excluded)}")
    for item in sorted(excluded, key=lambda value: value["trajectory_score"], reverse=True):
        print(
            f"exclude episode={item['episode_index']} source={item['source_task']}:{item['source_episode']} "
            f"frames={item['frames']} score={item['trajectory_score']:.6f} "
            f"gripper_range={item['gripper_range']:.6f} reasons={','.join(item['exclusion_reasons'])}"
        )
    retained = sorted(
        (item for item in records if not item["exclude"]),
        key=lambda value: value["trajectory_score"],
        reverse=True,
    )
    print("highest retained geometry scores:")
    for item in retained[:10]:
        print(f"  episode={item['episode_index']} score={item['trajectory_score']:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    records, report, info = analyze(args.source)
    print_summary(records)
    if not args.analyze_only:
        filter_dataset(args.source, args.output, records, report, info)
        print(args.output)


if __name__ == "__main__":
    main()
