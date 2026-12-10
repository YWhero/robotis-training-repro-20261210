"""Build one train/validation pair per task contract with hardlinked videos.

Entire source tasks are held out. This tests source/layout transfer, not a
calibrated centimeter-level holder displacement. Originals are never edited.
"""
import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERO = Path(__file__).resolve().parents[1]
AUDIT = HERO / "experiments/2026-10-06_12-10-00_holder_v21_comparison"
SOURCES = {
    "726_729": HERO / "groot_workspace/datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered",
    "730_732_733": HERO / "groot_workspace/datasets/Task_000730_000732_000733_Place_PaperTowelRoll_On_Holder_lerobot",
}
DEFAULT_HOLDOUT = {"726_729": "728", "730_732_733": "732"}


def inside_hero(path):
    path = Path(path).resolve()
    if HERO not in path.parents:
        raise ValueError(f"Path must be a child of hero: {path}")
    return path


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def build_view(source, destination, indices):
    info = json.loads((source / "meta/info.json").read_text())
    episodes = {row["episode_index"]: row for row in read_jsonl(source / "meta/episodes.jsonl")}
    episode_stats = {row["episode_index"]: row for row in read_jsonl(source / "meta/episodes_stats.jsonl")}
    meta = destination / "meta"
    meta.mkdir(parents=True)
    frames, out_episodes, out_stats = 0, [], []
    camera_keys = [name for name in info["features"] if name.startswith("observation.images.")]
    for new, old in enumerate(indices):
        old_chunk, new_chunk = old // info["chunks_size"], new // info["chunks_size"]
        src = source / info["data_path"].format(episode_chunk=old_chunk, episode_index=old)
        dst = destination / info["data_path"].format(episode_chunk=new_chunk, episode_index=new)
        dst.parent.mkdir(parents=True, exist_ok=True)
        table = pq.read_table(src)
        for field, values in (("episode_index", np.full(table.num_rows, new)),
                              ("index", np.arange(frames, frames + table.num_rows))):
            table = table.set_column(table.schema.get_field_index(field), field,
                                     pa.array(values, type=pa.int64()))
        numeric = np.array(table["action"].to_pylist())
        state = np.array(table["observation.state"].to_pylist())
        if numeric.shape != (table.num_rows, 22) or state.shape != numeric.shape:
            raise ValueError(f"Unexpected dimensions in {src}")
        if not np.isfinite(numeric).all() or not np.isfinite(state).all():
            raise ValueError(f"Non-finite payload in {src}")
        pq.write_table(table, dst)
        for camera in camera_keys:
            src_video = source / info["video_path"].format(episode_chunk=old_chunk, episode_index=old, video_key=camera)
            dst_video = destination / info["video_path"].format(episode_chunk=new_chunk, episode_index=new, video_key=camera)
            dst_video.parent.mkdir(parents=True, exist_ok=True)
            os.link(src_video, dst_video)
        annotation = json.loads((source / f"annotations/chunk-{old_chunk:03d}/episode_{old:06d}.json").read_text())
        if "episode_index" in annotation:
            annotation["episode_index"] = new
        write_json(destination / f"annotations/chunk-{new_chunk:03d}/episode_{new:06d}.json", annotation)
        row = dict(episodes[old], episode_index=new, adaptation_source_episode_index=old)
        out_episodes.append(row)
        out_stats.append(dict(episode_stats[old], episode_index=new))
        frames += table.num_rows
    write_jsonl(meta / "episodes.jsonl", out_episodes)
    write_jsonl(meta / "episodes_stats.jsonl", out_stats)
    for name in ("tasks.jsonl", "subtasks.parquet", "modality.json"):
        shutil.copy2(source / "meta" / name, meta / name)
    info.update(total_episodes=len(indices), total_frames=frames,
                total_videos=len(indices) * len(camera_keys),
                total_chunks=(len(indices) + info["chunks_size"] - 1) // info["chunks_size"],
                splits={"train": f"0:{len(indices)}"})
    write_json(meta / "info.json", info)
    return {"episodes": len(indices), "frames": frames,
            "source_episode_to_view_episode": {str(old): new for new, old in enumerate(indices)}}


def prepare(key, holdout):
    source = SOURCES[key]
    rows = json.loads((AUDIT / f"audit_{key}.json").read_text())["episodes"]
    provenance = {row["episode"]: row for row in rows}
    old_by_prepared = {row["episode_index"]: row.get("original_merged_episode_index", row["episode_index"])
                       for row in read_jsonl(source / "meta/episodes.jsonl")}
    selected = {"train": [], "validation": []}
    counts = {"train": {}, "validation": {}}
    for index, old in sorted(old_by_prepared.items()):
        task = str(int(provenance[old]["source_task"].split("_")[1]))
        split = "validation" if task == holdout else "train"
        selected[split].append(index)
        counts[split][task] = counts[split].get(task, 0) + 1
    if not all(selected.values()) or set(selected["train"]) & set(selected["validation"]):
        raise ValueError("Need nonempty, disjoint train and validation episode sets")
    output = inside_hero(HERO / f"groot_workspace/datasets/holder_adaptation/{key}_holdout_{holdout}")
    selector = {"source": str(source), "dataset": key, "held_out_source_task": holdout,
                "selection": selected, "source_task_counts": counts,
                "scope": "whole-source-task/layout stress test, not calibrated position ground truth",
                "whole_episodes_only": True, "normalization_source": "train only"}
    if output.exists():
        if json.loads((output / "selector.json").read_text()) != selector:
            raise ValueError(f"Existing selector differs: {output}; choose a new holdout/output")
        print(f"Reuse prepared input: {output}")
        return output
    temporary = output.with_name(output.name + ".building")
    if temporary.exists():
        raise ValueError(f"Previous incomplete build exists: {temporary}")
    temporary.mkdir(parents=True)
    receipts = {split: build_view(source, temporary / split, ids) for split, ids in selected.items()}
    from gr00t.data.stats import generate_stats, generate_rel_stats
    from gr00t.data.embodiment_tags import EmbodimentTag
    import importlib
    import sys
    sys.path.insert(0, str(HERO / "groot_workspace"))
    importlib.import_module("groot_n17_modality_config_3cam_right_arm_only")
    generate_stats(temporary / "train")
    generate_rel_stats(temporary / "train", EmbodimentTag.NEW_EMBODIMENT)
    # Native replay needs a stats file; do not learn normalization from validation.
    for name in ("stats.json", "relative_stats.json"):
        shutil.copy2(temporary / "train/meta" / name, temporary / "validation/meta" / name)
    write_json(temporary / "selector.json", selector)
    write_json(temporary / "receipt.json", {"source": str(source), "splits": receipts,
               "media": "hardlinks", "numeric": "index-remapped private Parquet",
               "normalization": "computed from train; validation inherits train statistics"})
    temporary.rename(output)
    print(json.dumps({"output": str(output), "splits": {k: {name: value for name, value in v.items()
                 if name != "source_episode_to_view_episode"} for k, v in receipts.items()}}, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*SOURCES, "both"], default="both")
    parser.add_argument("--holdout-task", help="Default:728 for insertion,732 for drop; use with one dataset")
    args = parser.parse_args()
    if args.dataset == "both" and args.holdout_task:
        parser.error("--holdout-task requires a single --dataset")
    for key in SOURCES if args.dataset == "both" else [args.dataset]:
        prepare(key, args.holdout_task or DEFAULT_HOLDOUT[key])
