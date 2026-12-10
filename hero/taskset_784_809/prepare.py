"""Compose the requested five sources into one disjoint v2.1 train/validation pair."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERO = Path(__file__).resolve().parents[1]
DATA = HERO / "data/taskset_784_809"
OUT = DATA / "prepared"
SOURCES = {task: DATA / "raw" / task for task in ["784", "789", "790", "809"]}
SOURCES["808"] = DATA / "converted_808"
INSTRUCTION = "Insert the paper towel roll onto the holder spindle in one smooth attempt, release it, wait until it settles, and retreat the right arm safely."
CAMERAS = ["cam_left_head", "cam_left_wrist", "cam_right_wrist", "cam_right_head"]


def subtask_spans(table, source):
    vocabulary = {int(r["subtask_index"]):r["subtask"] for r in pq.read_table(source/"meta/subtasks.parquet").to_pylist()}
    indices = np.asarray(table["subtask_index"].to_pylist(),dtype=np.int64)
    boundaries = [0]+(np.flatnonzero(np.diff(indices))+1).tolist()+[len(indices)]
    spans=[]
    for start,end in zip(boundaries[:-1],boundaries[1:]):
        idx=int(indices[start])
        if idx not in vocabulary or not vocabulary[idx].strip():raise ValueError("Unlabeled subtask")
        spans.append({"start":start,"end":end,"text":vocabulary[idx],"subtask_index":idx})
    if spans[0]["start"]!=0 or spans[-1]["end"]!=len(table):raise ValueError("Incomplete subtask coverage")
    return spans


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise RuntimeError("Prepared data already exists; do not silently rebuild a training input")
    infos, episodes, records, duplicates, numeric_seen, video_seen = {}, {}, [], [], {}, {}
    expected_features = None
    for task, source in sorted(SOURCES.items()):
        info = json.loads((source / "meta/info.json").read_text())
        if info["codebase_version"] != "v2.1" or info["fps"] != 15 or info["robot_type"] != "ffw_sg2_rev1":
            raise ValueError(f"Unexpected source contract task={task}")
        signature = {k: info["features"][k] for k in ["action", "observation.state"]}
        if expected_features is None:
            expected_features = signature
        if signature != expected_features:
            raise ValueError(f"Joint names/order/dimension mismatch task={task}")
        infos[task] = info
        eps = rows(source / "meta/episodes.jsonl")
        if len(eps) != info["total_episodes"]:
            raise ValueError("Episode count mismatch")
        episodes[task] = {e["episode_index"]: e for e in eps}
        for ep in eps:
            index = ep["episode_index"]
            chunk = index // info["chunks_size"]
            parquet = source / info["data_path"].format(episode_chunk=chunk, episode_index=index)
            table = pq.read_table(parquet)
            action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
            if action.shape != (ep["length"], 22) or state.shape != action.shape or len(action) < 24:
                raise ValueError(f"Invalid dimensions/short episode task={task} episode={index}")
            if not np.isfinite(action).all() or not np.isfinite(state).all() or not np.isfinite(timestamps).all():
                raise ValueError("Nonfinite numeric data")
            if not np.allclose(np.diff(timestamps), 1/15, atol=2e-5):
                raise ValueError(f"Timestamp rate is not 15FPS task={task} episode={index}")
            numeric_hash = hashlib.sha256(action.tobytes() + state.tobytes() + timestamps.tobytes()).hexdigest()
            videos = {}
            for camera in CAMERAS:
                key = "observation.images.rgb." + camera
                video = source / info["video_path"].format(episode_chunk=chunk, episode_index=index, video_key=key)
                if not video.is_file():
                    raise FileNotFoundError(video)
                videos[camera] = {"sha256": digest(video), "path": str(video)}
            video_hash = hashlib.sha256("".join(videos[c]["sha256"] for c in CAMERAS).encode()).hexdigest()
            record = {"task": task, "source_episode": index, "length": len(action),
                      "numeric_sha256": numeric_hash, "videos_sha256": video_hash,
                      "parquet_sha256": digest(parquet), "parquet": str(parquet), "videos": videos}
            # Same complete state/action sequence or same four videos is one recording.
            # Do not count it twice or leak a recording across the split.
            previous = numeric_seen.get(numeric_hash, video_seen.get(video_hash))
            if previous is not None:
                duplicates.append({"task": task, "episode": index, "same_as": previous})
                continue
            identity = {"task": task, "episode": index}
            numeric_seen[numeric_hash] = identity
            video_seen[video_hash] = identity
            records.append(record)
        print(f"Audited source task={task} episodes={len(eps)}", flush=True)
    rng = np.random.default_rng(42)
    selection = {"train": [], "validation": []}
    for task in sorted(SOURCES):
        candidates = [r for r in records if r["task"] == task]
        if len(candidates) < 2:
            if candidates:
                raise ValueError("Too few independent episodes to split a source")
            continue
        order = rng.permutation(len(candidates))
        heldout = set(order[:max(1, round(len(candidates)*.1))].tolist())
        for i, record in enumerate(candidates):
            selection["validation" if i in heldout else "train"].append(record)
    base = dict(infos["784"])
    OUT.mkdir(parents=True)
    modality = json.loads((HERO / "groot_workspace/modality_3cam_right_arm_only.json").read_text())
    modality["state"]={"arm_right":modality["state"]["arm_right"]}
    modality["annotation"]={"human.subtask_instruction":{"original_key":"subtask_index"}}
    provenance = {"seed": 42, "validation_fraction": .1,
        "split_unit": "whole episode, stratified by source task, exact recording dedup before split",
        "duplicates_removed": duplicates, "normalization": "train only",
        "language": "source subtask instructions through native language.sub_task and episode sub_tasks spans",
        "action_fps": 15, "action_chunk": 24, "state_dim": 8, "action_dim": 8,
        "left_arm": "excluded from state and action; three camera inputs retained; fixed physical pose required",
        "splits": {}}
    for split, selected in selection.items():
        root = OUT / split
        meta = root / "meta"
        meta.mkdir(parents=True)
        info = dict(base)
        info["chunks_size"] = 1000
        out_episodes, frames, mappings = [], 0, []
        for new, record in enumerate(selected):
            task, old = record["task"], record["source_episode"]
            table = pq.read_table(record["parquet"])
            for name, values in [("index", np.arange(frames, frames+len(table))),
                                 ("episode_index", np.full(len(table), new)),
                                 ("task_index", np.zeros(len(table), dtype=np.int64))]:
                table = table.set_column(table.schema.get_field_index(name), name, pa.array(values, type=pa.int64()))
            dst = root / info["data_path"].format(episode_chunk=new//1000, episode_index=new)
            dst.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, dst)
            for camera, video in record["videos"].items():
                target = root / info["video_path"].format(episode_chunk=new//1000, episode_index=new,
                    video_key="observation.images.rgb."+camera)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(video["path"], target)
            out_episodes.append({"episode_index": new, "tasks": [INSTRUCTION], "length": len(table),
                "source_task": task, "source_episode_index": old,"sub_tasks":subtask_spans(table,SOURCES[task])})
            mappings.append({k:v for k,v in record.items() if k not in ["parquet", "videos"]} | {"episode_index": new})
            frames += len(table)
        (meta / "episodes.jsonl").write_text("".join(json.dumps(x)+"\n" for x in out_episodes))
        (meta / "tasks.jsonl").write_text(json.dumps({"task_index":0,"task":INSTRUCTION,"task_name":INSTRUCTION})+"\n")
        info.update(total_episodes=len(selected), total_frames=frames, total_tasks=1,
            total_videos=len(selected)*len(CAMERAS), total_chunks=(len(selected)+999)//1000,
            splits={"train":f"0:{len(selected)}"})
        write(meta / "info.json", info)
        write(meta / "modality.json", modality)
        shutil.copy2(SOURCES['784']/"meta/subtasks.parquet",meta/"subtasks.parquet")
        provenance["splits"][split] = {"episodes":len(selected),"frames":frames,"episode_map":mappings,
            "source_counts":{t:sum(r["task"]==t for r in selected) for t in sorted(SOURCES)}}
    import modality as contract
    from gr00t.data.stats import generate_stats, generate_rel_stats
    from gr00t.data.embodiment_tags import EmbodimentTag
    generate_stats(OUT / "train")
    generate_rel_stats(OUT / "train", EmbodimentTag.NEW_EMBODIMENT)
    for name in ["stats.json", "relative_stats.json"]:
        shutil.copy2(OUT / "train/meta" / name, OUT / "validation/meta" / name)
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from torchcodec.decoders import VideoDecoder
    decoded = []
    for split in selection:
        loader = LeRobotEpisodeLoader(OUT / split, contract.CONFIG, video_backend="torchcodec")
        if len(loader) != len(selection[split]):
            raise ValueError("Native loader episode count mismatch")
        for task in sorted(SOURCES):
            candidates = [r for r in provenance["splits"][split]["episode_map"] if r["task"]==task]
            if not candidates:
                continue
            idx=candidates[0]["episode_index"]
            for camera in CAMERAS:
                p=OUT/split/info["video_path"].format(episode_chunk=idx//1000,episode_index=idx,video_key="observation.images.rgb."+camera)
                decoder=VideoDecoder(str(p),device="cpu",dimension_order="NHWC",num_ffmpeg_threads=1)
                sample=decoder.get_frames_at(indices=[0,len(decoder)-1])
                expected=info["features"]["observation.images.rgb."+camera]["shape"]
                if list(sample.data.shape[1:]) != [expected[1],expected[2],expected[0]]:
                    raise ValueError(f"Camera orientation mismatch {p}")
                decoded.append({"split":split,"task":task,"camera":camera,"frames":len(decoder),"shape":list(sample.data.shape)})
    receipts=[]
    for task in sorted(SOURCES):
        receipt=json.loads((HERO/f"downloads/taskset_784_809/{task}_extraction_receipt.json").read_text())
        receipts.append({k:v for k,v in receipt.items() if k!="destination"})
    provenance["source_archives"]=receipts
    write(OUT/"receipt.json",provenance)
    write(OUT/"decode_validation.json",decoded)
    print(json.dumps({k:{x:v for x,v in data.items() if x!="episode_map"} for k,data in provenance["splits"].items()},indent=2))


if __name__ == "__main__":
    main()
