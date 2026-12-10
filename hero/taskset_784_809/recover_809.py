"""Repair Task809 in a new directory; never edit source or active training input.

Usage (from hero, after source site.sh):
  nice -n 10 "$PYTHON_BIN" -B taskset_784_809/recover_809.py audit
  nice -n 10 "$PYTHON_BIN" -B taskset_784_809/recover_809.py build
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERO = Path(__file__).resolve().parents[1]
SOURCE = HERO / "data/taskset_784_809/raw/809"
OUT = HERO / "data/taskset_784_809/recovered_809"
EVIDENCE = HERO / "taskset_784_809/recovery_809"
CAMERAS = ["cam_left_head", "cam_left_wrist", "cam_right_head", "cam_right_wrist"]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def mapping():
    review = read(SOURCE / "meta/manual_review_episode_map.json")
    eps = lines(SOURCE / "meta/episodes.jsonl")
    assert review["deletedEpisodeIndices"] == [20]
    assert review["originalEpisodeCount"] == 100 and len(eps) == 99
    assert [e["episode_index"] for e in eps] == list(range(99))
    assert all(e["source_episode_index"] == (i if i < 20 else i + 1) for i, e in enumerate(eps))
    return [dict(episode_index=new, source_numeric_episode=n,
                 source_video_episode=n if n < 20 else n - 1,
                 original_recording_episode=eps[n]["source_episode_index"], length=eps[n]["length"])
            for new, n in enumerate(i for i in range(99) if i != 20)]


def video_path(index, camera, root=SOURCE):
    return root / f"videos/chunk-000/observation.images.rgb.{camera}/episode_{index:06d}.mp4"


def correlation(a, b):
    n = min(len(a), len(b))
    if n < 8:
        return None
    a, b = np.asarray(a[:n], float), np.asarray(b[:n], float)
    a, b = np.convolve(a, np.ones(3)/3, "same"), np.convolve(b, np.ones(3)/3, "same")
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def audit():
    """Fully CPU-decode every source stream and record a reproducible mapping."""
    EVIDENCE.mkdir(exist_ok=True)
    rows = mapping()
    speeds = {}
    for i in range(99):
        t = pq.read_table(SOURCE / f"data/chunk-000/episode_{i:06d}.parquet")
        q = np.asarray(t["observation.state"].to_pylist(), dtype=float)
        speeds[i] = np.linalg.norm(np.diff(q[:, 8:15], axis=0), axis=1)
    jobs = [(i, c) for i in range(99) for c in CAMERAS]
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)

    def decode(job):
        i, c = job
        p = video_path(i, c)
        meta = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0",
                               "-show_entries", "stream=width,height,avg_frame_rate,nb_frames",
                               "-of", "json", str(p)], capture_output=True, check=True, env=env)
        stream = json.loads(meta.stdout)["streams"][0]
        command = ["/usr/bin/ffmpeg", "-v", "error", "-threads", "1", "-i", str(p),
                   "-vf", "scale=128:96", "-filter_threads", "1", "-pix_fmt", "gray",
                   "-threads", "1", "-f", "rawvideo", "-"]
        decoded = subprocess.run(command, capture_output=True, check=True, env=env)
        if decoded.stderr.strip():
            raise ValueError(f"Decoder error: {p}: {decoded.stderr.decode(errors='replace')}")
        pixels = np.frombuffer(decoded.stdout, np.uint8).reshape(-1, 96, 128)
        rate = stream["avg_frame_rate"].split("/")
        out = dict(video_episode=i, camera=c, frames=len(pixels), width=stream["width"],
                   height=stream["height"], fps=int(rate[0])/int(rate[1]), sha256=sha(p))
        assert len(pixels) == int(stream["nb_frames"])
        assert abs(out["fps"] - 15) < 1e-5
        if c == "cam_right_wrist":
            # Scene motion from an eye-in-hand camera provides supporting timing evidence.
            motion = np.abs(np.diff(pixels[:, :64].astype(float), axis=0)).mean(axis=(1, 2))
            corrected = i if i < 20 else i + 1 if i < 98 else 98
            out["motion_state_correlation_corrected"] = correlation(motion, speeds[corrected])
            out["motion_state_correlation_same_filename"] = correlation(motion, speeds[i])
            out["motion"] = motion.tolist()
        return out

    streams = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(decode, jobs):
            streams.append(result)
            if len(streams) % 40 == 0:
                print(f"CPU decoded {len(streams)}/{len(jobs)} source videos", flush=True)
    lookup = {(s["video_episode"], s["camera"]): s for s in streams}
    for row in rows:
        n, v = row["source_numeric_episode"], row["source_video_episode"]
        row["parquet_sha256"] = sha(SOURCE / f"data/chunk-000/episode_{n:06d}.parquet")
        row["video_sha256"] = {}
        for c in CAMERAS:
            record = lookup[v, c]
            assert record["frames"] == row["length"], (row, c, record["frames"])
            row["video_sha256"][c] = record["sha256"]
    assert all(lookup[97, c]["sha256"] == lookup[98, c]["sha256"] for c in CAMERAS)
    corrected = [s["motion_state_correlation_corrected"] for s in streams
                 if s["camera"] == "cam_right_wrist" and 20 <= s["video_episode"] <= 97]
    original = [s["motion_state_correlation_same_filename"] for s in streams
                if s["camera"] == "cam_right_wrist" and 20 <= s["video_episode"] <= 97]
    result = dict(created_kst=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
                  source_archive_sha256="17a8bda22b08d47c71400c6c2aa3d9535d4cd911bc531381711b0e79d95fc3e9",
                  source_root=str(SOURCE), source_metadata_sha256={p.name: sha(p) for p in (SOURCE / "meta").iterdir() if p.is_file()},
                  streams_fully_decoded=len(streams), selected_episodes=len(rows),
                  recovered_post_boundary_episodes=78, selected_frames=sum(r["length"] for r in rows),
                  missing=dict(source_numeric_episode=20, original_recording_episode=21,
                               reason="Its four camera streams are absent from this archive; no image synthesis or invented timing."),
                  duplicate_unused_video=98, duplicate_of_video=97,
                  evidence=["Recorded original episode20 deletion; numeric source_episode_index mapping preserved.",
                            "All 78 post-boundary four-camera length tuples match the following numeric episode exactly.",
                            "Videos97 and98 are byte-identical for all four cameras; numeric97 and98 differ.",
                            "Full CPU decode and 15FPS validation of all396 streams.",
                            "Wrist-camera scene-motion timing versus actual joint-state velocity is supporting evidence, not a calibration proof."],
                  motion_correlation_median_corrected=float(np.median(corrected)),
                  motion_correlation_median_same_filename=float(np.median(original)),
                  motion_correlation_improved_count=sum(a > b for a, b in zip(corrected, original)),
                  mapping=rows, streams=streams)
    write(EVIDENCE / "audit.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("mapping", "streams", "source_metadata_sha256")}, indent=2))


def build():
    """Hardlink verified MP4s; write small, consistent numeric/metadata derivatives."""
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    evidence = read(EVIDENCE / "audit.json")
    assert evidence["streams_fully_decoded"] == 396
    rows = evidence["mapping"]
    assert len(rows) == 98
    for name, digest in evidence["source_metadata_sha256"].items():
        assert sha(SOURCE / "meta" / name) == digest
    info = read(SOURCE / "meta/info.json")
    episodes = {x["episode_index"]: x for x in lines(SOURCE / "meta/episodes.jsonl")}
    stats = {x["episode_index"]: x for x in lines(SOURCE / "meta/episodes_stats.jsonl")}
    vocabulary = {x["subtask_index"]: x["subtask"] for x in pq.read_table(SOURCE / "meta/subtasks.parquet").to_pylist()}
    meta = OUT / "meta"
    meta.mkdir(parents=True)
    new_episodes, new_stats, frame_offset = [], [], 0
    for row in rows:
        new, n, v = row["episode_index"], row["source_numeric_episode"], row["source_video_episode"]
        src = SOURCE / f"data/chunk-000/episode_{n:06d}.parquet"
        assert sha(src) == row["parquet_sha256"]
        table = pq.read_table(src)
        original = table
        assert len(table) == row["length"]
        for key in ("action", "observation.state", "timestamp"):
            assert np.isfinite(np.asarray(table[key].to_pylist())).all()
        assert np.allclose(np.diff(np.array(table["timestamp"])), 1/15, atol=2e-5)
        assert np.array_equal(np.array(table["episode_index"]), np.full(len(table), n))
        for key, array in (("index", np.arange(frame_offset, frame_offset+len(table))),
                           ("episode_index", np.full(len(table), new))):
            table = table.set_column(table.schema.get_field_index(key), key, pa.array(array, type=pa.int64()))
        target = OUT / f"data/chunk-000/episode_{new:06d}.parquet"
        target.parent.mkdir(exist_ok=True, parents=True)
        pq.write_table(table, target)
        checked = pq.read_table(target)
        for key in original.column_names:
            if key not in ("index", "episode_index"):
                assert checked[key].equals(original[key]), (n, key)
        for c in CAMERAS:
            src_video, dst_video = video_path(v, c), video_path(new, c, OUT)
            assert sha(src_video) == row["video_sha256"][c]
            dst_video.parent.mkdir(exist_ok=True, parents=True)
            os.link(src_video, dst_video)
            assert dst_video.stat().st_ino == src_video.stat().st_ino
        subtasks = np.array(table["subtask_index"])
        boundaries = [0] + (np.flatnonzero(np.diff(subtasks))+1).tolist() + [len(table)]
        spans = [dict(start=int(a), end=int(b), text=vocabulary[int(subtasks[a])], subtask_index=int(subtasks[a]))
                 for a,b in zip(boundaries[:-1], boundaries[1:])]
        assert [s["subtask_index"] for s in spans] == [0,1,2]
        episode = deepcopy(episodes[n])
        episode.update(episode_index=new, recovery_source_numeric_episode=n, recovery_source_video_episode=v, sub_tasks=spans)
        new_episodes.append(episode)
        stat = deepcopy(stats[n])
        stat["episode_index"] = new
        # Existing per-episode action/state/image statistics still describe exactly the same payload.
        # Only index statistics, if present, need recalculation.
        for key in ("index", "episode_index"):
            if key in stat["stats"]:
                arr = np.asarray(table[key], dtype=float)
                stat["stats"][key] = dict(min=[float(arr.min())], max=[float(arr.max())],
                    mean=[float(arr.mean())], std=[float(arr.std())], count=[len(arr)])
        new_stats.append(stat)
        annotation = read(SOURCE / f"annotations/chunk-000/episode_{n:06d}.json")
        assert annotation["meta_data"]["task_duration"] == len(table)
        assert [s["frame_duration"] for s in annotation["sub_task_annotation"]] == [[s["start"],s["end"]] for s in spans]
        write(OUT / f"annotations/chunk-000/episode_{new:06d}.json", annotation)
        frame_offset += len(table)
    (meta / "episodes.jsonl").write_text("".join(json.dumps(x)+"\n" for x in new_episodes))
    (meta / "episodes_stats.jsonl").write_text("".join(json.dumps(x)+"\n" for x in new_stats))
    for name in ("tasks.jsonl", "subtasks.parquet"):
        shutil.copy2(SOURCE / "meta" / name, meta / name)
    kept = {r["source_numeric_episode"]:r["episode_index"] for r in rows}
    reuse = pq.read_table(SOURCE / "meta/frame_reuse.parquet")
    reuse_rows = [dict(x, episode_index=kept[x["episode_index"]]) for x in reuse.to_pylist() if x["episode_index"] in kept]
    pq.write_table(pa.Table.from_pylist(reuse_rows, schema=reuse.schema), meta / "frame_reuse.parquet")
    info.update(total_episodes=len(rows), total_frames=frame_offset, total_videos=4*len(rows), splits={"train":f"0:{len(rows)}"})
    write(meta / "info.json", info)
    root_info = read(SOURCE / "info.json")
    root_info.update(total_episodes=len(rows), total_frames=frame_offset, total_videos=4*len(rows))
    write(OUT / "info.json", root_info)
    modality = read(HERO / "groot_workspace/modality_3cam_right_arm_only.json")
    modality["state"] = {"arm_right":modality["state"]["arm_right"]}
    modality["annotation"] = {"human.subtask_instruction":{"original_key":"subtask_index"}}
    write(meta / "modality.json", modality)
    provenance = OUT / "recovery/source_metadata"
    provenance.mkdir(parents=True)
    for p in (SOURCE / "meta").iterdir():
        if p.is_file() and p.suffix == ".json":
            shutil.copy2(p, provenance / p.name)
    shutil.copy2(EVIDENCE / "audit.json", OUT / "recovery/audit.json")
    review = read(SOURCE / "meta/manual_review_summary.json")
    review["reviews"] = [dict(x, episode_idx=kept[x["episode_idx"]]) for x in review["reviews"] if x["episode_idx"] in kept]
    review.update(total_episodes=len(rows), reviewed=len(rows), passed=len(rows), updated_at=datetime.now(ZoneInfo("Asia/Seoul")).isoformat())
    write(meta / "manual_review_summary.json", review)
    receipt = dict(created_kst=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(), source=str(SOURCE),
                   source_archive_sha256=evidence["source_archive_sha256"], source_unchanged=True,
                   status="repaired; structurally validated; supporting motion and representative visual timing evidence",
                   episodes=len(rows), frames=frame_offset, fps=15, video_streams=392,
                   recovered_previously_excluded_episodes=78, omitted=evidence["missing"],
                   unused_duplicate_video=98, payload_method="MP4 hardlinks; numeric values and timestamps retained exactly; indices and small metadata regenerated",
                   current_training_input_changed=False, mapping=rows,
                   validation="All396 source streams fully CPU-decoded. All392 selected video lengths match numeric lengths. Finite state/action,15Hz timestamps,three contiguous subtasks,contiguous indices and retained numeric values verified.")
    # Native stats describe this complete restored task. A future train/validation
    # composition must recompute normalization from its training partition only.
    from gr00t.data.stats import generate_stats
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from modality import CONFIG
    generate_stats(OUT)
    loader = LeRobotEpisodeLoader(OUT, CONFIG, video_backend="torchcodec",
                                  video_backend_kwargs={"num_ffmpeg_threads": 1})
    assert len(loader) == 98
    language_frames = 0
    for i, episode in enumerate(new_episodes):
        df = loader._load_parquet_data(i)
        assert np.stack(df["state.arm_right"].to_numpy()).shape == (episode["length"], 8)
        assert np.stack(df["action.arm_right"].to_numpy()).shape == (episode["length"], 8)
        language = loader.create_language_from_meta(episode, len(df), "sub_task")
        assert len(language) == episode["length"] and all(x.strip() for x in language)
        language_frames += len(language)
    native_decodes = []
    for i in (0, 19, 20, 65, 97):
        episode = new_episodes[i]
        samples = sorted({0, episode["length"]-1} | {s["start"] for s in episode["sub_tasks"]})
        videos = loader._load_video_data(i, np.array(samples))
        assert list(videos) == ["cam_left_head", "cam_left_wrist", "cam_right_wrist"]
        for key, images in videos.items():
            assert len(images) == len(samples)
            native_decodes.append(dict(episode=i, camera=key, indices=samples, shape=list(np.asarray(images).shape)))
    receipt.update(producer_script_sha256=sha(Path(__file__)), audit_sha256=sha(EVIDENCE / "audit.json"),
                   native_loader=dict(episodes_checked=98, language_frames=language_frames,
                   state_dim=8, action_dim=8, sparse_video_decodes=native_decodes),
                   statistics_scope="Complete restored Task809 only. Recompute train-only stats after any future train/validation composition.")
    write(OUT / "recovery_receipt.json", receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k != "mapping"}, indent=2))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    evidence = read(EVIDENCE / "audit.json")
    streams = {x["video_episode"]:x for x in evidence["streams"] if x["camera"] == "cam_right_wrist"}
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
    for axis, v in zip(axes.flat, (20, 21, 61, 66, 80, 97)):
        stream = streams[v]
        values = [(np.array(stream["motion"]), "Video scene motion", "#d49b00")]
        for n, label, color in ((v+1, "Corrected joint speed", "#0072b2"), (v, "Same-filename joint speed", "#cc6677")):
            q = np.array(pq.read_table(SOURCE / f"data/chunk-000/episode_{n:06d}.parquet", columns=["observation.state"])["observation.state"].to_pylist())
            values.append((np.linalg.norm(np.diff(q[:, 8:15], axis=0), axis=1), label, color))
        for x, label, color in values:
            x = np.convolve(x, np.ones(3)/3, "same")
            axis.plot(np.arange(1,len(x)+1)/15, x/max(float(np.quantile(x,.95)),1e-10), label=label, color=color, linewidth=1.1)
        axis.set_title(f"Video {v}: data {v+1} vs {v}; r={stream['motion_state_correlation_corrected']:.3f} vs {stream['motion_state_correlation_same_filename']:.3f}")
        axis.set_xlabel("Time (s)"); axis.set_ylabel("Relative magnitude"); axis.grid(alpha=.2)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Task809 timing audit: 78 consecutive four-camera length matches support the mapping\nMotion correlation is supporting evidence; similar trajectories can give similar correlations.")
    fig.savefig(EVIDENCE / "motion_alignment.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["audit", "build", "plot"])
    args = parser.parse_args()
    {"audit": audit, "build": build, "plot": plot}[args.mode]()
