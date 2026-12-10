"""Check the frozen three-view, right-arm, full-task training input."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from torchcodec.decoders import VideoDecoder

import modality
from common import DATA, write

CAMERAS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist")
TASKS = ("906", "907", "912")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    receipt = json.loads((DATA / "receipt.json").read_text())
    if receipt["sources"] != [906, 907, 912] or receipt["action_fps"] != 15 or receipt["action_chunk"] != 24:
        raise ValueError("Wrong data contract")
    seen_id, seen_hash = set(), set()
    decoded = 0
    for split in ("train", "validation"):
        root = DATA / split
        info = json.loads((root / "meta/info.json").read_text())
        mapping = json.loads((root / "meta/modality.json").read_text())
        episode_rows = rows(root / "meta/episodes.jsonl")
        split_receipt = receipt["splits"][split]
        assert (info["codebase_version"], info["robot_type"], info["fps"]) == ("v2.1", "ffw_sg2_rev1", 15)
        assert list(mapping["video"]) == list(CAMERAS)
        assert list(mapping["state"]) == list(mapping["action"]) == ["arm_right"]
        assert mapping["state"]["arm_right"] == mapping["action"]["arm_right"] == {"start": 8, "end": 16}
        assert all(key.split(".")[-1] in CAMERAS for key in info["features"] if key.startswith("observation.images.rgb."))
        assert len(episode_rows) == info["total_episodes"] == split_receipt["episodes"]
        assert info["total_videos"] == 3 * len(episode_rows)
        assert rows(root / "meta/tasks.jsonl")[0]["task"] == receipt["unified_task_instruction"]
        windows = 0
        for ep in episode_rows:
            index = ep["episode_index"]
            source_id = (ep["source_task"], ep["source_episode_index"])
            assert source_id not in seen_id
            seen_id.add(source_id)
            assert ep["tasks"] == [receipt["unified_task_instruction"]]
            assert len(ep["sub_tasks"]) == 1 and ep["sub_tasks"][0]["start"] == 0
            assert ep["sub_tasks"][0]["end"] == ep["length"]
            record = split_receipt["episode_map"][index]
            assert record["task"] == source_id[0] and record["source_episode"] == source_id[1]
            for field in ("numeric_sha256", "videos_sha256"):
                identity = (field, record[field])
                assert identity not in seen_hash
                seen_hash.add(identity)
            file = root / info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
            table = pq.read_table(file)
            assert len(table) == ep["length"]
            assert np.all(np.asarray(table["subtask_index"].to_pylist(), dtype=np.int64) == 0)
            timestamps = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
            assert np.isfinite(timestamps).all() and np.allclose(np.diff(timestamps), 1 / 15, atol=2e-5)
            for name in ("action", "observation.state"):
                numeric = np.asarray(table[name].to_pylist(), dtype=np.float32)
                assert numeric.shape == (len(table), 22) and np.isfinite(numeric).all()
            assert record["former_subtask_boundaries"] == []
            assert split_receipt["safe_starts"][str(index)] == [[0, len(table) - 23]]
            joins = record["former_subtask_boundaries"]
            for first, stop in split_receipt["safe_starts"][str(index)]:
                assert 0 <= first < stop <= len(table) - 23
                assert not any(start < join <= start + 23
                               for start in range(first, stop) for join in joins)
                windows += stop - first
            if index in {0, len(episode_rows)//2, len(episode_rows)-1}:
                for camera in CAMERAS:
                    path = root / info["video_path"].format(episode_chunk=index // info["chunks_size"],
                        episode_index=index, video_key="observation.images.rgb." + camera)
                    decoder = VideoDecoder(str(path), device="cpu", dimension_order="NHWC", num_ffmpeg_threads=1)
                    assert len(decoder) == len(table) and abs(decoder.metadata.average_fps - 15) < 1e-4
                    for frame in (0, len(table)//2, len(table)-1):
                        image = decoder[frame]
                        assert image.ndim == 3 and image.shape[-1] == 3
                        decoded += 1
        assert windows == split_receipt["safe_windows"]
        from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
        loader = LeRobotEpisodeLoader(root, modality.CONFIG, video_backend="torchcodec")
        assert len(loader) == len(episode_rows)
        if hasattr(loader, "close"):
            loader.close()
    result = {"status": "pass", "sources": list(TASKS),
        "train_episodes": receipt["splits"]["train"]["episodes"],
        "validation_episodes": receipt["splits"]["validation"]["episodes"],
        "duplicates_removed": len(receipt["duplicate_recordings"]),
        "train_safe_windows": receipt["splits"]["train"]["safe_windows"],
        "validation_safe_windows": receipt["splits"]["validation"]["safe_windows"],
        "representative_frames_decoded": decoded}
    write(DATA / "validation.json", result)
    print("PREPARED_VALIDATION_PASS", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
