"""Check prepared selections, train-only statistics and representative native decode."""
import json
from pathlib import Path
import sys
import importlib
import numpy as np
from prepare_data import HERO, DEFAULT_HOLDOUT


if __name__ == "__main__":
    sys.path.insert(0, str(HERO / "groot_workspace"))
    config = importlib.import_module("groot_n17_modality_config_3cam_right_arm_only").groot_n17_config
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    results = []
    for key, task in DEFAULT_HOLDOUT.items():
        root = HERO / f"groot_workspace/datasets/holder_adaptation/{key}_holdout_{task}"
        selection = json.loads((root / "selector.json").read_text())
        assert not set(selection["selection"]["train"]) & set(selection["selection"]["validation"])
        assert task not in selection["source_task_counts"]["train"]
        assert list(selection["source_task_counts"]["validation"]) == [task]
        for name in ("stats.json", "relative_stats.json"):
            assert (root / "train/meta" / name).read_bytes() == (root / "validation/meta" / name).read_bytes()
        receipt = json.loads((root / "receipt.json").read_text())
        for split in ("train", "validation"):
            path = root / split
            loader = LeRobotEpisodeLoader(path, config, video_backend="torchcodec")
            assert len(loader) == receipt["splits"][split]["episodes"]
            first = loader[0]
            assert first["language.sub_task"].dropna().unique().size == 1
            assert len(first["action.arm_right"].iloc[0]) == 8
            # Real sparse TorchCodec decoding of all three configured cameras.
            frames = loader._load_video_data(0, np.array([0, len(first) - 1]))
            assert len(frames) == 3
            shapes = {}
            for name, images in frames.items():
                camera = name.split(".")[-1]
                original_key = loader.modality_meta["video"][camera]["original_key"]
                channels, height, width = loader.info_meta["features"][original_key]["shape"]
                expected = (2, height, width, channels)
                assert images.shape == expected, (name, images.shape, expected)
                shapes[camera] = list(images.shape)
            results.append({"dataset": key, "split": split, "episodes": len(loader),
                "frames": receipt["splits"][split]["frames"], "decoded_camera_frames": 6,
                "decoded_shapes": shapes,
                "instruction": first["language.sub_task"].iloc[0], "checks": "passed"})
    (HERO / "holder_adaptation/data_validation.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
