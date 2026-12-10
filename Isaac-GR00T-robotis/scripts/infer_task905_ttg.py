"""Offline real-data TTG inference from a standalone checkpoint (no robot motion)."""

import argparse
import json
from pathlib import Path

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).resolve().parents[1] / "datasets/task905/validation"),
    )
    parser.add_argument(
        "--use-ttg", "--use_ttg", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--output")
    args = parser.parse_args()
    policy = Gr00tPolicy(
        "new_embodiment", args.checkpoint, device="cuda", use_tactile=True, use_ttg=args.use_ttg
    )
    mods = policy.modality_configs
    loader = LeRobotEpisodeLoader(args.dataset, mods)
    episode = loader[0]
    results = []
    for index in (0, len(episode) // 2, len(episode) - 1):
        row = extract_step_data(
            episode, index, mods, EmbodimentTag.NEW_EMBODIMENT, allow_padding=True
        )
        observation = {
            "state": {k: v[None] for k, v in row.states.items()},
            "video": {k: np.stack(v)[None] for k, v in row.images.items()},
            "language": {mods["language"].modality_keys[0]: [[row.text]]},
        }
        torch.manual_seed(905 + index)
        actions, info = policy.get_action(observation)
        assert all(np.isfinite(v).all() for v in actions.values())
        assert sum(v.shape[-1] for v in actions.values()) == 54
        result = {
            "frame": index,
            "target_ttg": row.metadata["time_to_goal"],
            "action_shapes": {k: list(v.shape) for k, v in actions.items()},
        }
        if args.use_ttg:
            value = info["time_to_goal"]
            assert value.shape == (1, 1) and np.isfinite(value).all() and (value >= 0).all()
            result["predicted_ttg"] = float(value[0, 0])
        else:
            assert "time_to_goal" not in info
        results.append(result)
    data = {
        "checkpoint": args.checkpoint,
        "use_ttg": args.use_ttg,
        "units": "frames",
        "results": results,
    }
    print(json.dumps(data, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
