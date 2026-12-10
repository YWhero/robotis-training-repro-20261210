"""Native non-actuating replay with separate arm/gripper metrics and seed records.

Uses recorded expert feedback; it does not measure closed-loop task success.
Default is dry-run. No robot connection is created.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

from prepare_data import HERO, DEFAULT_HOLDOUT, inside_hero


def first_low_command(values):
    high = np.flatnonzero(values > .5)
    if not len(high):
        return None
    low = np.flatnonzero((values < .1) & (np.arange(len(values)) > high[0]))
    return int(low[0]) if len(low) else None


class CapturingPolicy:
    def __init__(self, policy, execution_steps):
        self.policy = policy
        self.execution_steps = execution_steps
        self.predictions = []

    def get_action(self, observation):
        action, info = self.policy.get_action(observation)
        values = np.asarray(action["arm_right"])[0]
        if values.ndim != 2 or values.shape[1] != 8 or values.shape[0] < self.execution_steps:
            raise ValueError(f"Unexpected action shape: {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite model action")
        self.predictions.extend(values[:self.execution_steps])
        return action, info


def replay_metrics(predicted, truth):
    if predicted.shape != truth.shape or predicted.ndim != 2 or predicted.shape[1] != 8:
        raise ValueError("Expected paired unnormalized right-arm8D action arrays")
    error = predicted - truth
    pred_low, true_low = first_low_command(predicted[:, 7]), first_low_command(truth[:, 7])
    return {"frames": len(truth), "arm_mae_source_units": np.abs(error[:, :7]).mean(axis=0).tolist(),
            "gripper_mae_source_units": float(np.abs(error[:, 7]).mean()),
            "predicted_first_low_gripper_command": pred_low, "expert_first_low_gripper_command": true_low,
            "low_command_timing_delta_frames": pred_low - true_low if pred_low is not None and true_low is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", choices=list(DEFAULT_HOLDOUT), default="730_732_733")
    parser.add_argument("--holdout-task")
    parser.add_argument("--traj-ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--execution-steps", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.execution_steps <= 24 or min(args.traj_ids) < 0:
        parser.error("Need positive steps, nonnegative episode IDs and execution-steps in1..24")
    holdout = args.holdout_task or DEFAULT_HOLDOUT[args.dataset]
    dataset = HERO / f"groot_workspace/datasets/holder_adaptation/{args.dataset}_holdout_{holdout}/validation"
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d_%H-%M-%S")
    output = inside_hero(args.output or HERO / f"experiments/{stamp}_holder_offline_eval")
    resolved = {"model": str(args.model.resolve()), "dataset": str(dataset), "output": str(output),
                "traj_ids": args.traj_ids, "seeds": args.seeds, "steps": args.steps,
                "execution_prefix": args.execution_steps, "prediction_horizon": 24,
                "scope": "offline expert-feedback replay; no robot/task-success claim"}
    if not args.run:
        print(json.dumps(resolved, indent=2))
        return
    if not args.model.is_dir():
        raise FileNotFoundError(args.model)
    if output.exists():
        raise ValueError("Choose a new evaluation output")
    from extensions import install_local_assets
    install_local_assets()
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.eval.open_loop_eval import evaluate_single_trajectory
    from transformers import set_seed
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable")
    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                         model_path=str(args.model.resolve()), device=args.device)
    config = policy.get_modality_config()
    if config["action"].modality_keys != ["arm_right"] or config["action"].delta_indices != list(range(24)):
        raise ValueError("Checkpoint does not match the historical right-arm24-step contract")
    loader = LeRobotEpisodeLoader(dataset, config, video_backend="torchcodec")
    if max(args.traj_ids) >= len(loader):
        raise ValueError("Validation episode index is out of range")
    output.mkdir(parents=True)
    (output / "evaluation_config.json").write_text(json.dumps(resolved, indent=2) + "\n")
    rows = []
    for seed in args.seeds:
        for episode in args.traj_ids:
            set_seed(seed)
            capture = CapturingPolicy(policy, args.execution_steps)
            mse, mae = evaluate_single_trajectory(capture, loader, episode,
                EmbodimentTag.NEW_EMBODIMENT, steps=args.steps,
                action_horizon=args.execution_steps,
                save_plot_path=str(output / f"seed{seed}_episode{episode}.png"))
            truth = np.vstack(loader[episode]["action.arm_right"])[:args.steps]
            predicted = np.asarray(capture.predictions)[:len(truth)]
            row = {"seed": seed, "episode": episode, "native_mixed_unit_mse": float(mse),
                   "native_mixed_unit_mae": float(mae), **replay_metrics(predicted, truth)}
            rows.append(row)
            np.savez_compressed(output / f"seed{seed}_episode{episode}.npz", predicted=predicted, expert=truth)
            (output / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
    (output / "README.md").write_text("# Holder offline replay\n\n"
        "See evaluation_config.json for checkpoint/data identities and metrics.json for results.\n"
        "Expert observations are replayed; actions are never sent to a robot. Metrics do not\n"
        "establish physical alignment, contact, closed-loop settling or task success. Low-command\n"
        "timing uses thresholds0.5/0.1 on source gripper values, not measured release/contact.\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
