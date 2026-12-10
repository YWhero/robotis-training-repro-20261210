"""Offline replay with target swaps and plan ablation under identical noise."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModel

from data_io import Replay
from planner import use_local_processor
from prepare import sidecar_index
from target_condition import PHASES, PLAN_FRAMES


def shifted_mask(mask, target):
    if any(not 0 <= coordinate <= 1 for coordinate in target):
        raise ValueError("Swap coordinates must be in [0, 1]")
    y, x = np.indices(mask.shape)
    area = mask.sum()
    if area <= 0:
        raise ValueError("Cannot move a missing target")
    height, width = mask.shape
    dx = target[0] * width - ((x + 0.5) * mask).sum() / area
    dy = target[1] * height - ((y + 0.5) * mask).sum() / area
    moved = cv2.warpAffine(mask, np.float32([[1, 0, dx], [0, 1, dy]]), (width, height))
    if not moved.any():
        raise ValueError("Shifted mask is empty")
    return moved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", type=int, choices=(905, 943), required=True)
    parser.add_argument("--episode", type=int, required=True, help="Original episode ID")
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--swap-xy", type=float, nargs=2, help="Counterfactual target center x y")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=905943)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Select one allocated CUDA device")
    row = next(
        row
        for row in sidecar_index().values()
        if (row["task"], row["source_episode"]) == (args.task, args.episode)
    )
    if not 0 <= args.frame < row["frames"]:
        parser.error("Frame outside episode")
    use_local_processor()
    model, details = AutoModel.from_pretrained(
        str(args.checkpoint), local_files_only=True, output_loading_info=True
    )
    if any(details[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise RuntimeError(f"Checkpoint key mismatch: {details}")
    mode = model.config.yw_target_mode
    model = model.eval().cuda()
    replay = Replay(row["split"], args.checkpoint)
    ep = replay.loader[row["merged_episode"]]
    feature = replay.encode(ep, args.frame, target=mode != "off")
    del ep
    experiments = {"target": (feature, {})}
    if mode == "C":
        experiments["disable_plan"] = (feature, {"disable_target_plan": True})
    if mode != "off":
        experiments["disable_target"] = (feature, {"disable_target_condition": True})
    if args.swap_xy is not None:
        if mode == "off":
            parser.error("A baseline cannot accept a target swap")
        experiments["swap"] = (
            {**feature, "yw_mask": shifted_mask(feature["yw_mask"], args.swap_xy)},
            {},
        )
    actions, plans = {}, {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name, (packed, options) in experiments.items():
            torch.manual_seed(args.seed)
            batch = replay.processor.collator([packed])
            result = model.get_action(**batch, options=options)
            actions[name] = result["action_pred"].float().cpu().numpy()[0, :, :54]
            if not np.isfinite(actions[name]).all():
                raise RuntimeError(f"Nonfinite actions for {name}")
            if "yw_plan" in result:
                plan = result["yw_plan"].cpu().numpy()[0]
                plans[name] = {
                    phase: {
                        "x": float(x),
                        "y": float(y),
                        "delay_frames": float(delay * PLAN_FRAMES),
                        "p_valid": float(p),
                    }
                    for phase, (x, y, delay, p) in zip(PHASES, plan)
                }
    summary = {
        "mode": mode,
        "frame": args.frame,
        "task": args.task,
        "episode": args.episode,
        "checkpoint": str(args.checkpoint.resolve()),
        "seed": args.seed,
        "swap_xy": args.swap_xy,
        "plan": plans,
        "action_units": "normalized 54 SH5 joint channels",
        "mae_vs_target": {
            key: float(np.abs(value - actions["target"]).mean()) for key, value in actions.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez_compressed(output, **actions)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
