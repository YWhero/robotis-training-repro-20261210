"""Train a causal waypoint predictor from separately reviewed demonstration events."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processing
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from train_task905_ttg import COSMOS

from prepare import (
    BASELINE,
    DATA,
    SIDE,
    WORK,
    condition_at,
    load,
    sha256,
    sidecar_index,
)
from target_condition import (
    JOINTS,
    PHASES,
    PLAN_FRAMES,
    WaypointPlanner,
    target_geometry,
)


def use_local_processor():
    build = processing.build_processor
    processing.build_processor = lambda name, kwargs: build(
        str(COSMOS) if name == "nvidia/Cosmos-Reason2-2B" else name, kwargs
    )


def collect(path):
    spec = load(path)
    if spec["coordinate_space"] != "normalized_input_frame":
        raise ValueError("Waypoints must be in the camera coordinate system of the input frame")
    processor = processing.Gr00tN1d7Processor.from_pretrained(
        BASELINE / "train/processor", local_files_only=True
    )
    processor.eval()
    tag = "new_embodiment"
    mods = processor.modality_configs[tag]
    keys = [key for key in mods["state"].modality_keys if key not in processor.tactile_state_keys]
    episodes = {(row["task"], row["source_episode"]): row for row in sidecar_index().values()}
    loaders = {split: LeRobotEpisodeLoader(DATA / split, mods) for split in ("train", "validation")}
    stacks = {split: [] for split in loaders}
    coverage = {split: set() for split in loaders}
    used = set()
    for entry in spec["episodes"]:
        identity = entry["task"], entry["episode"]
        meta = episodes[identity]
        split, merged = meta["split"], meta["merged_episode"]
        states = loaders[split]._load_parquet_data(merged)
        raw = {
            key: np.stack(states[f"state.{key}"]).astype(np.float32)
            for key in mods["state"].modality_keys
        }
        normalized = processor.state_action_processor.apply_state(state=raw, embodiment_tag=tag)
        state = torch.from_numpy(np.concatenate([normalized[key] for key in keys], -1)).float()
        if state.shape != (meta["frames"], JOINTS) or not torch.isfinite(state).all():
            raise ValueError(f"Invalid observation state for {identity}")
        for sample in entry["samples"]:
            if "anchor" in sample:
                anchors = [sample["anchor"]]
            elif sample.get("static_head_view_reviewed") is True:
                anchors = range(sample["start"], sample["stop"], sample.get("stride", 1))
            else:
                raise ValueError("Use explicit anchors, or verify a stationary head-camera range")
            events = sample["events"]
            if set(events) != set(PHASES):
                raise ValueError(
                    f"Expected all three phase slots for {identity}; use null for unknown"
                )
            last_event = -1
            for phase in PHASES:
                event = events[phase]
                if event is None:
                    continue
                if not last_event < event["frame"] < meta["frames"] or not all(
                    0 <= event[key] <= 1 for key in ("x", "y")
                ):
                    raise ValueError(f"Invalid {phase} event for {identity}")
                last_event = event["frame"]
            for anchor in anchors:
                if not 0 <= anchor < meta["frames"] or (*identity, anchor) in used:
                    raise ValueError(f"Invalid or duplicate anchor {identity}/{anchor}")
                used.add((*identity, anchor))
                features = condition_at(split, merged, anchor)
                if not features["yw_status"][0]:
                    continue
                geo = target_geometry(
                    torch.from_numpy(features["yw_mask"][None]),
                    torch.from_numpy(features["yw_status"][None]),
                )[0]
                coords = torch.zeros(3, 3)
                valid = torch.full((3,), -1.0)
                for index, phase in enumerate(PHASES):
                    event = events[phase]
                    if event is not None:
                        delay = event["frame"] - anchor
                        valid[index] = float(0 <= delay <= PLAN_FRAMES)
                        if valid[index]:
                            coords[index] = torch.tensor(
                                (event["x"], event["y"], delay / PLAN_FRAMES)
                            )
                stacks[split].append((geo, state[anchor], coords, valid))
                coverage[split].add(identity)
    for split, samples in stacks.items():
        if {item[0] for item in coverage[split]} != {905, 943}:
            raise ValueError(f"{split} must include reviewed right- and left-hand episodes")
        valid = torch.stack([row[-1] for row in samples])
        if not (valid == 1).any(0).all():
            raise ValueError(f"{split} lacks at least one visible positive per phase")
    batches = {
        split: TensorDataset(*(torch.stack(x) for x in zip(*rows)))
        for split, rows in stacks.items()
    }
    return spec, batches, {split: len(values) for split, values in coverage.items()}


def loss_terms(model, batch):
    geometry, state, truth, validity = batch
    pred, logits = model(geometry, state)
    known = validity >= 0
    valid = validity > 0
    phase_loss = (
        F.binary_cross_entropy_with_logits(logits[known], validity[known])
        if known.any()
        else logits.sum() * 0
    )
    coordinate_loss = (
        F.smooth_l1_loss(pred[valid], truth[valid], beta=0.05) if valid.any() else pred.sum() * 0
    )
    return phase_loss + coordinate_loss, pred, logits


def score(model, dataset):
    batch = dataset.tensors
    loss, pred, logits = loss_terms(model, batch)
    valid = batch[-1]
    error = (pred - batch[-2]).abs()
    metrics = {}
    for i, phase in enumerate(PHASES):
        samples = valid[:, i] > 0
        known = valid[:, i] >= 0
        predicted = logits[known, i] >= 0
        actual = valid[known, i].bool()
        metrics[phase] = {
            "positive_anchors": int(samples.sum()),
            "xy_mae_normalized": float(error[samples, i, :2].mean()),
            "timing_mae_frames": float(error[samples, i, 2].mean() * PLAN_FRAMES),
            "validity_precision": float((predicted & actual).sum() / predicted.sum().clamp_min(1)),
            "validity_recall": float((predicted & actual).sum() / actual.sum().clamp_min(1)),
        }
    return float(loss), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=WORK / "pilot_waypoints.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    if args.epochs <= 0 or args.output.exists():
        raise ValueError("Use positive epochs and a new output path")
    use_local_processor()
    spec, sets, coverage = collect(args.labels)
    torch.manual_seed(905943)
    model = WaypointPlanner()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    training = DataLoader(sets["train"], batch_size=64, shuffle=True)
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        for batch in training:
            optimizer.zero_grad()
            loss, _, _ = loss_terms(model, batch)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val, metrics = score(model, sets["validation"])
        if val < best:
            best, chosen_epoch = val, epoch + 1
            saved = {name: value.clone() for name, value in model.state_dict().items()}
            chosen_metrics = metrics
    manifest = {
        "scope": spec["scope"],
        "labels": str(args.labels.resolve()),
        "labels_sha256": sha256(args.labels),
        "targets_sha256": sha256(SIDE / "manifest.json"),
        "episodes": coverage,
        "anchors": {split: len(ds) for split, ds in sets.items()},
        "best_epoch": chosen_epoch,
        "validation_loss": best,
        "validation": chosen_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        torch.save({"state_dict": saved, "manifest": manifest}, out)
    (args.output.with_suffix(".json")).write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
