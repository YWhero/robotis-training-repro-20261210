#!/usr/bin/env python3
"""Validate the complete native two-rank DeepSpeed training checkpoint."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def validate(checkpoint, expected_step=4000, dataset=None):
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    assert state["global_step"] == expected_step, state["global_step"]
    assert state["max_steps"] == 20000, state["max_steps"]
    tag = (checkpoint / "latest").read_text().strip()
    assert tag == f"global_step{expected_step}", tag
    required = [
        "config.json", "processor_config.json", "statistics.json", "training_args.bin",
        "experiment_cfg/config.yaml", "rng_state_0.pth", "rng_state_1.pth", "scheduler.pt",
        f"{tag}/mp_rank_00_model_states.pt",
    ]
    for rank in (0, 1):
        alternatives = [
            f"{tag}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
            f"{tag}/zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
        ]
        existing = [name for name in alternatives if (checkpoint / name).is_file()]
        assert len(existing) == 1, f"Expected one optimizer shard for rank {rank}: {existing}"
        required.extend(existing)
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        required.extend(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        required.append("model.safetensors")
    for name in required:
        path = checkpoint / name
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty: {path}"
    print(f"Validated step-{expected_step} checkpoint with model, optimizer shards, scheduler, and both RNG states.")
    if dataset is not None:
        manifest = json.loads((checkpoint / "resume/dataset_manifest.json").read_text())
        for name, expected in manifest.items():
            path = dataset / name
            assert path.is_file() and path.stat().st_size == expected["size"], f"Dataset mismatch: {path}"
            hasher = hashlib.sha256()
            with path.open("rb") as stream:
                while block := stream.read(8 * 1024 * 1024):
                    hasher.update(block)
            assert hasher.hexdigest() == expected["sha256"], f"Dataset SHA-256 mismatch: {path}"
        print(f"Validated all {len(manifest)} dataset files against their SHA-256 hashes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    validate(args.checkpoint, dataset=args.dataset)
