#!/usr/bin/env python3
"""Fail fast unless a Stage-1 checkpoint contains the expected visual blocks."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--first-block", type=int, default=12)
    parser.add_argument("--last-block", type=int, default=24)
    parser.add_argument("--stability-seconds", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Stage-1 checkpoint not found: {checkpoint_path}")

    first_stat = checkpoint_path.stat()
    if args.stability_seconds > 0:
        time.sleep(args.stability_seconds)
    second_stat = checkpoint_path.stat()
    if (first_stat.st_size, first_stat.st_mtime_ns) != (
        second_stat.st_size,
        second_stat.st_mtime_ns,
    ):
        raise RuntimeError(
            "Stage-1 checkpoint is still changing; wait for the transfer to finish: "
            f"{checkpoint_path}"
        )

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
    except Exception as error:
        raise RuntimeError(
            f"Stage-1 checkpoint cannot be loaded (incomplete or invalid): {checkpoint_path}"
        ) from error

    if checkpoint.get("stage") != "grounding_stage1":
        raise RuntimeError(
            f"Expected stage='grounding_stage1', got {checkpoint.get('stage')!r}"
        )

    expected_numbers = list(range(args.first_block, args.last_block + 1))
    expected_indices = [number - 1 for number in expected_numbers]
    if checkpoint.get("visual_block_numbers") != expected_numbers:
        raise RuntimeError(
            "Unexpected visual block numbers: "
            f"{checkpoint.get('visual_block_numbers')}; expected {expected_numbers}"
        )
    if checkpoint.get("visual_block_indices") != expected_indices:
        raise RuntimeError(
            "Unexpected visual block indices: "
            f"{checkpoint.get('visual_block_indices')}; expected {expected_indices}"
        )

    visual_state = checkpoint.get("visual_state_dict")
    if not isinstance(visual_state, dict) or not visual_state:
        raise RuntimeError("Checkpoint has no non-empty visual_state_dict")

    tensor_counts = {index: 0 for index in expected_indices}
    tensor_elements = 0
    for key, value in visual_state.items():
        parts = key.split(".")
        if len(parts) < 4 or parts[:2] != ["visual", "blocks"]:
            raise RuntimeError(f"Unexpected Stage-1 tensor key: {key}")
        try:
            block_index = int(parts[2])
        except ValueError as error:
            raise RuntimeError(f"Invalid visual block index in key: {key}") from error
        if block_index not in tensor_counts:
            raise RuntimeError(f"Tensor belongs to an unexpected visual block: {key}")
        if not torch.is_tensor(value):
            raise RuntimeError(f"Visual state value is not a tensor: {key}")
        tensor_counts[block_index] += 1
        tensor_elements += value.numel()

    empty_blocks = [index + 1 for index, count in tensor_counts.items() if count == 0]
    if empty_blocks:
        raise RuntimeError(f"No tensors found for visual blocks: {empty_blocks}")

    print(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "size_bytes": second_stat.st_size,
                "stage": checkpoint["stage"],
                "step": checkpoint.get("step"),
                "visual_block_numbers": expected_numbers,
                "visual_tensor_count": len(visual_state),
                "visual_tensor_elements": tensor_elements,
                "status": "valid",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
