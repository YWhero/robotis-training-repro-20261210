#!/usr/bin/env python3
"""Validate and upload a completed standalone GR00T checkpoint to Hugging Face."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import time
from pathlib import Path

from huggingface_hub import HfApi


CAMERA_KEYS = ("cam_left_head", "cam_left_wrist", "cam_right_wrist")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--modality-json", type=Path, required=True)
    parser.add_argument("--check-auth", action="store_true")
    parser.add_argument("--verified-marker", type=Path)
    parser.add_argument("--check-verified-marker", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_3cam(dataset: Path, modality_json: Path) -> None:
    expected = load_json(modality_json)
    actual = load_json(dataset / "meta/modality.json")
    expected_video = expected.get("video", {})
    actual_video = actual.get("video", {})
    if tuple(expected_video) != CAMERA_KEYS or tuple(actual_video) != CAMERA_KEYS:
        raise RuntimeError(
            f"3-camera contract mismatch: expected {CAMERA_KEYS}, "
            f"configured={tuple(expected_video)}, dataset={tuple(actual_video)}"
        )
    if actual != expected:
        raise RuntimeError("Dataset modality.json differs from the pinned 3-camera modality.json")


def validate_checkpoint(checkpoint: Path, max_steps: int) -> list[Path]:
    state_path = checkpoint / "trainer_state.json"
    if not state_path.is_file():
        raise RuntimeError(f"Missing trainer state: {state_path}")
    state = load_json(state_path)
    if state.get("global_step") != max_steps:
        raise RuntimeError(
            f"Checkpoint global_step is {state.get('global_step')}, expected {max_steps}"
        )

    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.is_file():
        shard_names = sorted(set(load_json(index_path)["weight_map"].values()))
        shards = [checkpoint / name for name in shard_names]
    else:
        shards = [checkpoint / "model.safetensors"]
    missing = [str(path) for path in shards if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing or empty model shard(s): {missing}")

    required = (
        checkpoint / "config.json",
        checkpoint / "processor_config.json",
        checkpoint / "statistics.json",
        checkpoint / "experiment_cfg" / "config.yaml",
    )
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing standalone checkpoint metadata: {missing}")
    return shards


def write_model_card(checkpoint: Path, repo_id: str, dataset: Path, max_steps: int) -> None:
    card = f"""---
base_model: nvidia/GR00T-N1.7-3B
library_name: transformers
tags:
- gr00t
- robotics
- robotis
---

# {repo_id.split('/', 1)[-1]}

GR00T N1.7 fine-tune produced after {max_steps:,} training steps.

## Modality contract

- Video input (3 cameras): `cam_left_head`, `cam_left_wrist`, `cam_right_wrist`
- State input: `arm_left`, `arm_right`
- Action output: `arm_right` only, with a 24-step action horizon
- The left arm is held at its fixed pose by the robot-side control loop.

Training dataset: `{dataset}`
"""
    (checkpoint / "README.md").write_text(card, encoding="utf-8")


def verify_remote(api: HfApi, repo_id: str, checkpoint: Path):
    info = api.model_info(repo_id, files_metadata=True)
    remote = {item.rfilename: item.size for item in info.siblings}
    local = {
        str(path.relative_to(checkpoint)): path.stat().st_size
        for path in checkpoint.rglob("*")
        if path.is_file()
    }
    missing = sorted(set(local) - set(remote))
    mismatched = sorted(
        name for name, size in local.items() if remote.get(name) not in (None, size)
    )
    if missing or mismatched:
        raise RuntimeError(
            f"Remote verification failed; missing={missing}, size_mismatch={mismatched}"
        )
    return info


def write_verified_marker(path: Path, repo_id: str, max_steps: int, revision: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "repo_id": repo_id,
                "repo_revision": revision,
                "max_steps": max_steps,
                "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                "verification": "complete local/remote file manifest and size match",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def check_verified_marker(api: HfApi, path: Path, repo_id: str, max_steps: int) -> None:
    if not path.is_file():
        raise RuntimeError(f"Verified-upload marker is missing: {path}")
    marker = load_json(path)
    if marker.get("repo_id") != repo_id or marker.get("max_steps") != max_steps:
        raise RuntimeError("Verified-upload marker does not match this training run")
    info = api.model_info(repo_id, files_metadata=True)
    if info.sha != marker.get("repo_revision"):
        raise RuntimeError(
            f"Remote revision changed: marker={marker.get('repo_revision')}, remote={info.sha}"
        )
    names = {item.rfilename for item in info.siblings}
    required = {
        "README.md",
        "config.json",
        "model.safetensors.index.json",
        "processor_config.json",
        "statistics.json",
        "trainer_state.json",
        "experiment_cfg/config.yaml",
    }
    missing = sorted(required - names)
    if missing:
        raise RuntimeError(f"Verified Hugging Face revision is missing required files: {missing}")
    print(f"Verified-upload marker matches immutable remote revision {info.sha}.")


def main() -> None:
    args = parse_args()
    api = HfApi()
    identity = api.whoami()
    owner = args.repo_id.split("/", 1)[0]
    allowed = {identity.get("name"), *(org.get("name") for org in identity.get("orgs", []))}
    if owner not in allowed:
        raise RuntimeError(f"Authenticated identity cannot upload to owner {owner!r}")
    if args.check_auth:
        print(f"Authenticated as {identity.get('name')}; upload owner {owner} is allowed.")
        return

    validate_3cam(args.dataset, args.modality_json)
    if args.check_verified_marker:
        if args.verified_marker is None:
            raise RuntimeError("--check-verified-marker requires --verified-marker")
        check_verified_marker(api, args.verified_marker, args.repo_id, args.max_steps)
        return

    checkpoint = args.output_dir / f"checkpoint-{args.max_steps}"
    shards = validate_checkpoint(checkpoint, args.max_steps)
    write_model_card(checkpoint, args.repo_id, args.dataset, args.max_steps)
    total_bytes = sum(path.stat().st_size for path in checkpoint.rglob("*") if path.is_file())
    print(
        f"Uploading standalone checkpoint {checkpoint} to {args.repo_id} "
        f"({len(shards)} model shards, {total_bytes} bytes).",
        flush=True,
    )

    delays = (0, 30, 60, 120, 240)
    last_error: Exception | None = None
    for attempt, delay in enumerate(delays, start=1):
        if delay:
            print(f"Retrying upload in {delay} seconds.", flush=True)
            time.sleep(delay)
        try:
            api.create_repo(args.repo_id, repo_type="model", private=False, exist_ok=True)
            result = api.upload_folder(
                repo_id=args.repo_id,
                repo_type="model",
                folder_path=checkpoint,
                commit_message=f"Upload completed GR00T checkpoint at step {args.max_steps}",
            )
            info = verify_remote(api, args.repo_id, checkpoint)
            if args.verified_marker is not None:
                write_verified_marker(
                    args.verified_marker, args.repo_id, args.max_steps, str(info.sha)
                )
            print(f"Upload verified: {result.repo_url}", flush=True)
            return
        except Exception as exc:  # network/service errors are retried as a unit
            last_error = exc
            print(f"Upload attempt {attempt}/{len(delays)} failed: {exc}", flush=True)
    raise RuntimeError(f"Hugging Face upload failed after {len(delays)} attempts") from last_error


if __name__ == "__main__":
    main()
