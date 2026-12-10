#!/usr/bin/env python3
"""Package and publish only a fully saved step-4000 recovery checkpoint."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi


WORKSPACE = Path("/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace")
REPO_ID = "RobotisSW/Groot-n17-PaperTowelRoll-Tasks726-729-RightArmOnly-Filtered"


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(16 * 1024 * 1024):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args()
    checkpoint = options.output_dir / "checkpoint-4000"
    sys.path.insert(0, str(WORKSPACE / "resume_4000"))
    from validate_resume_checkpoint import validate

    validate(checkpoint)
    for rank in (0, 1):
        marker = json.loads((options.output_dir / f"stopped-rank-{rank}.json").read_text())
        assert marker["global_step"] == 4000, marker
    shutil.copytree(
        WORKSPACE / "resume_4000", checkpoint / "resume", dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (checkpoint / "README.md").write_text(
        "---\nbase_model: nvidia/GR00T-N1.7-3B\nlibrary_name: transformers\n"
        "tags:\n- gr00t\n- robotics\n- robotis\n---\n\n"
        f"# {REPO_ID.split('/', 1)[1]}\n\n"
        "Full resumable training checkpoint at optimizer step **4,000**. "
        "The original cosine scheduler horizon is **20,000** steps.\n\n"
        "Inputs: cam_left_head, cam_left_wrist, cam_right_wrist; arm_left and arm_right state. "
        "Output: arm_right only, 24-step action horizon. Effective global batch size: 96.\n\n"
        "This checkpoint was produced by a recovery run from nvidia/GR00T-N1.7-3B with the "
        "same filtered Tasks 726–729 dataset and original hyperparameters. The preceding "
        "run terminated at step 3,836 during an attempted live stop-control change, before "
        "its first scheduled checkpoint; those unsaved states were not recovered.\n\n"
        "The model weights, both native DeepSpeed ZeRO-2 optimizer shards, scheduler, "
        "trainer state, and both rank RNG states are included. Native optimizer-state "
        "resume requires **2 GPU ranks**. See [resume/RESUME.md](resume/RESUME.md) for "
        "download, environment setup, dataset transfer, and launch instructions.\n\n"
        "The training dataset is not included in this public model repository.\n",
        encoding="utf-8",
    )
    manifest = {
        str(path.relative_to(checkpoint)): {"size": path.stat().st_size, "sha256": digest(path)}
        for path in sorted(checkpoint.rglob("*"))
        if path.is_file() and ".cache" not in path.parts and "__pycache__" not in path.parts
        and path.suffix != ".pyc" and path.name != "resume_manifest.json"
    }
    manifest_path = checkpoint / "resume_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    api = HfApi()
    assert api.whoami()["name"].lower() == "robotissw"
    api.create_repo(REPO_ID, repo_type="model", private=False, exist_ok=True)
    info = api.model_info(REPO_ID)
    assert not info.private, "Repository must be public"
    for attempt in range(1, 6):
        try:
            print(f"Uploading complete checkpoint, attempt {attempt}/5.", flush=True)
            commit = api.upload_folder(
                repo_id=REPO_ID, folder_path=checkpoint,
                ignore_patterns=["**/.cache/**", "**/__pycache__/**", "*.pyc"],
                commit_message="Publish full resumable recovery checkpoint at step 4000",
            )
            info = api.model_info(REPO_ID, revision=commit.oid, files_metadata=True)
            remote = {item.rfilename: item for item in info.siblings}
            for name, item in manifest.items():
                assert name in remote, f"Remote file missing: {name}"
                assert remote[name].size == item["size"], f"Remote size mismatch: {name}"
                lfs = remote[name].lfs
                if lfs is not None:
                    assert lfs.sha256 == item["sha256"], f"Remote hash mismatch: {name}"
            assert not info.private
            record = {
                "repo_id": REPO_ID, "repo_revision": info.sha, "private": False,
                "global_step": 4000, "original_scheduler_max_steps": 20000,
                "checkpoint": str(checkpoint), "file_count": len(manifest),
                "total_bytes": sum(item["size"] for item in manifest.values()),
                "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                "verification": "All file sizes and LFS SHA-256 hashes verified at immutable revision",
                "recovery_run": True,
            }
            marker = WORKSPACE / "logs/groot_n17_726_729_step4000_hf_verified.json"
            marker.write_text(json.dumps(record, indent=2) + "\n")
            print(f"Public upload verified: https://huggingface.co/{REPO_ID}/tree/{info.sha}", flush=True)
            return
        except Exception as error:
            print(f"Upload failed: {type(error).__name__}: {error}", flush=True)
            if attempt == 5:
                raise
            time.sleep(min(30 * attempt, 60))


if __name__ == "__main__":
    main()
