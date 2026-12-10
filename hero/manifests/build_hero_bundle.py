#!/usr/bin/env python3
"""Build the local, reviewable hero migration bundle without network access."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import tarfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

PLAN_ROOT = Path(__file__).resolve().parent
MODEL_SUFFIXES = {".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".onnx"}
DATA_SUFFIXES = {".parquet", ".arrow", ".npy", ".npz", ".h5", ".hdf5"}
SOURCE_SUFFIXES = {".py", ".sh", ".json", ".yaml", ".yml", ".toml", ".txt", ".md"}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load(name: str):
    return json.loads((PLAN_ROOT / name).read_text())


def matches(relative: str, pattern: str) -> bool:
    return fnmatch.fnmatchcase(relative, pattern) or (
        pattern.startswith("**/") and fnmatch.fnmatchcase(relative, pattern[3:])
    )


def excluded(group: dict, relative: str) -> bool:
    return relative.split("/", 1)[0] in group.get("exclude_top_level", []) or any(
        matches(relative, pattern) for pattern in group.get("exclude_patterns", [])
    )


def stage_file(source: Path, destination: Path, expected: str | None = None) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Only explicit regular files can enter the payload: {source}")
    if expected and digest(source) != expected:
        raise ValueError(f"Recorded source hash changed: {source}")
    if source.suffix.lower() in MODEL_SUFFIXES | DATA_SUFFIXES:
        raise ValueError(f"Excluded data/model payload: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if source.suffix == ".sh" or os.access(source, os.X_OK):
        destination.chmod(destination.stat().st_mode | 0o100)


def original_snapshot(source: Path, relative_target: str, hero: Path) -> None:
    if source.suffix.lower() in SOURCE_SUFFIXES:
        stage_file(source, hero / "originals" / relative_target)


def rebase_helper_sources(hero: Path) -> list[str]:
    """Rebase absolute helper paths; explicit portable training overlays follow."""
    changes = []
    replacements = {
        "/root/Isaac-GR00T/.venv": "HERO_ROOT_PLACEHOLDER/Isaac-GR00T/.venv",
        "/root/grootn1.7_tune/Isaac-GR00T": "HERO_ROOT_PLACEHOLDER/grootn1.7_tune/Isaac-GR00T",
        "/root/Isaac-GR00T": "HERO_ROOT_PLACEHOLDER/Isaac-GR00T",
        "/root/groot_workspace": "HERO_ROOT_PLACEHOLDER/groot_workspace",
        "/root/grootn1.7_tune": "HERO_ROOT_PLACEHOLDER/grootn1.7_tune",
        "/root/.cache/huggingface": "HERO_ROOT_PLACEHOLDER/.cache/huggingface",
        "/root/.cache/uv": "HERO_ROOT_PLACEHOLDER/.cache/uv",
        "/root/miniconda3/envs/groot-n17": "HERO_ROOT_PLACEHOLDER/runtimes/python310",
    }
    target_root = load("transfer_manifest.json")["target_root"]
    for directory in [hero / "groot_workspace", hero / "grootn1.7_tune"]:
        for path in sorted(directory.rglob("*")):
            relative = path.relative_to(hero).as_posix()
            if not path.is_file() or path.suffix not in {".py", ".sh"}:
                continue
            # Snapshot YAMLs/logs and archived queue/upload/recovery automation are
            # deliberately not turned into executable migration operations.
            if "training_config_snapshots" in path.parts:
                continue
            text = path.read_text()
            updated = text
            for before, after in replacements.items():
                updated = updated.replace(before, after)
            updated = updated.replace("HERO_ROOT_PLACEHOLDER", target_root)
            if updated != text:
                path.write_text(updated)
                changes.append(relative)
    return changes


def build(output: Path, archive: bool) -> dict:
    transfer = load("transfer_manifest.json")
    environment = load("environment_rebuild_manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    hero = output / "hero"
    if hero.exists():
        raise ValueError(f"Refusing to overwrite an existing bundle directory: {hero}")
    hero.mkdir()
    for group in transfer["directory_groups"]:
        source_root = Path(group["source"])
        for current, directories, files in os.walk(source_root, followlinks=False):
            directories[:] = [
                name
                for name in directories
                if not excluded(
                    group, (Path(current) / name).relative_to(source_root).as_posix()
                    + "/__directory_probe__"
                )
            ]
            for name in files:
                source = Path(current) / name
                relative = source.relative_to(source_root).as_posix()
                if excluded(group, relative):
                    continue
                target = (Path(group["target_relative_directory"]) / relative).as_posix()
                stage_file(source, hero / target)
                # Public source trees have been excluded from the groups entirely.
                original_snapshot(source, target, hero)

    for record in transfer["local_training_setup_files"]:
        source = Path(record["source"])
        target = record["target_relative_path"]
        stage_file(source, hero / target, record["sha256"])
        original_snapshot(source, target, hero)

    for record in transfer["public_source_local_overrides"] + transfer["tune_source_local_overrides"]:
        stage_file(Path(record["source"]), hero / record["payload_relative_path"], record["sha256"])
    for record in environment["must_transfer_local_patches"]:
        stage_file(Path(record["source"]), hero / record["payload_relative_path"], record["patched_sha256"])

    rebased = rebase_helper_sources(hero)
    for directory, prefix in [("runtime_templates", ""), ("restore_tools", "restore_tools")]:
        source_root = PLAN_ROOT / directory
        if not source_root.exists():
            raise ValueError(f"Required bundle tooling is missing: {source_root}")
        for source in sorted(source_root.rglob("*")):
            if source.is_file() and "__pycache__" not in source.parts and source.suffix != ".pyc":
                relative = source.relative_to(source_root)
                stage_file(source, hero / prefix / relative)
    for name in ["RESTORE_GUIDE.txt", "verify_hero.py", "upload_hero_from_local.sh"]:
        stage_file(PLAN_ROOT / name, hero / name)
    for name in ["transfer_manifest.json", "download_manifest.json", "environment_rebuild_manifest.json", "training_setup_inventory.json", "public_source_audit.json"]:
        stage_file(PLAN_ROOT / name, hero / "manifests" / name)
    stage_file(Path(__file__), hero / "manifests" / "build_hero_bundle.py")

    transfer["status"] = "Local hero migration bundle prepared and verified. Destination creation/transfer must run on the user's local PC; destination installation/download/GPU training have not been performed."
    transfer["bundle_delivery"] = {
        "method": "local PC relay",
        "host": "59.150.32.1",
        "user": "k_humanoid_3",
        "port": 34302,
        "local_key_path": "/home/hero/projects/Robotis_key",
        "local_transfer_script": "upload_hero_from_local.sh",
        "private_key_transferred": False,
    }
    transfer["updated_at_kst"] = datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
    transfer["approximate_budget_gib"].pop("status", None)
    transfer["approximate_budget_gib"]["active_model_downloads"] = 2
    transfer["approximate_budget_gib"]["separate_pretrained_download_gib"] = 10.99
    transfer["approximate_budget_gib"]["estimate_basis"] = "Exact sum of delivered files before payload_inventory.json; environment/model/source downloads and install/cache overhead are additional."
    # Stabilize the tiny self-referential byte count before hashing this manifest.
    transfer_destination = hero / "manifests" / "transfer_manifest.json"
    for _ in range(10):
        transfer_destination.write_text(json.dumps(transfer, ensure_ascii=False, indent=2) + "\n")
        total = sum(path.stat().st_size for path in hero.rglob("*") if path.is_file())
        if transfer["approximate_budget_gib"]["direct_transfer_logical_bytes"] == total:
            break
        transfer["approximate_budget_gib"]["direct_transfer_logical_bytes"] = total
        transfer["approximate_budget_gib"]["direct_transfer"] = round(total / 2**30, 6)
    else:
        raise ValueError("Bundle byte count did not stabilize")
    (PLAN_ROOT / "transfer_manifest.json").write_text(transfer_destination.read_text())

    records = []
    for path in sorted(hero.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Payload unexpectedly contains a symlink: {path}")
        if path.is_file():
            records.append({
                "path": path.relative_to(hero).as_posix(),
                "size": path.stat().st_size,
                "sha256": digest(path),
            })
    inventory = {
        "schema_version": 1,
        "created_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "target_root": transfer["target_root"],
        "file_count": len(records),
        "logical_bytes": sum(record["size"] for record in records),
        "files": records,
        "rebased_helper_sources": rebased,
        "excluded": "No datasets, checkpoint/model payloads, complete public source baseline, environment directories, credentials or GPU/install caches.",
        "note": "This hashes the delivered setup, originals, patches, logs and analysis, not files later downloaded/installed/generated on the target.",
    }
    (hero / "payload_inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n")
    result = {"directory": str(hero), "file_count": len(records), "logical_bytes": inventory["logical_bytes"]}
    if archive:
        archive_path = output / "hero_setup_20261002.tar.gz"
        if archive_path.exists():
            raise ValueError(f"Refusing to overwrite existing archive: {archive_path}")
        with tarfile.open(archive_path, "w:gz", compresslevel=3) as stream:
            stream.add(hero, arcname="hero", recursive=True)
        checksum = digest(archive_path)
        (output / (archive_path.name + ".sha256")).write_text(checksum + "  " + archive_path.name + "\n")
        result.update(archive=str(archive_path), archive_bytes=archive_path.stat().st_size, archive_sha256=checksum)
    (output / "build_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PLAN_ROOT / "artifacts")
    parser.add_argument("--no-archive", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.output.resolve(), not arguments.no_archive), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
