#!/usr/bin/env python3
"""Opt-in, pinned pretrained-model restoration. No datasets or trained checkpoints."""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

ALLOWED = {"base": "nvidia/GR00T-N1.7-3B", "cosmos": "nvidia/Cosmos-Reason2-2B"}


def checked(root, path):
    path = Path(path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected a relative path inside hero.")
    result = root / path
    if not result.resolve().is_relative_to(root):
        raise ValueError(f"Path escapes hero: {result}")
    return result


def file_hash(path, algorithm):
    result = hashlib.new(algorithm)
    if algorithm == "sha1":
        result.update(b"blob " + str(path.stat().st_size).encode() + b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--roles", default="base,cosmos")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--reuse-hf-cache", type=Path,
                        help="Read an existing HF hub cache; copy verified pinned files into hero.")
    args = parser.parse_args()
    root = Path(args.target_root).resolve()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    roles = args.roles.split(",")
    if not roles or any(role not in ALLOWED for role in roles):
        parser.error("Only base and cosmos pretrained models are supported.")
    entries = manifest.get("model_downloads", []) + manifest.get("deferred_model_downloads", [])
    selected = []
    for role in roles:
        entry = next((entry for entry in entries if entry.get("role") == role), None)
        if entry is None or entry["repo_id"] != ALLOWED[role] or entry.get("repo_type", "model") != "model":
            raise ValueError(f"Missing or unexpected official pretrained recipe: {role}")
        if not re.fullmatch("[0-9a-f]{40}", entry["revision"]):
            raise ValueError("Model downloads require an immutable full revision.")
        for item in entry["files"]:
            checked(root, item["remote_path"])
        selected.append(entry)
        print(f"{'DOWNLOAD' if args.execute else 'PLAN'} {entry['repo_id']}@{entry['revision']} ({len(entry['files'])} files, {entry['total_bytes']} bytes)")
    if not args.execute:
        return 0
    # Set before importing huggingface_hub, which reads these variables on import.
    for key, relative in {"HF_HOME": ".cache/huggingface", "HF_HUB_CACHE": ".cache/huggingface/hub",
                          "HUGGINGFACE_HUB_CACHE": ".cache/huggingface/hub", "HF_XET_CACHE": ".cache/huggingface/xet",
                          "TMPDIR": "tmp"}.items():
        os.environ[key] = str(checked(root, relative))
        checked(root, relative).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["HF_ENDPOINT"] = "https://huggingface.co"
    from huggingface_hub import HfApi, snapshot_download
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    restored = {}
    for entry in selected:
        role, revision = entry["role"], entry["revision"]
        repo = entry["repo_id"]
        metadata = api.model_info(repo, revision=revision, files_metadata=True)
        if metadata.sha != revision:
            raise ValueError(f"Hub revision differs for {repo}.")
        siblings = {item.rfilename: item for item in metadata.siblings}
        files = [item["remote_path"] for item in entry["files"]]
        if args.reuse_hf_cache and role == "cosmos":
            cache_name = "models--" + repo.replace("/", "--")
            source = args.reuse_hf_cache / cache_name / "snapshots" / revision
            destination = checked(root, f".cache/huggingface/hub/{cache_name}/snapshots/{revision}")
            for item in entry["files"]:
                incoming = source / item["remote_path"]
                if not incoming.is_file():
                    continue
                sibling = siblings[item["remote_path"]]
                expected = item.get("sha256") or (sibling.lfs.sha256 if sibling.lfs else None)
                algorithm = "sha256" if expected else "sha1"
                expected = expected or sibling.blob_id
                if incoming.stat().st_size != item["size"] or file_hash(incoming, algorithm) != expected:
                    raise ValueError(f"Shared cached file differs from pinned source: {incoming}")
                target = checked(root, str((destination / item["remote_path"]).relative_to(root)))
                if target.exists():
                    if file_hash(target, algorithm) != expected:
                        raise ValueError(f"Existing destination differs: {target}")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(incoming, target)
            print(f"Reused verified read-only cache: {source}", flush=True)
        if role == "base":
            local = checked(root, "models/GR00T-N1.7-3B")
            snapshot = Path(snapshot_download(repo, revision=revision, allow_patterns=files,
                                             local_dir=local, cache_dir=os.environ["HF_HUB_CACHE"], token=token))
        else:
            snapshot = Path(snapshot_download(repo, revision=revision, allow_patterns=files,
                                             cache_dir=os.environ["HF_HUB_CACHE"], token=token))
        for item in entry["files"]:
            target = snapshot / item["remote_path"]
            if not target.resolve().is_relative_to(root):
                raise ValueError("Downloaded model path escapes hero.")
            sibling = siblings.get(item["remote_path"])
            if sibling is None or target.stat().st_size != item["size"]:
                raise ValueError(f"Model file missing or wrong size: {target}")
            expected = item.get("sha256")
            if not expected and sibling.lfs:
                expected = sibling.lfs.sha256
            algorithm = "sha256" if expected else "sha1"
            expected = expected or sibling.blob_id
            if not expected or file_hash(target, algorithm) != expected:
                raise ValueError(f"Model content hash differs: {target}")
        if role == "cosmos":
            # Model code calls the HF identifier without revision. Bind its local
            # main cache reference to the verified immutable snapshot for offline use.
            reference = checked(root, ".cache/huggingface/hub/models--nvidia--Cosmos-Reason2-2B/refs/main")
            reference.parent.mkdir(parents=True, exist_ok=True)
            reference.write_text(revision, encoding="utf-8")
            alias = checked(root, "models/Cosmos-Reason2-2B")
            if alias.exists() or alias.is_symlink():
                if not alias.is_symlink() or alias.resolve() != snapshot.resolve():
                    raise ValueError(f"An unrelated Cosmos model directory or alias already exists: {alias}")
            else:
                alias.parent.mkdir(parents=True, exist_ok=True)
                alias.symlink_to(os.path.relpath(snapshot, alias.parent), target_is_directory=True)
        restored[role] = {"repo_id": repo, "revision": revision, "path": str(snapshot),
                          "verified_file_count": len(files)}
        if role == "cosmos":
            restored[role]["training_path"] = str(alias)
        print(f"VERIFIED {role}: {snapshot}")
    report = checked(root, "logs/pretrained_models_restored.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(restored, indent=2) + "\n", encoding="utf-8")
    print("Use HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 when launching against these pinned local resources.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        # HF exceptions can contain request details; report type without credentials.
        print(f"ERROR ({type(error).__name__}): pinned pretrained restoration failed. Verify available space, manifest hashes, network access and HF_TOKEN/account access for gated models.")
        raise SystemExit(1)
