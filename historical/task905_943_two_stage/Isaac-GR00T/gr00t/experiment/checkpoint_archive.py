"""Archive completed checkpoints to HF, verify every file, then keep the latest locally.

Called synchronously after CheckpointFormatCallback finishes, never by a directory
watcher. Failures propagate to the trainer before another training step or cleanup.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat

from huggingface_hub import HfApi
from huggingface_hub.errors import EntryNotFoundError
from huggingface_hub.utils import get_stored_tokens


def archive_api():
    repo = os.environ["HF_CHECKPOINT_REPO"]
    if len(repo.split("/")) != 2:
        raise ValueError("HF_CHECKPOINT_REPO must be owner/repository")
    label = os.environ.get("HF_CHECKPOINT_TOKEN_NAME")
    token = get_stored_tokens()[label] if label else None
    api = HfApi(endpoint="https://huggingface.co", token=token)
    if api.whoami()["name"] != repo.split("/")[0]:
        raise ValueError("Checkpoint repository owner must match the selected HF account")
    api.repo_info(repo, repo_type="model")  # Never create/change repository visibility here.
    return api


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def fingerprint(path):
    before = path.stat()
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(b"blob " + str(before.st_size).encode() + b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha256.update(chunk)
            blob.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"File changed while hashing: {path}")
    return {"size": before.st_size, "sha256": sha256.hexdigest(), "git_blob": blob.hexdigest()}


def inventory(folder):
    result = {}
    for path in sorted(folder.rglob("*")):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"Archive refuses symlinks/special files: {path}")
        result[path.relative_to(folder).as_posix()] = fingerprint(path)
    return result


def remote_files(api, repo, prefix, revision):
    try:
        return {
            item.path[len(prefix) + 1:]: item
            for item in api.list_repo_tree(
                repo, path_in_repo=prefix, repo_type="model", revision=revision, recursive=True
            )
            if hasattr(item, "blob_id")
        }
    except EntryNotFoundError:
        return {}


def verify_remote(api, repo, prefix, revision, expected):
    remote = remote_files(api, repo, prefix, revision)
    if set(remote) != set(expected):
        raise RuntimeError(f"Remote file set mismatch: {prefix}@{revision}")
    for name, local in expected.items():
        item = remote[name]
        digest = item.lfs.sha256 if item.lfs else item.blob_id
        wanted = local["sha256"] if item.lfs else local["git_blob"]
        if item.size != local["size"] or digest != wanted:
            raise RuntimeError(f"Remote size/hash mismatch: {prefix}/{name}")


def validate_checkpoint(folder, step):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Not a regular checkpoint directory: {folder}")
    for path in folder.rglob("*"):
        mode = path.lstat().st_mode
        if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError(f"Archive refuses symlinks/special files: {path}")
    required = {
        "config.json", "processor_config.json", "statistics.json", "embodiment_id.json",
        "optimizer.pt", "scheduler.pt", "trainer_state.json",
    }
    missing = required - {p.name for p in folder.iterdir() if p.is_file()}
    if missing or not list(folder.glob("rng_state*.pth")):
        raise ValueError(f"Incomplete resumable checkpoint: {folder}; missing {missing}")
    if json.loads((folder / "trainer_state.json").read_text())["global_step"] != step:
        raise ValueError(f"Checkpoint step mismatch: {folder}")
    index = folder / "model.safetensors.index.json"
    weights = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not weights or any(Path(name).name != name or not (folder / name).is_file() for name in weights):
        raise ValueError(f"Missing/invalid model weight shards: {folder}")


def archive_checkpoints(run_dir, step, *, api=None, repo=None):
    """Upload all completed checkpoints through step; delete only verified older ones.

    The latest checkpoint always remains, including the final vision checkpoint
    required by extract_vlm.py. Re-entering after an interrupted upload is safe.
    """
    run = Path(run_dir)
    if run.is_symlink():
        raise ValueError("Archive refuses a symlinked run directory")
    run = run.resolve()
    repo = repo or os.environ["HF_CHECKPOINT_REPO"]
    api = api or archive_api()
    folders = sorted(
        (p for p in run.glob("checkpoint-*") if re.fullmatch(r"checkpoint-\d+", p.name)),
        key=lambda p: int(p.name.split("-")[1]),
    )
    if not folders or int(folders[-1].name.split("-")[1]) != step:
        raise ValueError("Archive must run on the newest completed checkpoint")
    receipts = run / "hf_archive"
    if receipts.is_symlink():
        raise ValueError("Archive refuses a symlinked receipt directory")
    receipts.mkdir(exist_ok=True)
    verified = []
    for folder in folders:
        checkpoint_step = int(folder.name.split("-")[1])
        validate_checkpoint(folder, checkpoint_step)
        receipt_path = receipts / f"{folder.name}.json"
        prefix = f"{run.name}/{folder.name}"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if (receipt.get("status"), receipt.get("repo_id"), receipt.get("path_in_repo")) != (
                "verified", repo, prefix
            ):
                raise ValueError(f"Archive receipt destination/status mismatch: {receipt_path}")
            expected = inventory(folder)
            if expected != receipt["files"]:
                raise RuntimeError(f"Checkpoint changed after verification: {folder}")
            verify_remote(api, repo, prefix, receipt["revision"], expected)
        else:
            manifest = run / "run_manifest.json"
            if not manifest.is_file() or manifest.is_symlink():
                raise ValueError("Missing regular run_manifest.json")
            shutil.copy2(manifest, folder / "run_manifest.json")
            expected = inventory(folder)
            expected.pop("archive_manifest.json", None)
            expected.pop("archive_manifest.json.tmp", None)  # Interrupted atomic write, replaced below.
            write_json(folder / "archive_manifest.json", {
                "repo_id": repo, "path_in_repo": prefix, "step": checkpoint_step, "files": expected,
            })
            expected = inventory(folder)
            head = api.repo_info(repo, repo_type="model").sha
            if remote_files(api, repo, prefix, head):
                # An interrupted client may have committed successfully. Reuse an
                # exact match; never overwrite an existing different checkpoint.
                verify_remote(api, repo, prefix, head, expected)
                revision = head
            else:
                print(f"[HF archive] uploading {prefix} ({sum(v['size'] for v in expected.values()) / 2**30:.2f} GiB)", flush=True)
                commit = api.upload_folder(
                    repo_id=repo, repo_type="model", folder_path=folder, path_in_repo=prefix,
                    allow_patterns=list(expected), parent_commit=head,
                    commit_message=f"Archive {prefix} with resume state and checksums",
                )
                revision = commit.oid
            verify_remote(api, repo, prefix, revision, expected)
            if inventory(folder) != expected:
                raise RuntimeError(f"Checkpoint changed during upload: {folder}")
            receipt = {
                "status": "verified", "repo_id": repo, "path_in_repo": prefix,
                "revision": revision, "files": expected,
                "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            write_json(receipt_path, receipt)
            print(f"[HF archive] verified {prefix}@{revision}", flush=True)
        verified.append((folder, receipt_path, receipt))

    # No cleanup happens until every pending upload has been verified. Limit the
    # cleanup to this run's checkpoint directories; never touch data or other runs.
    for folder, receipt_path, receipt in verified[:-1]:
        if folder.is_symlink() or inventory(folder) != receipt["files"]:
            raise RuntimeError(f"Checkpoint changed before cleanup: {folder}")
        verify_remote(api, repo, receipt["path_in_repo"], receipt["revision"], receipt["files"])
        shutil.rmtree(folder)
        receipt["local_removed_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(receipt_path, receipt)
        print(f"[HF archive] removed verified local copy {folder.name}; keeping {folders[-1].name}", flush=True)


def cleanup_completed_run(run_dir, step, *, remove_checkpoint=False, api=None, repo=None):
    """Remove exact final-model duplicates after verifying the archived checkpoint.

    Only a caller that has finished consuming a stage may request removal of its
    final checkpoint. Preserve processor/config/logs/receipts and all unrelated files.
    """
    run = Path(run_dir)
    if run.is_symlink():
        raise ValueError("Cleanup refuses a symlinked run directory")
    run = run.resolve()
    repo = repo or os.environ["HF_CHECKPOINT_REPO"]
    api = api or archive_api()
    folder = run / f"checkpoint-{step}"
    receipt = json.loads((run / "hf_archive" / f"checkpoint-{step}.json").read_text())
    if (receipt.get("status"), receipt.get("repo_id"), receipt.get("path_in_repo")) != (
        "verified", repo, f"{run.name}/checkpoint-{step}"
    ):
        raise ValueError("Cleanup receipt does not match this completed run")
    verify_remote(api, repo, receipt["path_in_repo"], receipt["revision"], receipt["files"])
    if folder.exists() and (folder.is_symlink() or inventory(folder) != receipt["files"]):
        raise RuntimeError("Final checkpoint changed; refusing cleanup")
    duplicates = []
    for path in run.iterdir():
        if re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors(?:\.index\.json)?", path.name):
            if path.is_symlink() or not path.is_file() or fingerprint(path) != receipt["files"].get(path.name):
                raise RuntimeError(f"Root model is not an exact archived duplicate: {path}")
            duplicates.append(path)
    # Validate the entire deletion set before removing its first file.
    removed = [p.name for p in duplicates]
    removed_bytes = sum(p.stat().st_size for p in duplicates)
    for path in duplicates:
        path.unlink()
    if remove_checkpoint and folder.exists():
        removed_bytes += sum(v["size"] for v in receipt["files"].values())
        shutil.rmtree(folder)
        removed.append(folder.name)
        receipt["local_removed_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(run / "hf_archive" / f"checkpoint-{step}.json", receipt)
    result = {
        "repo_id": repo, "revision": receipt["revision"], "removed": removed,
        "removed_bytes": removed_bytes, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(run / "hf_archive" / "completed_cleanup.json", result)
    print(f"[HF cleanup] {run.name}: removed {removed_bytes / 2**30:.2f} GiB; {removed}", flush=True)
    return result
