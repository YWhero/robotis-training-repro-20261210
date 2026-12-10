"""Publish pointers for verified latest, best and periodic action checkpoints."""

import hashlib
import json
import tempfile

from huggingface_hub import HfApi, hf_hub_download


def archive_visibility(api, repo, visibility):
    info = api.repo_info(repo, repo_type="model")
    if info.private != (visibility == "private"):
        raise ValueError(f"Unexpected visibility for the authorized checkpoint repository {repo}")
    return info


def verify_sha256(archive, api, repo, receipt, directory, public):
    reader = HfApi(token=False) if public else api
    prefix, revision = receipt["path_in_repo"], receipt["revision"]
    archive.verify_remote(reader, repo, prefix, revision, receipt["files"])
    remote = archive.remote_files(reader, repo, prefix, revision)
    with tempfile.TemporaryDirectory(dir=directory) as cache:
        for name, expected in receipt["files"].items():
            if remote[name].lfs:
                continue  # verify_remote checked the remote LFS SHA-256.
            downloaded = hf_hub_download(
                repo, f"{prefix}/{name}", revision=revision, token=reader.token, cache_dir=cache
            )
            with open(downloaded, "rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                    raise RuntimeError(f"Remote SHA-256 mismatch for {prefix}/{name}")


def publish_checkpoint_index(
    archive, api, repo, run, receipt, interval, criterion, visibility,
    *, remote_index_path="checkpoint_index.json",
):
    """Publish durable pointers before the caller removes the local checkpoint."""
    head = archive_visibility(api, repo, visibility).sha
    directory = run / "hf_archive"
    verify_sha256(archive, api, repo, receipt, directory, visibility == "public")
    entry = {
        key: receipt[key] for key in ("step", "path_in_repo", "revision", "validation_loss")
    }
    index_path = directory / "checkpoint_index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {
        "repo_id": repo,
        "criterion": criterion,
        "milestone_steps": interval,
        "milestones": {},
        "best": entry,
    }
    if (index["repo_id"], index["criterion"], index["milestone_steps"]) != (
        repo, criterion, interval
    ):
        raise ValueError("Checkpoint index contract differs from the current run")
    best = index["best"]
    if entry["validation_loss"] < best["validation_loss"]:
        index["best"] = entry
    if entry["step"] % interval == 0:
        index["milestones"][str(entry["step"])] = entry
    index["latest"] = entry
    payload = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode()
    commit = api.upload_file(
        path_or_fileobj=payload,
        path_in_repo=remote_index_path,
        repo_id=repo,
        repo_type="model",
        parent_commit=head,
        commit_message=f"Index verified action checkpoint {entry['step']}",
    )
    archive.write_json(index_path, index)
    return index, commit.oid
