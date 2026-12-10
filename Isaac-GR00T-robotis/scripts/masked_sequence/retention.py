"""Retain periodic checkpoints and one verified composite-best package on HF."""
import json
from pathlib import Path
import re
import tempfile

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError


CRITERION = "min held-out mean(action flow MSE + 0.1 * normalized TTG SmoothL1)"


def checkpoint_folders(api, repo, root, revision):
    try:
        entries = api.list_repo_tree(repo, path_in_repo=root, revision=revision)
        return {
            item.path: int(item.path.rsplit("-", 1)[1])
            for item in entries
            if not hasattr(item, "blob_id")
            and re.fullmatch(re.escape(root) + r"/checkpoint-\d+", item.path)
        }
    except EntryNotFoundError:
        return {}


def sync_retention(run, interval, archive, *, api=None, remove_preflight=False):
    """Verify/copy best first; only then prune explicitly selected old folders.

    Commits use optimistic concurrency. A failed copy or verification never
    deletes the previous best. Git history is deliberately not rewritten.
    """
    run = Path(run)
    if interval <= 0:
        raise ValueError("Positive checkpoint interval required")
    best = json.loads((run / "best.json").read_text())
    step = int(best["step"])
    receipt = json.loads((run / "hf_archive" / f"checkpoint-{step}.json").read_text())
    repo = receipt["repo_id"]
    if receipt["status"] != "verified" or receipt["path_in_repo"] != f"{run.name}/checkpoint-{step}":
        raise ValueError("Best source must be a verified checkpoint of this run")
    api = api or archive.archive_api()
    head = api.repo_info(repo).sha
    prefix = f"best/checkpoint-{step}"
    expected = receipt["files"]
    source_revision = receipt["revision"]
    source_prefix = receipt["path_in_repo"]
    # Source identity is pinned even if its former main-branch path was pruned.
    archive.verify_remote(api, repo, source_prefix, source_revision, expected)
    if not archive.remote_files(api, repo, prefix, head):
        source = archive.remote_files(api, repo, source_prefix, source_revision)
        with tempfile.TemporaryDirectory(prefix="ttg_best_metadata_") as temp:
            operations = []
            for name, item in source.items():
                destination = f"{prefix}/{name}"
                if item.lfs:
                    operations.append(CommitOperationCopy(
                        src_path_in_repo=f"{source_prefix}/{name}", path_in_repo=destination,
                        src_revision=source_revision,
                    ))
                else:
                    local = Path(hf_hub_download(
                        repo, f"{source_prefix}/{name}", revision=source_revision,
                        token=api.token, local_dir=temp,
                    ))
                    if archive.fingerprint(local) != expected[name]:
                        raise RuntimeError(f"Best metadata mismatch: {name}")
                    operations.append(CommitOperationAdd(path_in_repo=destination, path_or_fileobj=local))
            head = api.create_commit(
                repo, operations=operations, parent_commit=head,
                commit_message=f"Preserve verified composite best at step {step}",
            ).oid
    archive.verify_remote(api, repo, prefix, head, expected)
    best_revision = head

    regular = checkpoint_folders(api, repo, run.name, head)
    best_folders = checkpoint_folders(api, repo, "best", head)
    kept = {path: n for path, n in regular.items() if n % interval == 0}
    if not kept:
        raise RuntimeError("Refuse pruning without a complete periodic recovery checkpoint")
    kept_receipts = {}
    for path, n in kept.items():
        saved = json.loads((run / "hf_archive" / f"checkpoint-{n}.json").read_text())
        if saved["repo_id"] != repo or saved["path_in_repo"] != path:
            raise ValueError("Periodic checkpoint receipt mismatch")
        archive.verify_remote(api, repo, path, head, saved["files"])
        kept_receipts[path] = saved
    removed = sorted([p for p in regular if p not in kept] + [p for p in best_folders if p != prefix])
    if remove_preflight:
        probe = run.parent / "preflight/hf_archive/checkpoint-2.json"
        if probe.is_file() and archive.remote_files(api, repo, "preflight/checkpoint-2", head):
            saved = json.loads(probe.read_text())
            if saved["repo_id"] != repo or saved["path_in_repo"] != "preflight/checkpoint-2":
                raise ValueError("Preflight receipt mismatch")
            archive.verify_remote(api, repo, "preflight/checkpoint-2", head, saved["files"])
            removed.append("preflight/checkpoint-2")
    public_best = dict(
        step=step, validation_loss=best["validation_loss"], criterion=CRITERION,
        path_in_repo=prefix, revision=best_revision,
        source_path_in_repo=source_prefix, source_revision=source_revision,
        evaluation_anchors=54, evaluation_seed=20261120,
        evaluation_steps=2000, frozen_vlm_step=1000,
    )
    policy = dict(save_steps=interval, evaluation_steps=2000, keep_best=1, best_criterion=CRITERION)
    operations = [CommitOperationDelete(path_in_repo=p, is_folder=True) for p in removed]
    for name, data in (("best.json", public_best), ("checkpoint_policy.json", policy)):
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=(json.dumps(data, indent=2)+"\n").encode()))
    revision = api.create_commit(
        repo, operations=operations, parent_commit=head,
        commit_message=f"Keep every {interval} steps and composite best {step}",
    ).oid
    archive.verify_remote(api, repo, prefix, revision, expected)
    for path, saved in kept_receipts.items():
        archive.verify_remote(api, repo, path, revision, saved["files"])
    if set(checkpoint_folders(api, repo, run.name, revision)) != set(kept):
        raise RuntimeError("Periodic checkpoint set mismatch after pruning")
    if set(checkpoint_folders(api, repo, "best", revision)) != {prefix}:
        raise RuntimeError("Best checkpoint set mismatch after pruning")
    result = dict(repo_id=repo, revision=revision, removed=removed, kept=sorted(kept), best=public_best)
    archive.write_json(run / "best.json", {**best, **public_best, "repo_id": repo})
    archive.write_json(run / "hf_archive/retention_latest.json", result)
    print(f"[HF retention] periodic={sorted(kept)} best={step} removed={removed}", flush=True)
    return result
