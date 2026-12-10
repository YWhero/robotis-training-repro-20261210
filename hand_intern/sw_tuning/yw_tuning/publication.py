"""Keep milestone checkpoints on Hub and one best candidate until final publication."""

import importlib.util
import json
from pathlib import Path
import shutil
import time

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi, hf_hub_download

from prepare import SCAN, WORK

spec = importlib.util.spec_from_file_location(
    "yw_archive", SCAN / "Isaac-GR00T/gr00t/experiment/checkpoint_archive.py"
)
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class Publisher:
    def __init__(self, run, repo):
        self.run, self.repo = Path(run), repo
        self.api = HfApi(endpoint="https://huggingface.co")
        self.api.repo_info(repo)
        self.receipts = self.run / "publication"
        self.receipts.mkdir(exist_ok=True)
        path = self.run / "best.json"
        self.best = json.loads(path.read_text()) if path.exists() else None

    def is_best(self, loss):
        return self.best is None or loss < self.best["validation"]["loss"]

    def upload(self, folder, prefix):
        expected = archive.inventory(folder)
        if any(Path(name).suffix in {".py", ".sh", ".gz", ".zip", ".tar"}
               or Path(name).name in {"run_manifest.json", "launch.json"}
               for name in expected):
            raise ValueError("Public checkpoint must not contain source code or internal manifests")
        expected.pop("archive_manifest.json", None)
        archive.write_json(folder / "archive_manifest.json", {"files": expected})
        expected = archive.inventory(folder)
        for attempt in range(3):
            try:
                head = self.api.repo_info(self.repo).sha
                if archive.remote_files(self.api, self.repo, prefix, head):
                    archive.verify_remote(self.api, self.repo, prefix, head, expected)
                    revision = head
                else:
                    print(f"[HF] Uploading {prefix}", flush=True)
                    commit = self.api.upload_folder(
                        repo_id=self.repo, folder_path=folder, path_in_repo=prefix,
                        allow_patterns=list(expected), parent_commit=head,
                        commit_message=f"Save verified {prefix}",
                    )
                    revision = commit.oid
                archive.verify_remote(self.api, self.repo, prefix, revision, expected)
                if archive.inventory(folder) != expected:
                    raise RuntimeError("Checkpoint changed during publication")
                receipt = dict(repo_id=self.repo, path_in_repo=prefix, revision=revision,
                               files=expected, verified=True)
                archive.write_json(self.receipts / (prefix.replace("/", "__") + ".json"), receipt)
                return receipt
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(10)

    def remove_verified(self, folder, receipt):
        if folder.is_symlink() or archive.inventory(folder) != receipt["files"]:
            raise RuntimeError("Refusing to delete changed local checkpoint")
        archive.verify_remote(self.api, self.repo, receipt["path_in_repo"],
                              receipt["revision"], receipt["files"])
        shutil.rmtree(folder)
        receipt["local_removed"] = True
        archive.write_json(self.receipts / (receipt["path_in_repo"].replace("/", "__") + ".json"), receipt)
        print(f"[HF] Verified and removed local {folder.name}", flush=True)

    def saved(self, folder, step, validation, new_best, milestone):
        # Source snapshots remain local. Only model, processor and trainer state
        # produced by the checkpoint callback are authorized for publication.
        previous = self.best
        if milestone:
            receipt = self.upload(folder, f"train/checkpoint-{step}")
            if new_best:
                self.best = dict(step=step, validation=validation, remote=receipt)
        elif new_best:
            target = self.run / "best_candidate" / folder.name
            target.parent.mkdir(exist_ok=True)
            folder.rename(target)
            self.best = dict(step=step, validation=validation, local=str(target))
        else:
            raise RuntimeError("Unexpected checkpoint outside milestone/best policy")
        if new_best:
            archive.write_json(self.run / "best.json", self.best)
            if previous and "local" in previous:
                old = Path(previous["local"])
                if old.parent != self.run / "best_candidate" or old.is_symlink():
                    raise RuntimeError("Best candidate path outside run")
                shutil.rmtree(old)
            import wandb
            if wandb.run:
                wandb.run.summary.update({"best_step": step, "best_validation_loss": validation["loss"]})
        if milestone:
            self.remove_verified(folder, receipt)

    def finish(self):
        if not self.best:
            raise RuntimeError("No evaluated best checkpoint")
        prefix = f"best/checkpoint-{self.best['step']}"
        if "local" in self.best:
            folder = Path(self.best["local"])
            receipt = self.upload(folder, prefix)
            self.best.pop("local")
            self.best["remote"] = receipt
            archive.write_json(self.run / "best.json", self.best)
            self.remove_verified(folder, receipt)
        else:
            source = self.best["remote"]
            archive.verify_remote(self.api, self.repo, source["path_in_repo"],
                                  source["revision"], source["files"])
            head = self.api.repo_info(self.repo).sha
            if not archive.remote_files(self.api, self.repo, prefix, head):
                remote = archive.remote_files(self.api, self.repo, source["path_in_repo"], source["revision"])
                operations = []
                cache = self.receipts / "copy_cache"
                for name, item in remote.items():
                    if item.lfs:
                        operations.append(CommitOperationCopy(
                            src_path_in_repo=item.path, path_in_repo=f"{prefix}/{name}",
                            src_revision=source["revision"],
                        ))
                    else:
                        local = hf_hub_download(self.repo, item.path, revision=source["revision"],
                                                token=self.api.token, local_dir=cache)
                        operations.append(CommitOperationAdd(path_in_repo=f"{prefix}/{name}", path_or_fileobj=local))
                head = self.api.create_commit(self.repo, operations=operations, parent_commit=head,
                                              commit_message="Publish final validation best").oid
            archive.verify_remote(self.api, self.repo, prefix, head, source["files"])
            receipt = dict(repo_id=self.repo, path_in_repo=prefix, revision=head,
                           files=source["files"], verified=True, copied_from=source["path_in_repo"])
            archive.write_json(self.receipts / (prefix.replace("/", "__") + ".json"), receipt)
            cache = self.receipts / "copy_cache"
            if cache.exists():
                shutil.rmtree(cache)
        self.best.pop("local", None)
        self.best["remote"] = receipt
        archive.write_json(self.run / "best.json", self.best)
        self.api.upload_file(repo_id=self.repo, path_or_fileobj=self.run / "best.json", path_in_repo="best.json")
        archive.write_json(self.receipts / "completed.json", dict(best_step=self.best["step"],
                           repo_id=self.repo, all_local_checkpoints_removed=True))
        print(f"[HF] Finished: five milestones and best at step {self.best['step']}", flush=True)
