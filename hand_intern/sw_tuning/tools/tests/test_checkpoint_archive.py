"""Failure/cleanup contracts using tiny artifacts; no GPU or network requests."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from gr00t.experiment import checkpoint_archive as archive
from gr00t.experiment.utils import CheckpointFormatCallback


class MemoryHub:
    def __init__(self):
        self.revisions = {"0": {}}
        self.head = "0"
        self.uploads = []
        self.fail_upload = False
        self.corrupt = False

    def repo_info(self, *args, **kwargs):
        return SimpleNamespace(sha=self.head)

    def upload_folder(self, *, folder_path, path_in_repo, parent_commit, **kwargs):
        if self.fail_upload:
            raise ConnectionError("upload interrupted")
        assert parent_commit == self.head
        files = dict(self.revisions[self.head])
        for path in Path(folder_path).rglob("*"):
            if path.is_file():
                files[f"{path_in_repo}/{path.relative_to(folder_path).as_posix()}"] = path.read_bytes()
        self.head = str(int(self.head) + 1)
        self.revisions[self.head] = files
        self.uploads.append(path_in_repo)
        return SimpleNamespace(oid=self.head)

    def list_repo_tree(self, repo, *, path_in_repo, revision, **kwargs):
        for path, data in self.revisions[revision].items():
            if path.startswith(path_in_repo + "/"):
                sha256 = hashlib.sha256(data).hexdigest()
                blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
                is_lfs = path.endswith((".safetensors", ".pt", ".pth"))
                if self.corrupt:
                    sha256 = blob = "bad-hash"
                yield SimpleNamespace(path=path, size=len(data), blob_id=blob,
                                      lfs=SimpleNamespace(sha256=sha256) if is_lfs else None)


class CheckpointArchiveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name) / "vision-test"
        self.run.mkdir()
        (self.run / "run_manifest.json").write_text('{"phase":"vision"}')
        self.hub = MemoryHub()
        self.repo = "RobotisSW/test"

    def checkpoint(self, step):
        folder = self.run / f"checkpoint-{step}"
        folder.mkdir()
        for name in ("config.json", "processor_config.json", "statistics.json", "embodiment_id.json"):
            (folder / name).write_text("{}")
        (folder / "trainer_state.json").write_text(json.dumps({"global_step": step}))
        for name in ("model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (folder / name).write_bytes(f"{step}-{name}".encode())
        return folder

    def save(self, step):
        archive.archive_checkpoints(self.run, step, api=self.hub, repo=self.repo)

    def test_upload_verify_cleanup_and_idempotent_reentry(self):
        old = self.checkpoint(500)
        self.save(500)
        self.assertTrue(old.exists())
        current = self.checkpoint(1000)
        self.save(1000)
        self.assertFalse(old.exists())
        self.assertTrue((current / "optimizer.pt").exists())
        self.assertEqual(self.hub.uploads, ["vision-test/checkpoint-500", "vision-test/checkpoint-1000"])
        self.save(1000)
        self.assertEqual(len(self.hub.uploads), 2)
        receipt = json.loads((self.run / "hf_archive/checkpoint-500.json").read_text())
        self.assertIn("local_removed_at_utc", receipt)
        self.assertIn("run_manifest.json", receipt["files"])
        self.assertIn("archive_manifest.json", receipt["files"])

    def test_upload_failure_preserves_old_and_new_then_can_retry(self):
        old = self.checkpoint(500)
        self.save(500)
        new = self.checkpoint(1000)
        self.hub.fail_upload = True
        with self.assertRaises(ConnectionError):
            self.save(1000)
        self.assertTrue(old.exists() and new.exists())
        self.assertFalse((self.run / "hf_archive/checkpoint-1000.json").exists())
        self.hub.fail_upload = False
        self.save(1000)
        self.assertFalse(old.exists())

    def test_remote_corruption_prevents_receipt_and_cleanup(self):
        old, new = self.checkpoint(500), self.checkpoint(1000)
        self.hub.corrupt = True
        with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
            self.save(1000)
        self.assertTrue(old.exists() and new.exists())
        self.assertFalse((self.run / "hf_archive/checkpoint-500.json").exists())

    def test_locally_changed_verified_checkpoint_is_never_deleted(self):
        old = self.checkpoint(500)
        self.save(500)
        new = self.checkpoint(1000)
        (old / "model.safetensors").write_bytes(b"modified")
        with self.assertRaisesRegex(RuntimeError, "changed after verification"):
            self.save(1000)
        self.assertTrue(old.exists() and new.exists())

    def test_conflicting_remote_path_is_not_overwritten(self):
        folder = self.checkpoint(500)
        self.hub.revisions["0"]["vision-test/checkpoint-500/wrong-file"] = b"unrelated"
        with self.assertRaisesRegex(RuntimeError, "file set mismatch"):
            self.save(500)
        self.assertEqual(self.hub.uploads, [])
        self.assertTrue(folder.exists())

    def test_successful_remote_commit_with_lost_receipt_can_recover(self):
        self.checkpoint(500)
        self.save(500)
        (self.run / "hf_archive/checkpoint-500.json").unlink()
        self.save(500)
        self.assertEqual(len(self.hub.uploads), 1)

    def test_wrong_destination_receipt_prevents_deletion(self):
        old = self.checkpoint(500)
        self.save(500)
        self.checkpoint(1000)
        self.repo = "AnotherUser/test"
        with self.assertRaisesRegex(ValueError, "destination/status mismatch"):
            self.save(1000)
        self.assertTrue(old.exists())

    def test_incomplete_checkpoint_and_symlinks_are_rejected(self):
        folder = self.checkpoint(500)
        (folder / "optimizer.pt").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.save(500)
        (folder / "optimizer.pt").symlink_to(self.run / "run_manifest.json")
        with self.assertRaisesRegex(ValueError, "symlinks"):
            self.save(500)
        self.assertEqual(self.hub.uploads, [])

    def test_callback_disallows_trainer_rotation_before_upload(self):
        callback = CheckpointFormatCallback("test")
        args = SimpleNamespace(world_size=1, save_only_model=False, save_total_limit=2)
        with mock.patch.dict(os.environ, {"HF_CHECKPOINT_REPO": self.repo}):
            with self.assertRaisesRegex(ValueError, "save_total_limit=0"):
                callback.on_train_begin(args, None, None)

    def test_callback_formats_before_upload_and_propagates_failure(self):
        checkpoint = self.checkpoint(500)
        processor = self.run / "processor"
        processor.mkdir()
        (processor / "processor_config.json").write_text('{"copied":true}')
        callback = CheckpointFormatCallback("test", processor_dir=processor)

        def verify_and_fail(*args):
            self.assertEqual(json.loads((checkpoint / "processor_config.json").read_text()), {"copied": True})
            raise ConnectionError("archive failure")

        with mock.patch.dict(os.environ, {"HF_CHECKPOINT_REPO": self.repo}), mock.patch.object(
            archive, "archive_checkpoints", side_effect=verify_and_fail
        ):
            with self.assertRaises(ConnectionError):
                callback.on_save(SimpleNamespace(output_dir=self.run),
                                 SimpleNamespace(is_world_process_zero=True, global_step=500), None)

    def test_resume_retries_archive_before_any_training_step(self):
        callback = CheckpointFormatCallback("test")
        args = SimpleNamespace(world_size=1, save_only_model=False, save_total_limit=0, output_dir=self.run)
        with mock.patch.dict(os.environ, {"HF_CHECKPOINT_REPO": self.repo}), mock.patch.object(
            archive, "archive_api", return_value=self.hub
        ), mock.patch.object(archive, "archive_checkpoints") as publish:
            callback.on_train_begin(args, SimpleNamespace(global_step=1000), None)
        publish.assert_called_once_with(self.run, 1000, api=self.hub)

    def test_completed_cleanup_preserves_latest_action_and_unrelated_files(self):
        checkpoint = self.checkpoint(1000)
        self.save(1000)
        (self.run / "model.safetensors").write_bytes((checkpoint / "model.safetensors").read_bytes())
        (self.run / "notes.txt").write_text("retain")
        archive.cleanup_completed_run(self.run, 1000, api=self.hub, repo=self.repo)
        self.assertFalse((self.run / "model.safetensors").exists())
        self.assertTrue(checkpoint.exists())
        self.assertEqual((self.run / "notes.txt").read_text(), "retain")
        archive.cleanup_completed_run(self.run, 1000, remove_checkpoint=True, api=self.hub, repo=self.repo)
        self.assertFalse(checkpoint.exists())
        self.assertTrue((self.run / "hf_archive/checkpoint-1000.json").exists())

    def test_cleanup_rejects_changed_model_and_remote_failure(self):
        checkpoint = self.checkpoint(1000)
        self.save(1000)
        duplicate = self.run / "model.safetensors"
        duplicate.write_bytes(b"different")
        with self.assertRaisesRegex(RuntimeError, "not an exact"):
            archive.cleanup_completed_run(self.run, 1000, remove_checkpoint=True, api=self.hub, repo=self.repo)
        self.assertTrue(duplicate.exists() and checkpoint.exists())
        duplicate.write_bytes((checkpoint / "model.safetensors").read_bytes())
        self.hub.corrupt = True
        with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
            archive.cleanup_completed_run(self.run, 1000, remove_checkpoint=True, api=self.hub, repo=self.repo)
        self.assertTrue(duplicate.exists() and checkpoint.exists())


if __name__ == "__main__":
    unittest.main()
