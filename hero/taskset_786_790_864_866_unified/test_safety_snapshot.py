"""Synthetic checks for delete-before-save SF checkpoint protection."""

import json
from pathlib import Path
import tempfile
import unittest

from safety_snapshot import REQUIRED, projected_resume_reserve, snapshot_once, validate_alias
from extend_100k import reclaim_incomplete_checkpoints, safety_aliases


def make_checkpoint(output, step, *, complete=True):
    path = output / f"checkpoint-{step}"
    path.mkdir()
    for name in REQUIRED:
        (path / name).write_text("placeholder\n")
    (path / "trainer_state.json").write_text(json.dumps({
        "global_step": step, "train_batch_size": 4}) + "\n")
    (path / "recipe.json").write_text(json.dumps({
        "micro_batch": 4, "effective_batch": 32,
        "gradient_accumulation_steps": 8}) + "\n")
    (path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"weight": "model-00001.safetensors"}}) + "\n")
    (path / "model-00001.safetensors").write_bytes(b"weights")
    if complete:
        (path / "complete.json").write_text(json.dumps({
            "step": step, "resumable": True}) + "\n")
    else:
        (path / "complete.json").unlink()
    return path


class SafetySnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="sf_safety_test_")
        self.output = Path(self.temp.name) / "training"
        self.output.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def test_rotation_retains_only_newer_verified_alias(self):
        old = make_checkpoint(self.output, 54000)
        self.assertEqual(snapshot_once(self.output), 54000)
        alias_old = self.output / "safety_resume/checkpoint-54000"
        self.assertEqual(validate_alias(alias_old, self.output), 54000)
        self.assertEqual((old / "optimizer.pt").stat().st_ino,
                         (alias_old / "optimizer.pt").stat().st_ino)

        # Model the Trainer deleting the old regular checkpoint, then failing
        # partway through the new save. The safety alias remains resumable.
        import shutil
        shutil.rmtree(old)
        partial = make_checkpoint(self.output, 55000, complete=False)
        self.assertEqual(snapshot_once(self.output), 54000)
        self.assertEqual(validate_alias(alias_old, self.output), 54000)
        (partial / "complete.json").write_text(json.dumps({
            "step": 55000, "resumable": True}) + "\n")
        self.assertEqual(snapshot_once(self.output), 55000)
        self.assertFalse(alias_old.exists())
        self.assertEqual(validate_alias(self.output / "safety_resume/checkpoint-55000",
                                        self.output), 55000)
        self.assertEqual([path.name for path in safety_aliases(self.output)],
                         ["checkpoint-55000"])
        self.assertGreaterEqual(projected_resume_reserve(partial), 70 * 2**30)

    def test_symlink_payload_is_never_snapshotted(self):
        source = make_checkpoint(self.output, 54000)
        (source / "optimizer.pt").unlink()
        (source / "optimizer.pt").symlink_to(source / "scheduler.pt")
        self.assertIsNone(snapshot_once(self.output))
        self.assertFalse((self.output / "safety_resume/checkpoint-54000").exists())

    def test_unowned_alias_is_not_deleted(self):
        make_checkpoint(self.output, 54000)
        self.assertEqual(snapshot_once(self.output), 54000)
        guard = self.output / "safety_resume"
        (guard / "checkpoint-53000").mkdir()
        make_checkpoint(self.output, 55000)
        with self.assertRaises((ValueError, FileNotFoundError)):
            snapshot_once(self.output)
        self.assertTrue((guard / "checkpoint-53000").exists())
        self.assertTrue((guard / "checkpoint-54000").exists())

    def test_failed_marker_free_save_reclaimed_for_retry(self):
        partial = make_checkpoint(self.output, 55000, complete=False)
        reclaim_incomplete_checkpoints(self.output)
        self.assertFalse(partial.exists())
        receipt = json.loads((self.output / "incomplete_checkpoint_recovery.json").read_text())
        self.assertEqual(receipt["removed"], [str(partial)])


if __name__ == "__main__":
    unittest.main()
