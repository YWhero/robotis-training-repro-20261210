"""Safety and idempotence tests; no network access or dependency installation."""
import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import restore
import public_models


class RestoreSafety(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="hero-restorer-test-")
        self.base = Path(self.directory.name)
        self.root = self.base / "hero"
        self.manifests = self.base / "manifests"
        self.manifests.mkdir()
        for filename in ("transfer_manifest.json", "download_manifest.json", "environment_rebuild_manifest.json"):
            original = restore.TOOLS.parent / "manifests" / filename
            if not original.is_file():
                original = restore.TOOLS.parent / filename
            (self.manifests / filename).write_bytes(original.read_bytes())
        self.restorer = restore.Restore(self.root, self.manifests, execute=True)

    def tearDown(self):
        self.directory.cleanup()

    def test_plan_never_creates_destination(self):
        result = subprocess.run([sys.executable, str(restore.TOOLS / "restore.py"), "--target-root", str(self.root),
                                 "--manifest-dir", str(self.manifests), "--components", "source,environment,models,validate"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MODE=PLAN", result.stdout)
        self.assertFalse(self.root.exists())

    def test_path_rejects_absolute_traversal_and_escape_symlink(self):
        self.root.mkdir()
        (self.root / "escape").symlink_to(self.base)
        for relative in ("/tmp/escape", "../escape", "escape/sensitive"):
            with self.assertRaises(ValueError):
                self.restorer.path(relative)

    def test_existing_unowned_environment_blocks_before_network(self):
        repo = self.root / "Isaac-GR00T"
        (repo / ".venv").mkdir(parents=True)
        (repo / "pyproject.toml").write_text("[project]\nname='gr00t'\n")
        with mock.patch.object(self.restorer, "download_file", side_effect=AssertionError("Network must not run")):
            with self.assertRaisesRegex(RuntimeError, "not made by this restorer"):
                self.restorer.environment_install()

    def test_shared_installer_keeps_writable_paths_inside_target(self):
        conda = self.base / "shared/bin/conda"
        cache = self.base / "shared/source"
        restorer = restore.Restore(self.root, self.manifests,
                                  conda_executable=conda, source_cache=cache)
        self.assertEqual(restorer.conda_executable, conda)
        self.assertEqual(restorer.source_cache, cache)
        for key in ("TMPDIR", "CONDA_PKGS_DIRS", "CONDA_ENVS_PATH", "CONDARC",
                    "MPLCONFIGDIR", "PYTHONPYCACHEPREFIX", "PIP_CACHE_DIR"):
            self.assertTrue(Path(restorer.env[key]).is_relative_to(self.root), key)
        self.assertEqual(restorer.env["CONDA_REGISTER_ENVS"], "false")

    def test_verified_patch_is_idempotent_and_rejects_changed_baseline(self):
        self.root.mkdir()
        payload = self.root / "patch.py"
        destination = self.root / "original.py"
        payload.write_bytes(b"patched\n")
        destination.write_bytes(b"upstream\n")
        expected = hashlib.sha256(payload.read_bytes()).hexdigest()
        baseline = hashlib.sha256(destination.read_bytes()).hexdigest()
        with contextlib.redirect_stdout(io.StringIO()):
            self.restorer.apply_patch(payload, destination, expected, baseline)
            self.restorer.apply_patch(payload, destination, expected, baseline)
        self.assertEqual(destination.read_bytes(), b"patched\n")
        destination.write_bytes(b"unexpected edit\n")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "baseline differs"):
            self.restorer.apply_patch(payload, destination, expected, baseline)
        self.assertEqual(destination.read_bytes(), b"unexpected edit\n")

    def test_corrupt_download_is_rejected_without_redownloading(self):
        target = self.root / "downloads/example.whl"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"corrupt")
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("Network must not run")):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "failed verification"):
                self.restorer.download_file("https://example.invalid/example.whl", "downloads/example.whl", "0" * 64)

    def test_trained_checkpoint_role_is_rejected_in_plan(self):
        result = subprocess.run([sys.executable, str(restore.TOOLS / "restore.py"), "--components", "models",
                                 "--model-roles", "paper_towel_recovery4000_full_resume"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("historical checkpoints remain excluded", result.stderr)

    def test_cosmos_restoration_seeds_cache_and_training_alias(self):
        revision = "1" * 40
        content = b'{"model_type":"qwen3_vl"}\n'
        sha = hashlib.sha256(content).hexdigest()
        manifest = {"model_downloads": [{"role": "cosmos", "repo_id": "nvidia/Cosmos-Reason2-2B",
                                        "revision": revision, "repo_type": "model", "total_bytes": len(content),
                                        "files": [{"remote_path": "config.json", "size": len(content), "sha256": sha}]}]}
        filename = self.manifests / "test-download.json"
        filename.write_text(json.dumps(manifest))
        snapshot = self.root / ".cache/huggingface/hub/models--nvidia--Cosmos-Reason2-2B/snapshots" / revision
        metadata = types.SimpleNamespace(sha=revision, siblings=[types.SimpleNamespace(rfilename="config.json", lfs=None, blob_id=None)])
        shared_cache = self.base / "shared-cache"
        shared_file = shared_cache / "models--nvidia--Cosmos-Reason2-2B/snapshots" / revision / "config.json"
        shared_file.parent.mkdir(parents=True)
        shared_file.write_bytes(content)
        def download(*args, **kwargs):
            self.assertEqual(kwargs["revision"], revision)
            self.assertEqual(kwargs["allow_patterns"], ["config.json"])
            snapshot.mkdir(parents=True, exist_ok=True)
            (snapshot / "config.json").write_bytes(content)
            return str(snapshot)
        hub = types.SimpleNamespace(HfApi=lambda **kwargs: types.SimpleNamespace(model_info=lambda *args, **kwargs: metadata),
                                    snapshot_download=download)
        argv = ["public_models.py", "--target-root", str(self.root), "--manifest", str(filename),
                "--roles", "cosmos", "--reuse-hf-cache", str(shared_cache), "--execute"]
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, {"huggingface_hub": hub}), \
                mock.patch.dict("os.environ", {}, clear=False), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(public_models.main(), 0)
        alias = self.root / "models/Cosmos-Reason2-2B"
        self.assertTrue(alias.is_symlink())
        self.assertEqual(alias.resolve(), snapshot.resolve())
        self.assertFalse(Path(alias.readlink()).is_absolute())
        self.assertEqual(shared_file.read_bytes(), content)
        self.assertNotEqual(shared_file.stat().st_ino, (snapshot / "config.json").stat().st_ino)
        self.assertEqual((self.root / ".cache/huggingface/hub/models--nvidia--Cosmos-Reason2-2B/refs/main").read_text(), revision)

    def test_model_helper_plan_does_not_import_hub_or_create_root(self):
        argv = ["public_models.py", "--target-root", str(self.root), "--manifest", str(self.manifests / "download_manifest.json")]
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, {"huggingface_hub": None}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(public_models.main(), 0)
        self.assertFalse(self.root.exists())


if __name__ == "__main__":
    unittest.main()
