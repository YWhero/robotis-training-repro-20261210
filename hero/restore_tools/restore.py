#!/usr/bin/env python3
"""Restore public GR00T dependencies inside hero. Default: print an offline plan."""
import argparse
import base64
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_ROOT = "/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero"
TOOLS = Path(__file__).resolve().parent


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def digest(path, algorithm="sha256"):
    result = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


class Restore:
    def __init__(self, root, manifests, execute=False, conda_executable=None, source_cache=None):
        self.root = Path(root).resolve()
        if str(self.root) in ("/", "/root", "/tmp"):
            raise ValueError("Choose a dedicated hero directory, not a system directory.")
        self.manifests = Path(manifests).resolve()
        self.execute = execute
        self.conda_executable = Path(conda_executable).resolve() if conda_executable else None
        self.source_cache = Path(source_cache).resolve() if source_cache else None
        self.download = read_json(self.manifests / "download_manifest.json")
        self.environment = read_json(self.manifests / "environment_rebuild_manifest.json")
        self.transfer = read_json(self.manifests / "transfer_manifest.json")
        self.bootstrap = read_json(TOOLS / "bootstrap_manifest.json")
        self.env = self.runtime_env()
        self.repo = self.path("Isaac-GR00T")
        self.venv = self.path("Isaac-GR00T/.venv")
        self.runtime = self.path("runtimes/python310")
        self.log = None

    def path(self, relative):
        relative = Path(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Expected a relative path inside hero: {relative}")
        result = self.root / relative
        if not result.resolve().is_relative_to(self.root):
            raise ValueError(f"A path or symlink escapes hero: {result}")
        return result

    def runtime_env(self):
        env = os.environ.copy()
        # Credentials, if supplied, stay in process environment; never print them.
        for name in list(env):
            if name.startswith("PIP_") or name in ("PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX", "CONDA_DEFAULT_ENV"):
                env.pop(name, None)
        values = {
            "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
            "XDG_CACHE_HOME": ".cache", "XDG_CONFIG_HOME": ".config",
            "XDG_DATA_HOME": ".local/share", "XDG_STATE_HOME": ".local/state",
            "HF_HOME": ".cache/huggingface", "HF_HUB_CACHE": ".cache/huggingface/hub",
            "HUGGINGFACE_HUB_CACHE": ".cache/huggingface/hub", "HF_XET_CACHE": ".cache/huggingface/xet",
            "UV_CACHE_DIR": ".cache/uv", "PIP_CACHE_DIR": ".cache/pip",
            "CONDA_PKGS_DIRS": ".cache/conda/pkgs", "CONDA_ENVS_PATH": "runtimes",
            "CONDARC": ".config/conda/condarc", "TORCH_HOME": ".cache/torch",
            "TORCH_EXTENSIONS_DIR": ".cache/torch_extensions", "TRITON_CACHE_DIR": ".cache/triton",
            "CUDA_CACHE_PATH": ".cache/cuda", "WANDB_DIR": "logs/wandb",
            "MPLCONFIGDIR": ".cache/matplotlib", "NUMBA_CACHE_DIR": ".cache/numba",
            "PYTHONPYCACHEPREFIX": ".cache/pycache",
            "WANDB_CACHE_DIR": ".cache/wandb", "WANDB_CONFIG_DIR": ".config/wandb",
        }
        for name, relative in values.items():
            env[name] = str(self.path(relative))
        env.update(PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1",
                   PIP_NO_INPUT="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   CONDA_REGISTER_ENVS="false", CONDA_NO_PLUGINS="true", CONDA_SOLVER="classic",
                   GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_LFS_SKIP_SMUDGE="1", DS_BUILD_OPS="0", NO_ALBUMENTATIONS_UPDATE="1")
        env["PATH"] = str(self.path("runtimes/python310/bin")) + os.pathsep + env.get("PATH", "")
        env["LD_LIBRARY_PATH"] = str(self.path("runtimes/python310/lib")) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        return env

    def prepare(self):
        if not self.execute:
            return
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("Recorded packages require Linux x86_64.")
        self.root.mkdir(parents=True, exist_ok=True)
        for relative in ("tmp", "logs", "downloads", ".cache/conda/pkgs", ".cache/pip",
                         ".cache/huggingface/hub", ".cache/huggingface/xet", ".cache/uv",
                         ".config/conda", ".local/share", ".local/state"):
            self.path(relative).mkdir(parents=True, exist_ok=True)
        self.path(".config/conda/condarc").write_text(
            "register_envs: false\nauto_update_conda: false\nnotify_outdated_conda: false\n"
            "create_default_packages: []\n", encoding="utf-8")
        self.log = self.path("logs/restore.log")
        print(f"Free shared space now: {shutil.disk_usage(self.root).free / 2**30:.2f} GiB; downloads and installation need additional space.")

    def run(self, command, cwd=None, env=None, capture=False):
        command = [str(value) for value in command]
        print("$ " + shlex.join(command), flush=True)
        if not self.execute:
            return ""
        cwd = Path(cwd or self.root)
        if not cwd.resolve().is_relative_to(self.root):
            raise ValueError("Command working directory escapes hero.")
        result = subprocess.run(command, cwd=cwd, env=env or self.env,
                                text=True, stdout=subprocess.PIPE if capture else None,
                                stderr=subprocess.PIPE if capture else None, check=False)
        if self.log:
            with self.log.open("a", encoding="utf-8") as handle:
                handle.write(shlex.join(command) + f"\nexit={result.returncode}\n")
        if result.returncode:
            # Some subprocess errors may contain credentials: do not append raw error text to logs.
            if capture:
                print("Command failed. Repeat the displayed command interactively for details.", file=sys.stderr)
            raise RuntimeError(f"Command exited {result.returncode}: {command[0]}")
        return result.stdout.strip() if capture else ""

    def download_file(self, url, relative, expected_hash, size=None):
        output = self.path(relative)
        print(f"DOWNLOAD {url} -> {output} (SHA256 {expected_hash})")
        if not self.execute:
            return output
        if output.exists():
            if digest(output) != expected_hash or (size is not None and output.stat().st_size != size):
                raise RuntimeError(f"Existing download failed verification; inspect or remove it explicitly: {output}")
            return output
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path(str(Path(relative)) + ".partial")
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle, 8 * 1024 * 1024)
        if digest(temporary) != expected_hash or (size is not None and temporary.stat().st_size != size):
            raise RuntimeError(f"Downloaded artifact failed verification: {temporary}")
        temporary.replace(output)
        return output

    def baselines(self):
        return self.download.get("public_source_baselines") or [self.download["public_source_baseline"]]

    def source(self):
        for baseline in self.baselines():
            commit = baseline["commit"]
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise ValueError("Public source revision must be a full immutable commit.")
            repo = self.path(baseline["target_relative_directory"])
            is_tune = "grootn1.7_tune" in Path(baseline["target_relative_directory"]).parts
            overrides = self.transfer.get("tune_source_local_overrides" if is_tune else "public_source_local_overrides", [])
            self.path(str(repo.relative_to(self.root) / ".git"))
            if self.execute and (repo / ".git").exists():
                if not (repo / ".git").is_dir() or (repo / ".git").is_symlink():
                    raise RuntimeError(f"Existing repository uses an external/worktree Git directory; do not reuse: {repo}")
                current = self.run(["git", "-C", repo, "rev-parse", "HEAD"], capture=True)
                if current != commit:
                    raise RuntimeError(f"Existing repository has a different HEAD; do not overwrite: {repo}")
            else:
                if self.execute:
                    repo.mkdir(parents=True, exist_ok=True)
                self.run(["git", "init", repo])
                self.run(["git", "-C", repo, "remote", "add", "origin", baseline["repo_url"]])
                fetch_source = "origin"
                if self.source_cache:
                    self.run(["git", "-C", self.source_cache, "cat-file", "-e", commit + "^{commit}"], capture=True)
                    fetch_source = self.source_cache
                self.run(["git", "-C", repo, "fetch", "--depth", "1", fetch_source, commit])
                self.run(["git", "-C", repo, "sparse-checkout", "init", "--no-cone"])
                # Public demonstration data/media are unnecessary for retained local workflows.
                self.run(["git", "-C", repo, "sparse-checkout", "set", "--no-cone", "/*", "!/demo_data/", "!/media/"])
                self.run(["git", "-C", repo, "-c", "filter.lfs.required=false", "-c", "filter.lfs.smudge=",
                          "-c", "filter.lfs.process=", "checkout", "--detach", commit])
                if self.execute and self.run(["git", "-C", repo, "rev-parse", "HEAD"], capture=True) != commit:
                    raise RuntimeError(f"Wrong source commit: {repo}")
            for override in overrides:
                target = Path(override["target_relative_path"])
                repo_prefix = Path(baseline["target_relative_directory"])
                relative = target.relative_to(repo_prefix)
                payload = self.path(str(Path("patches/tune-source" if is_tune else "patches/source") / relative))
                destination = self.path(str(repo_prefix / relative))
                self.apply_patch(payload, destination, override["sha256"], override.get("upstream_git_blob"), git_blob=True)
            for remapping in baseline.get("local_copy_files", []):
                source = self.path(str(Path(baseline["target_relative_directory"]) / remapping["source_relative_path"]))
                destination = self.path(str(Path(baseline["target_relative_directory"]) / remapping["target_relative_path"]))
                if not source.resolve().is_relative_to(repo.resolve()):
                    raise ValueError("A public remapping source escapes its repository.")
                print(f"COPY PUBLIC {source} -> {destination}")
                if self.execute:
                    if destination.is_symlink():
                        destination.unlink()
                    if source.resolve() == destination.resolve():
                        raise ValueError("Public remapping resolves source and target to the same file.")
                    shutil.copy2(source, destination)

    def apply_patch(self, payload, destination, expected, upstream=None, git_blob=False):
        print(f"PATCH {payload} -> {destination} (SHA256 {expected})")
        if not self.execute:
            return
        if not payload.is_file() or digest(payload) != expected:
            raise RuntimeError(f"Missing or changed payload patch: {payload}")
        if destination.exists() and digest(destination) == expected:
            return
        if upstream:
            if not destination.is_file():
                raise RuntimeError(f"Missing patch baseline: {destination}")
            if git_blob:
                content = destination.read_bytes()
                actual = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
            else:
                actual = digest(destination)
            if actual != upstream:
                raise RuntimeError(f"Patch baseline differs; inspect before replacing: {destination}")
        elif destination.exists():
            raise RuntimeError(f"Unverified existing file blocks a unique-source patch: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(payload, destination)
        if digest(destination) != expected:
            raise RuntimeError(f"Patch write verification failed: {destination}")

    def environment_install(self):
        if self.execute and not (self.repo / "pyproject.toml").is_file():
            raise RuntimeError("Restore the public source component first.")
        ownership = self.path("Isaac-GR00T/.venv/.hero-restored-environment")
        runtime_ownership = self.path("runtimes/python310/.hero-restored-runtime")
        if self.execute and self.venv.exists() and not ownership.is_file():
            raise RuntimeError(f"Existing environment was not made by this restorer; do not overwrite: {self.venv}")
        if self.execute and self.runtime.exists() and not runtime_ownership.is_file():
            raise RuntimeError(f"Unrelated or incomplete runtime exists: {self.runtime}")
        if self.conda_executable:
            conda = self.conda_executable
            if not conda.is_file():
                raise ValueError(f"Conda executable is missing: {conda}")
            print(f"Reuse installer only: {conda}; all target environments/caches remain inside hero.")
        else:
            bootstrap = self.bootstrap["miniconda"]
            conda_root = self.path(bootstrap["destination"])
            bootstrap_ownership = self.path(bootstrap["destination"] + "/.hero-bootstrap-sha256")
            if self.execute and conda_root.exists() and (not bootstrap_ownership.is_file() or bootstrap_ownership.read_text().strip() != bootstrap["sha256"]):
                raise RuntimeError(f"Unrelated or incomplete Conda bootstrap exists: {conda_root}")
            installer = self.download_file(bootstrap["url"], "downloads/" + bootstrap["url"].rsplit("/", 1)[1], bootstrap["sha256"])
            conda = conda_root / "bin/conda"
            if not (self.execute and conda.is_file()):
                if self.execute and conda_root.exists():
                    raise RuntimeError(f"Incomplete bootstrap already exists; inspect it: {conda_root}")
                self.run(["bash", installer, "-b", "-p", conda_root])
                if self.execute:
                    bootstrap_ownership.write_text(bootstrap["sha256"] + "\n", encoding="utf-8")
        artifacts = self.environment["conda_python_runtime_with_ffmpeg"]
        explicit_lines = ["@EXPLICIT"]
        for package in artifacts:
            name = urllib.parse.urlparse(package["url"]).path.rsplit("/", 1)[1]
            downloaded = self.download_file(package["url"], "downloads/conda/" + name, package["sha256"])
            explicit_lines.append(downloaded.as_uri() + "#" + package["md5"])
        explicit = self.path("downloads/runtime-explicit.txt")
        print(f"WRITE {explicit}: {len(artifacts)} verified exact Python/FFmpeg runtime artifacts")
        if self.execute:
            explicit.write_text("\n".join(explicit_lines) + "\n", encoding="utf-8")
        self.run([conda, "install" if self.runtime.exists() else "create", "--offline", "--no-default-packages",
                  "--yes", "--prefix", self.runtime, "--file", explicit])
        if self.execute:
            runtime_ownership.write_text("Created from exact Conda artifact allowlist\n", encoding="utf-8")
        runtime_python = self.runtime / "bin/python"
        self.run([runtime_python, "-c", "import platform; assert platform.python_version() == '3.10.20', platform.python_version()"])
        if not (self.execute and ownership.is_file()):
            self.run([runtime_python, "-m", "venv", "--without-pip", self.venv])
            if self.execute:
                ownership.write_text("Created from environment_rebuild_manifest.json\n", encoding="utf-8")
        pip = [runtime_python, "-m", "pip", "--python", self.venv]
        common = ["install", "--no-deps", "--no-build-isolation", "--index-url", self.environment["package_indexes"]["pypi"]]
        pins = self.environment["download_packages"]
        by_name = {item["name"].lower().replace("_", "-"): item for item in pins}
        pin = lambda name: by_name[name]["name"] + "==" + by_name[name]["version"]
        self.run(pip + common + self.bootstrap["venv_bootstrap_packages"] + [pin("setuptools")])
        torch_names = ("torch", "torchvision", "triton")
        self.run(pip + ["install", "--no-deps", "--index-url", self.environment["package_indexes"]["pytorch"]] + [pin(name) for name in torch_names])
        special = set(torch_names) | {"flash-attn", "deepspeed", "setuptools", "tensorrt-cu12", "tensorrt-cu12-bindings", "tensorrt-cu12-libs"}
        requirements = self.path("downloads/requirements-pypi-pinned.txt")
        lines = [item["name"] + "==" + item["version"] for item in pins if item["name"].lower().replace("_", "-") not in special]
        print(f"WRITE {requirements}: {len(lines)} exact PyPI pins")
        if self.execute:
            requirements.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.run(pip + common + ["-r", requirements])
        self.run(pip + common + [pin("deepspeed")])
        additions_path = self.manifests / "target_environment_additions.json"
        if additions_path.is_file():
            additions = read_json(additions_path)["packages"]
            self.run(pip + common + [item["name"] + "==" + item["version"] for item in additions])
        flash = by_name["flash-attn"]
        wheel = self.download_file(flash["url"], "downloads/" + flash["url"].rsplit("/", 1)[1], flash["wheel_sha256"], flash["wheel_size"])
        self.run(pip + ["install", "--no-deps", wheel])
        tensorrt = [pin(name) for name in ("tensorrt-cu12-libs", "tensorrt-cu12-bindings", "tensorrt-cu12")]
        self.run(pip + common + ["--extra-index-url", self.environment["package_indexes"]["nvidia"]] + tensorrt)
        self.run(pip + common + ["--editable", self.repo])
        for patch in self.environment["must_transfer_local_patches"]:
            relative = patch["relative_path_in_site_packages"]
            upstream = patch.get("upstream_record", {}).get("record_hash", "")
            upstream = base64.urlsafe_b64decode(upstream.removeprefix("sha256=") + "=").hex() if upstream else None
            self.apply_patch(self.path("patches/site-packages/" + relative),
                             self.path("Isaac-GR00T/.venv/lib/python3.10/site-packages/" + relative),
                             patch["patched_sha256"], upstream)
        core_status = "installed" if self.execute else "planned for installation"
        print(f"SAM2 is not restored: its original editable source is missing. Core GR00T training is {core_status}; SAM2 workflows need that original source separately.")
        self.validate(False)

    def models(self, roles):
        entries = self.download.get("model_downloads", []) + self.download.get("deferred_model_downloads", [])
        for role in roles:
            entry = next((entry for entry in entries if entry["role"] == role), None)
            if entry is None:
                raise ValueError(f"No recorded pretrained model recipe for {role}.")
            print(f"PRETRAINED {entry['repo_id']} revision={entry['revision']} files={len(entry['files'])} bytes={entry['total_bytes']}")
        self.run([self.venv / "bin/python", self.path("restore_tools/public_models.py"),
                  "--target-root", self.root, "--manifest", self.manifests / "download_manifest.json",
                  "--roles", ",".join(roles), "--execute"],
                 env=dict(self.env, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0"))

    def validate(self, require_gpu=False):
        offline = dict(self.env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        command = [self.venv / "bin/python", self.path("restore_tools/verify_environment.py"),
                   "--target-root", self.root, "--manifest", self.manifests / "environment_rebuild_manifest.json"]
        if require_gpu:
            command.append("--require-gpu")
        self.run(command, env=offline)
        self.run([self.runtime / "bin/python", "-m", "pip", "--python", self.venv, "check"], env=offline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-root", default=DEFAULT_ROOT)
    parser.add_argument("--manifest-dir", help="Defaults to hero/manifests; falls back to the plan directory for local review.")
    parser.add_argument("--components", default="source,environment", help="Comma-separated source,environment,models,validate; models is never selected by default.")
    parser.add_argument("--model-roles", default="base,cosmos", help="Only base and cosmos are supported. No trained checkpoint/dataset downloads.")
    parser.add_argument("--conda-executable", help="Reuse an existing Conda installer without changing its base environment.")
    parser.add_argument("--source-cache", help="Read pinned Git objects from an existing repository into independent hero repositories.")
    parser.add_argument("--require-gpu", action="store_true", help="Fail validation unless a visible CUDA device passes a small tensor operation.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print commands only; default. No writes, downloads or installs.")
    mode.add_argument("--execute", action="store_true", help="Actually restore the explicitly selected components.")
    args = parser.parse_args()
    components = args.components.split(",")
    if not components or any(value not in ("source", "environment", "models", "validate") for value in components):
        parser.error("Unknown restore component.")
    roles = args.model_roles.split(",")
    if not roles or any(role not in ("base", "cosmos") for role in roles):
        parser.error("Only pretrained base and cosmos roles are supported; historical checkpoints remain excluded.")
    root = Path(args.target_root)
    manifests = Path(args.manifest_dir) if args.manifest_dir else root / "manifests"
    if not manifests.is_dir() and not args.manifest_dir:
        manifests = TOOLS.parent
    try:
        restore = Restore(root, manifests, args.execute, args.conda_executable, args.source_cache)
        print(f"MODE={'EXECUTE' if args.execute else 'PLAN'} root={restore.root} components={','.join(components)}")
        print("No training or dataset downloads are performed. Historical checkpoints are never executed by this tool.")
        restore.prepare()
        for component in components:
            if component == "source":
                restore.source()
            elif component == "environment":
                restore.environment_install()
            elif component == "models":
                restore.models(roles)
            else:
                restore.validate(args.require_gpu)
        print("Selected restoration steps finished." if args.execute else "Plan only; no changes made. Add --execute on the destination after reviewing the guide.")
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
