#!/usr/bin/env python3
"""Validate versions, patches and imports offline; never load a model or dataset."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def hash_file(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    root = Path(args.target_root).resolve()
    expected_prefix = root / "Isaac-GR00T/.venv"
    if Path(sys.prefix).resolve() != expected_prefix.resolve():
        raise ValueError(f"Run using the restored virtual environment: {expected_prefix}/bin/python")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    failures = []
    if platform.python_version() != manifest["platform"]["python"]:
        failures.append("Python version differs")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        failures.append("Recorded environment requires Linux x86_64")
    additions_path = Path(args.manifest).parent / "target_environment_additions.json"
    additions = json.loads(additions_path.read_text())["packages"] if additions_path.is_file() else []
    for item in manifest["download_packages"] + additions:
        try:
            actual = importlib.metadata.version(item["name"])
            # The official flash wheel adds its build tag to the release version.
            if actual != item["version"] and not (item["name"] == "flash_attn" and actual.split("+")[0] == item["version"]):
                failures.append(f"{item['name']}: wanted {item['version']}, found {actual}")
        except importlib.metadata.PackageNotFoundError:
            failures.append(f"{item['name']}: missing")
    site_packages = expected_prefix / "lib/python3.10/site-packages"
    for patch in manifest["must_transfer_local_patches"]:
        target = site_packages / patch["relative_path_in_site_packages"]
        if not target.resolve().is_relative_to(root):
            failures.append(f"Patch path escapes hero: {target}")
        elif not target.is_file() or hash_file(target) != patch["patched_sha256"]:
            failures.append(f"Local package patch differs: {target}")
    for package in manifest["conda_python_runtime_with_ffmpeg"]:
        metadata_path = root / "runtimes/python310/conda-meta" / f"{package['name']}-{package['version']}-{package['build']}.json"
        if not metadata_path.resolve().is_relative_to(root) or not metadata_path.is_file():
            failures.append(f"Pinned runtime artifact missing: {package['name']} {package['version']} {package['build']}")
    flash = next(item for item in manifest["download_packages"] if item["name"] == "flash_attn")
    binary = site_packages / "flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so"
    if not binary.resolve().is_relative_to(root) or not binary.is_file() or hash_file(binary) != flash["installed_binary_sha256"]:
        failures.append("Installed FlashAttention CUDA binary differs from the recorded official wheel")
    for module in ("torch", "torchvision", "transformers", "flash_attn", "deepspeed", "torchcodec", "gr00t"):
        try:
            imported = importlib.import_module(module)
            origin = getattr(imported, "__file__", None)
            if origin and not Path(origin).resolve().is_relative_to(root):
                failures.append(f"Imported {module} from outside hero: {origin}")
        except Exception as error:
            failures.append(f"Import {module} failed: {type(error).__name__}: {error}")
    try:
        import torch
        visible = torch.cuda.device_count()
        cuda = {"available": torch.cuda.is_available(), "visible_device_count": visible,
                "torch_cuda": torch.version.cuda, "cxx11_abi": torch._C._GLIBCXX_USE_CXX11_ABI}
        if args.require_gpu:
            if not cuda["available"]:
                failures.append("No visible usable CUDA device")
            else:
                tensor = torch.ones((8, 8), device="cuda")
                assert (tensor @ tensor).sum().item() == 512.0
                torch.cuda.synchronize()
                cuda["small_matmul"] = "passed"
    except Exception as error:
        cuda = {"validation_error": str(error)}
        failures.append("CUDA probe failed")
    try:
        ffmpeg = subprocess.run([str(root / "runtimes/python310/bin/ffmpeg"), "-version"],
                                check=True, capture_output=True, text=True).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError) as error:
        ffmpeg = type(error).__name__
        failures.append("Pinned FFmpeg runtime probe failed")
    report = {"python": platform.python_version(), "required_pin_count": len(manifest["download_packages"]),
              "target_additional_pin_count": len(additions),
              "cuda": cuda, "ffmpeg": ffmpeg, "failures": failures,
              "scope": "Package/import validation only; no training, model loading, dataset validation or MIG batch/process tuning.",
              "sam2": "Original editable source is missing; dependent optional workflows are not validated."}
    destination = root / "logs/environment_validation.json"
    if not destination.resolve().is_relative_to(root):
        raise ValueError("Validation report escapes hero")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
