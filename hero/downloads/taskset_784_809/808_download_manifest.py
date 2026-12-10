#!/usr/bin/env python3
"""Download files from a ROBOTIS R2 share manifest without extracting archives.

Usage:
  python3 download_manifest.py Task_101010_lerobot_download_manifest.json ./Task_101010_lerobot
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def safe_output_path(root: Path, relpath: str) -> Path:
    value = str(relpath or "").strip().replace("\\", "/")
    if not value or value.startswith("/") or value.endswith("/"):
        raise ValueError(f"invalid file path: {relpath!r}")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"unsafe file path: {relpath!r}")
    return root.joinpath(*parts)


def format_bytes(value: float) -> str:
    amount = float(max(0, value))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024 or unit == "TiB":
            return f"{amount:.1f} {unit}"
        amount /= 1024
    raise AssertionError("unreachable")


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--"
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def print_progress(relpath: str, size: int, expected_size: int, started_at: float, *, final: bool) -> None:
    elapsed = max(time.monotonic() - started_at, 0.001)
    speed = size / elapsed
    if expected_size > 0:
        percent = min(100.0, size * 100.0 / expected_size)
        remaining = max(0, expected_size - size)
        eta = remaining / speed if speed > 0 else None
        amount = f"{format_bytes(size)} / {format_bytes(expected_size)}"
        line = (
            f"Downloading {relpath}: {percent:5.1f}% | {amount} | "
            f"{format_bytes(speed)}/s | ETA {format_duration(eta)}"
        )
    else:
        line = f"Downloading {relpath}: {format_bytes(size)} | {format_bytes(speed)}/s | ETA --:--"

    if sys.stdout.isatty():
        print(f"\r{line}", end="\n" if final else "", flush=True)
    else:
        print(line, flush=True)


def download_one(
    root: Path,
    item: dict,
    *,
    show_progress: bool = False,
    progress_interval: float = 1.0,
) -> tuple[str, int, Path]:
    relpath = str(item.get("path") or "")
    url = str(item.get("url") or "")
    if not url:
        raise ValueError(f"missing URL for {relpath}")
    output = safe_output_path(root, relpath)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=str(output.parent))
    size = 0
    expected_size = int(item.get("size") or 0)
    expected_sha = str(item.get("sha256") or "").strip().lower()
    digest = hashlib.sha256() if expected_sha else None
    started_at = time.monotonic()
    last_progress_at = started_at
    progress_active = False
    try:
        if show_progress:
            print_progress(relpath, 0, expected_size, started_at, final=False)
            progress_active = True
        with os.fdopen(fd, "wb") as fp:
            with urllib.request.urlopen(url, timeout=300) as response:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    fp.write(chunk)
                    size += len(chunk)
                    if digest is not None:
                        digest.update(chunk)
                    now = time.monotonic()
                    if show_progress and now - last_progress_at >= progress_interval:
                        print_progress(relpath, size, expected_size, started_at, final=False)
                        last_progress_at = now
        if expected_size and size != expected_size:
            raise ValueError(f"size mismatch for {relpath}: expected {expected_size}, got {size}")
        if digest is not None and digest.hexdigest() != expected_sha:
            raise ValueError(f"sha256 mismatch for {relpath}")
        os.replace(tmp_name, output)
        if show_progress:
            print_progress(relpath, size, expected_size, started_at, final=True)
            progress_active = False
            if digest is not None:
                print(f"SHA-256 OK: {relpath}")
        return relpath, size, output
    except Exception:
        if show_progress and progress_active and sys.stdout.isatty():
            print()
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def archive_item(manifest: dict, files: list[dict]) -> dict:
    archive = manifest.get("archive") or {}
    archive_path = str(archive.get("path") or "")
    archive_key = str(archive.get("key") or "")
    matched = next(
        (
            item
            for item in files
            if (archive_path and item.get("path") == archive_path)
            or (archive_key and item.get("key") == archive_key)
        ),
        None,
    )
    if not isinstance(matched, dict):
        if len(files) != 1:
            raise ValueError("archive manifest has no matching downloadable file")
        matched = files[0]
    return matched


def download_expanded(files: list[dict], output_root: Path) -> tuple[int, int]:
    workers = min(8, max(1, len(files)))
    done = 0
    bytes_done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_one, output_root, item) for item in files]
        for future in as_completed(futures):
            relpath, size, _path = future.result()
            done += 1
            bytes_done += size
            print(f"[{done}/{len(files)}] {relpath} ({size} bytes)")
    return done, bytes_done


def assemble(manifest: dict, stage: Path) -> tuple[int, int]:
    if manifest.get("error"):
        raise ValueError(
            f"share manifest request failed: {manifest.get('message') or manifest['error']}"
        )
    files = manifest.get("files") or []
    if not isinstance(files, list) or not files:
        raise ValueError("manifest has no files")
    storage_mode = str(manifest.get("storageMode") or "expanded_files")
    done = 0
    bytes_done = 0

    if storage_mode == "archive_zip":
        item = archive_item(manifest, files)
        relpath, size, _archive_path = download_one(stage, item, show_progress=True)
        print(f"[1/1] {relpath} ({size} bytes)")
        done += 1
        bytes_done += size
    else:
        expanded_done, expanded_bytes = download_expanded(files, stage)
        done += expanded_done
        bytes_done += expanded_bytes

    labels = manifest.get("labels")
    if isinstance(labels, dict):
        item = labels.get("archive")
        if not isinstance(item, dict):
            raise ValueError("labels manifest has no downloadable archive")
        relpath, size, _labels_path = download_one(stage, item, show_progress=True)
        print(f"[labels] {relpath} ({size} bytes)")
        done += 1
        bytes_done += size

    artifacts = manifest.get("artifacts") or []
    if not isinstance(artifacts, list):
        raise ValueError("artifacts must be a list")
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError("artifact entry must be an object")
        item = artifact.get("archive")
        if not isinstance(item, dict):
            raise ValueError("artifact has no downloadable archive")
        relpath, size, _artifact_path = download_one(stage, item, show_progress=True)
        print(f"[artifact:{artifact.get('type') or 'unknown'}] {relpath} ({size} bytes)")
        done += 1
        bytes_done += size

    return done, bytes_done


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    manifest_path = Path(sys.argv[1])
    output_root = Path(sys.argv[2]).resolve()
    if output_root.exists():
        raise SystemExit(f"output already exists; choose a new directory: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix=f".{output_root.name}.download-", dir=str(output_root.parent)) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        done, bytes_done = assemble(manifest, stage)
        stage.replace(output_root)
    print(f"Downloaded {done} archives/files, {bytes_done} bytes -> {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
