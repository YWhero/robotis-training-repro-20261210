"""Fetch the five user-selected manifests, verify archives, and extract safely."""
import concurrent.futures
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import zipfile

HERO = Path(__file__).resolve().parents[1]
DOWNLOAD = HERO / "downloads/taskset_762_824"
RAW = HERO / "data/taskset_762_824/raw"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def fetch(task):
    manifest = json.loads((DOWNLOAD / f"{task}_manifest.json").read_text())
    if manifest["storageMode"] != "archive_zip" or len(manifest["files"]) != 1:
        raise ValueError("Review non-archive manifest before downloading")
    entry = manifest["files"][0]
    archive = DOWNLOAD / f"{task}_dataset.zip"
    if not archive.exists() or archive.stat().st_size != entry["size"]:
        partial = archive.with_suffix(".zip.partial")
        # Send signed URL through stdin, never a log, command line, or public artifact.
        url = entry["url"]
        if any(x in url for x in ['"', '\n', '\r', '\\']):
            raise ValueError("Unexpected download URL")
        subprocess.run(["curl", "-fLsS", "--retry", "5", "--retry-delay", "3",
                        "--connect-timeout", "20", "--max-time", "3600", "--config", "-",
                        "-o", str(partial)], input=f'url = "{url}"\n', text=True, check=True)
        if partial.stat().st_size != entry["size"]:
            raise ValueError(f"Archive size mismatch: {task}")
        partial.rename(archive)
    checksum = digest(archive)
    if checksum != entry["sha256"]:
        raise ValueError(f"Archive SHA256 mismatch: {task}")
    destination = RAW / task
    receipt = DOWNLOAD / f"{task}_extraction_receipt.json"
    if destination.exists():
        if not receipt.exists():
            raise ValueError(f"Unacknowledged previous extraction: {destination}")
        print(f"Reuse verified extraction task={task}", flush=True)
        return
    with zipfile.ZipFile(archive) as source:
        items = source.infolist()
        required = sum(item.file_size for item in items)
        if shutil.disk_usage(HERO).free < required + 56 * 2**30:
            raise RuntimeError("Need extraction space plus 56GiB training/checkpoint reserve")
        seen = set()
        for item in items:
            path = PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in item.filename or ":" in item.filename:
                raise ValueError("Unsafe ZIP member")
            if stat.S_ISLNK(item.external_attr >> 16) or item.filename in seen:
                raise ValueError("ZIP symlink or duplicate member")
            seen.add(item.filename)
        destination.mkdir(parents=True)
        for item in items:
            target = destination / item.filename
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 4 * 1024**2)
        result = {"task": task, "dataset_id": manifest["datasetId"], "category": manifest["category"],
                  "archive_sha256": checksum, "archive_bytes": archive.stat().st_size,
                  "uncompressed_bytes": required, "member_count": len(items),
                  "zip_crc_verified": True, "destination": str(destination)}
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        for _ in pool.map(fetch, ["762", "773", "821", "822", "824"]):
            pass
