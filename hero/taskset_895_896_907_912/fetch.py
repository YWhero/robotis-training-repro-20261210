"""Download the four shared LeRobot archives and extract verified payloads safely."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import zipfile

HERO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
DOWNLOAD = HERE
RAW = HERO / "data/taskset_895_896_907_912/raw"
TASKS = ("895", "896", "907", "912")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def fetch(task):
    manifest = json.loads((DOWNLOAD / f"{task}_manifest.json").read_text())
    if (manifest.get("storageMode") != "archive_zip" or len(manifest.get("files", [])) != 1
            or not manifest.get("datasetId", "").startswith(f"Task_000{task}_")):
        raise ValueError(f"Unexpected manifest for {task}")
    entry = manifest["files"][0]
    if entry["path"] != "dataset.zip":
        raise ValueError("Unexpected archive path")
    archive = DOWNLOAD / f"{task}_dataset.zip"
    if not archive.is_file() or archive.stat().st_size != entry["size"]:
        partial = archive.with_suffix(".zip.partial")
        url = entry["url"]
        if any(char in url for char in ('"', "\\", "\n", "\r")):
            raise ValueError("Malformed signed URL")
        subprocess.run(
            ["curl", "-fLsS", "--retry", "5", "--retry-delay", "3", "-C", "-",
             "--connect-timeout", "20", "--max-time", "3600", "--config", "-", "-o", str(partial)],
            input=f'url = "{url}"\n', text=True, check=True,
        )
        if partial.stat().st_size != entry["size"]:
            raise ValueError(f"Archive length mismatch: {task}")
        partial.replace(archive)
    checksum = sha256(archive)
    if checksum != entry["sha256"]:
        raise ValueError(f"Archive checksum mismatch: {task}")
    target = RAW / task
    receipt = DOWNLOAD / f"{task}_extraction_receipt.json"
    if target.exists():
        if not receipt.is_file() or json.loads(receipt.read_text())["archive_sha256"] != checksum:
            raise RuntimeError(f"Existing extraction needs inspection: {target}")
        print("VERIFIED_EXISTING", task, flush=True)
        return
    with zipfile.ZipFile(archive) as source:
        items = source.infolist()
        expanded = sum(item.file_size for item in items)
        if shutil.disk_usage(HERO).free < expanded + 90 * 2**30:
            raise RuntimeError("Insufficient disk reserve for extraction and checkpointing")
        names = set()
        for item in items:
            p = PurePosixPath(item.filename)
            if (p.is_absolute() or ".." in p.parts or "\\" in item.filename or
                    ":" in item.filename or item.filename in names or
                    stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError(f"Unsafe archive member: {item.filename!r}")
            names.add(item.filename)
        stage = RAW / f".{task}.extracting"
        if stage.exists():
            raise RuntimeError(f"Existing interrupted extraction needs inspection: {stage}")
        stage.mkdir(parents=True)
        try:
            for item in items:
                dest = stage / item.filename
                if item.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(item) as src, dest.open("xb") as dst:
                        shutil.copyfileobj(src, dst, 4 * 1024**2)
            if source.testzip() is not None:
                raise ValueError("ZIP CRC validation failed")
            stage.replace(target)
        except BaseException:
            shutil.rmtree(stage)
            raise
    receipt.write_text(json.dumps({"task": task, "dataset_id": manifest["datasetId"],
        "archive_sha256": checksum, "archive_bytes": archive.stat().st_size,
        "uncompressed_bytes": expanded, "member_count": len(items),
        "destination": str(target)}, indent=2) + "\n")
    print("EXTRACTED", task, len(items), expanded, flush=True)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, TASKS))
