"""Verify and safely expand the four user-selected MCAP archives."""

import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

HERO = Path(__file__).resolve().parents[1]
DOWNLOAD = HERO / "data/taskset_786_790_864_866/raw_download"
RAW = HERO / "data/taskset_786_790_864_866/raw"
TASKS = ("786", "790", "864", "866")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(task):
    manifest = json.loads((DOWNLOAD / f"{task}_manifest.json").read_text())
    if manifest["storageMode"] != "archive_zip" or len(manifest["files"]) != 1:
        raise ValueError(f"Unexpected archive manifest: {task}")
    item = manifest["files"][0]
    archive = DOWNLOAD / task / "dataset.zip"
    if archive.stat().st_size != item["size"] or sha256(archive) != item["sha256"]:
        raise ValueError(f"Archive size or SHA-256 mismatch: {task}")
    destination = RAW / task
    receipt = DOWNLOAD / f"{task}_extraction_receipt.json"
    if destination.exists():
        if not receipt.exists() or json.loads(receipt.read_text())["archive_sha256"] != item["sha256"]:
            raise ValueError(f"Unverified prior extraction: {destination}")
        return
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        names = set()
        for member in members:
            name = member.filename
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name
                    or stat.S_ISLNK(member.external_attr >> 16) or name in names):
                raise ValueError(f"Unsafe ZIP member: {name}")
            names.add(name)
        expanded_bytes = sum(member.file_size for member in members)
        if shutil.disk_usage(HERO).free < expanded_bytes + 90 * 2**30:
            raise RuntimeError("Insufficient space for extraction and training reserve")
        RAW.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{task}.extract-", dir=RAW) as temp:
            stage = Path(temp) / task
            stage.mkdir()
            for member in members:
                target = stage / member.filename
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(member) as src, target.open("xb") as dst:
                        shutil.copyfileobj(src, dst, 4 * 1024**2)
            stage.rename(destination)
    result = dict(task=task, dataset_id=manifest["datasetId"], archive_sha256=item["sha256"],
                  archive_bytes=item["size"], expanded_bytes=expanded_bytes,
                  member_count=len(members), zip_crc_checked_during_extraction=True,
                  destination=str(destination))
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    for task_id in TASKS:
        extract(task_id)
