"""Safely unpack user-authorized data archives only inside the private hero root."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

HERO = Path(__file__).resolve().parents[1]

def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()

def restore(archive, destination, receipt):
    for path in (archive, destination, receipt):
        if not path.resolve().is_relative_to(HERO):
            raise ValueError(f"Path outside hero: {path}")
    if destination.exists():
        raise FileExistsError(destination)
    temporary = destination.with_name(destination.name + f".extracting-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(temporary)
    with zipfile.ZipFile(archive) as source:
        items = source.infolist()
        seen = set()
        for item in items:
            path = PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in item.filename or ":" in item.filename:
                raise ValueError(f"Invalid archive path: {item.filename}")
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f"Archive symlink is not accepted: {item.filename}")
            if item.filename in seen:
                raise ValueError(f"Duplicate archive member: {item.filename}")
            seen.add(item.filename)
        required = sum(item.file_size for item in items)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if required + 2 * 1024**3 > shutil.disk_usage(destination.parent).free:
            raise RuntimeError("Insufficient extraction space")
        temporary.mkdir()
        manifest = {}
        for item in items:
            target = temporary / item.filename
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            value = hashlib.sha256()
            with source.open(item) as stream, target.open("xb") as output:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    output.write(chunk)
                    value.update(chunk)
            manifest[item.filename] = {"size": item.file_size, "sha256": value.hexdigest()}
        temporary.rename(destination)
    result = {"archive": str(archive), "archive_bytes": archive.stat().st_size,
              "archive_sha256": digest(archive), "destination": str(destination),
              "uncompressed_bytes": required, "file_count": len(manifest),
              "zip_member_crc_verified": True, "files": manifest}
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key:value for key,value in result.items() if key != "files"}), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    restore(args.archive, args.destination, args.receipt)
