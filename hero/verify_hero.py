#!/usr/bin/env python3
"""Verify an extracted hero setup payload without installing or downloading anything."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify(root: Path) -> dict:
    inventory = json.loads((root / "payload_inventory.json").read_text())
    failures = []
    for record in inventory["files"]:
        path = root / record["path"]
        if not path.resolve().is_relative_to(root.resolve()):
            failures.append(f"out-of-root path: {record['path']}")
        elif not path.is_file() or path.is_symlink():
            failures.append(f"missing/nonregular file: {record['path']}")
        elif path.stat().st_size != record["size"] or digest(path) != record["sha256"]:
            failures.append(f"size/hash mismatch: {record['path']}")
    return {"ok": not failures, "checked_files": len(inventory["files"]), "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = verify(args.target_root.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
