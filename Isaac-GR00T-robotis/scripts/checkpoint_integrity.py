"""Validate complete trainer checkpoints before handover or resume."""

import hashlib
import json
from pathlib import Path
import struct


def verify_checkpoint(path, step, hashes=False):
    path = Path(path)
    required = [
        "config.json",
        "processor_config.json",
        "statistics.json",
        "embodiment_id.json",
        "trainer_state.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
    ]
    for name in required:
        if not (path / name).is_file() or (path / name).stat().st_size == 0:
            raise ValueError(f"Missing or empty checkpoint file: {name}")
    for name in required[:5]:
        json.loads((path / name).read_text())
    assert json.loads((path / "trainer_state.json").read_text())["global_step"] == step
    weights = sorted(path.glob("*.safetensors"))
    assert weights, "Missing model weights"
    keys = set()
    for file in weights:
        with file.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            assert 0 < header_size < file.stat().st_size
            header = json.loads(stream.read(header_size))
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        assert tensors
        assert file.stat().st_size == 8 + header_size + max(
            v["data_offsets"][1] for v in tensors.values()
        )
        keys.update(tensors)
    index = path / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        assert set(mapping) == keys
        assert all((path / file).is_file() for file in mapping.values())
    result = {"step": step, "path": str(path), "complete": True, "weight_tensors": len(keys)}
    if hashes:
        result["sha256"] = {}
        for file in sorted(path.rglob("*")):
            if file.is_file():
                digest = hashlib.sha256()
                with file.open("rb") as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        digest.update(block)
                result["sha256"][str(file.relative_to(path))] = digest.hexdigest()
    return result
