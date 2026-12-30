"""SH5 action training utilities."""

import hashlib
import json
import os
from pathlib import Path
import torch

BASE = Path(os.environ["GROOT_BASE"])
DATA = Path(os.environ["SH5_DATA"])


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def digest(module):
    h = hashlib.sha256()
    for name, p in module.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def power2(value):
    value = int(value)
    if value <= 0 or value & (value - 1):
        raise ValueError("Batch must be a positive power of two")
    return value
