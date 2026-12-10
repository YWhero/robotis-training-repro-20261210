"""Shared run contract. No changes to historical trainers or source datasets."""
import hashlib
import json
import os
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
WORK = Path(os.environ.get('MASKED_SEQUENCE_WORK', REPO / 'outputs/masked_sequence_20261120'))
DATA = WORK / 'data'
BASE = Path('/home/k_humanoid_3/.cache/huggingface/hub/models--nvidia--GR00T-N1.7-3B/snapshots/2fc962b973bccdd5d8ce4f67cc63b264d6886495')
ENTITY = 'donggunkim-kyung-hee-university'
PROJECT = 'sh5-ttg-mask-three-stage'

def write(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n'); tmp.replace(path)

def digest(module):
    h = hashlib.sha256()
    for name, p in module.named_parameters():
        h.update(name.encode()); h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def power2(value):
    value = int(value)
    if value <= 0 or value & (value - 1):
        raise ValueError('Batch must be a positive power of two')
    return value
