"""Materialize the verified training snapshot outside both source trees."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent


def prepare(destination):
    source = HERE.parent / "Isaac-GR00T-robotis"
    locked = json.loads((HERE / "source-lock.json").read_text())
    files = {}
    for name, expected in locked.items():
        archived = HERE / "archive" / name
        path = archived if archived.is_file() else source / name
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected version of {path}")
        files[name] = data

    # Change the data contract only in a fresh run directory. Keep both original trees intact.
    config = "scripts/train_task905_ttg.py"
    text = files[config].decode()
    start = text.index("    # Same head camera")
    end = text.index("    cfg.data.modality_configs", start)
    text = text[:start] + '''    if mods["video"].modality_keys != ["cam_left_head", "cam_left_wrist", "cam_right_wrist"]:
        raise ValueError("Expected head, left wrist, right wrist in that order")
''' + text[end:]
    start = text.index("BASE = Path(")
    end = text.index("LAST_TRAINER =", start)
    files[config] = (text[:start] + '''BASE = Path(os.environ["GROOT_BASE"])
COSMOS = Path(os.environ["GROOT_COSMOS"])
''' + text[end:]).encode()
    common = "scripts/masked_sequence/common.py"
    text = files[common].decode()
    files[common] = (text[:text.index("BASE = Path(")] + '''BASE = Path(os.environ["GROOT_BASE"])
DATA = Path(os.environ["SH5_DATA"])
''' + text[text.index("def write("):]).encode()
    action = "scripts/masked_sequence/action.py"
    files[action] = files[action].replace(b"TTG_USE_WANDB='0' if args.probe else '1'", b"TTG_USE_WANDB='0'")
    # A one-step probe must update the action weights on its only optimizer step.
    warmup = b"cfg.training.warmup_ratio=min(0.05,1000/args.steps)"
    if files[action].count(warmup) != 1:
        raise ValueError(f"Expected one warmup assignment in {action}")
    files[action] = files[action].replace(
        warmup, b"cfg.training.warmup_ratio = 0.0 if args.probe else min(0.05, 1000 / args.steps)"
    )
    destination.mkdir(parents=True, exist_ok=False)
    for name, payload in files.items():
        if name.endswith(".py"):
            compile(payload, name, "exec")
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    print(f"Verified {len(files)} files. Three-camera trainer ready in {destination}")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
