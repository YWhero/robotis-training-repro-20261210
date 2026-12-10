"""Recover only this queued run's incomplete, exited writes; preserve valid checkpoints."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from common import HERO, CODE, DATA, write
from milestone import MILESTONES, validate as validate_milestone

GIB = 2**30


def event(root, action, **fields):
    record = {"utc": datetime.now(timezone.utc).isoformat(), "action": action, **fields}
    with (root / "recovery_history.jsonl").open("a") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print("RECOVERY", json.dumps(record, ensure_ascii=False), flush=True)


def active_writer(root):
    marker = str(root).encode()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            command = (proc / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if marker in command and (b"/train.py" in command or b"/publish.py" in command):
            return int(proc.name)
    return None


def complete_checkpoint(path):
    if not path.is_dir() or path.is_symlink() or not path.name.startswith("checkpoint-"):
        return False
    try:
        step = int(path.name.split("-")[-1])
        if json.loads((path / "complete.json").read_text())["step"] != step:
            return False
        state = json.loads((path / "trainer_state.json").read_text())
        if state["global_step"] != step:
            return False
        names = ("optimizer.pt", "scheduler.pt", "rng_state.pth", "config.json",
                 "processor_config.json", "statistics.json", "embodiment_id.json",
                 "model.safetensors.index.json", "recipe.json", "inference_contract.json")
        if any(not (path / name).is_file() or not (path / name).stat().st_size for name in names):
            return False
        shards = set(json.loads((path / "model.safetensors.index.json").read_text())["weight_map"].values())
        return bool(shards) and all((path / name).is_file() and (path / name).stat().st_size for name in shards)
    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
        return False


def cleanup_incomplete(root):
    for name, expected_step in (("smoke", 2), ("smoke_resume", 3)):
        path = root / name
        if path.is_dir():
            summary = path / "training_complete.json"
            try:
                info = json.loads(summary.read_text())
                valid = (info["steps"] == expected_step and info["smoke"] is True
                         and complete_checkpoint(path / f"checkpoint-{expected_step}"))
            except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
                valid = False
            if not valid:
                if path.is_symlink() or path.parent != root:
                    raise RuntimeError(f"Unsafe recovery target: {path}")
                event(root, "discard_incomplete_smoke", path=str(path))
                shutil.rmtree(path)
    training = root / "training"
    if not training.exists() or (training / "training_complete.json").is_file():
        return
    if training.is_symlink() or training.parent != root:
        raise RuntimeError(f"Unsafe training recovery target: {training}")
    valid = []
    for path in training.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        if complete_checkpoint(path):
            valid.append(path)
        else:
            if path.is_symlink() or path.parent != training:
                raise RuntimeError(f"Unsafe partial checkpoint: {path}")
            event(root, "discard_incomplete_checkpoint", path=str(path))
            shutil.rmtree(path)
    preserved=[]
    for step in MILESTONES:
        path=training/f'milestones/step_{step}'
        if path.is_dir():
            try:
                validate_milestone(path, step=step)
                preserved.append((step,path))
            except (FileNotFoundError, KeyError, ValueError, RuntimeError, json.JSONDecodeError):
                raise RuntimeError(f'Invalid preserved milestone requires inspection: {path}')
    candidates=[(int(p.name.split('-')[-1]),p) for p in valid]+preserved
    if candidates:
        event(root, "resume_from_checkpoint", path=str(max(candidates,key=lambda pair:pair[0])[1]))
        return
    # No valid optimizer state exists. Retain small evidence before a fresh start.
    evidence = root / "failed_initialization_evidence"
    evidence.mkdir(exist_ok=True)
    for name in ("recipe.json", "inference_contract.json", "wandb_run.json",
                 "first_step_gradient_audit.json", "checkpoint_status.json"):
        source = training / name
        if source.is_file():
            shutil.copy2(source, evidence / name)
    event(root, "reset_unresumable_training_initialization", path=str(training))
    shutil.rmtree(training)


def cleanup_disk_redundancy(root):
    free = shutil.disk_usage(HERO).free
    if free >= 120 * GIB:
        return
    if json.loads((DATA / "validation.json").read_text())["status"] != "pass":
        raise RuntimeError("Cannot clean archives without validated prepared data")
    for task in ("787", "788", "799", "803"):
        archive = CODE / "raw_download" / f"{task}_dataset.zip"
        if not archive.is_file():
            continue
        receipt = json.loads((CODE / "raw_download" / f"{task}_extraction_receipt.json").read_text())
        raw = HERO / "data/taskset_787_788_799_803/raw" / task
        if not raw.is_dir() or receipt["destination"] != str(raw):
            raise RuntimeError(f"Archive source not safely extracted: {task}")
        h = hashlib.sha256()
        with archive.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                h.update(block)
        if h.hexdigest() != receipt["archive_sha256"]:
            raise RuntimeError(f"Archive hash mismatch: {task}")
        archive.unlink()
        event(root, "remove_redundant_verified_download", task=task, bytes=receipt["archive_bytes"])
    if (root / "smoke_verified.json").is_file():
        for name in ("smoke", "smoke_resume"):
            path = root / name
            if path.is_dir():
                if path.is_symlink() or path.parent != root:
                    raise RuntimeError(f"Unsafe smoke cleanup target: {path}")
                event(root, "remove_verified_smoke_checkpoint", path=str(path))
                shutil.rmtree(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    if not root.is_relative_to(HERO) or not (root / "queue_plan.json").is_file():
        raise RuntimeError("Recovery limited to a planned hero run")
    writer = active_writer(root)
    if writer:
        raise RuntimeError(f"Refusing recovery while an owned training/upload writer is active: {writer}")
    cleanup_incomplete(root)
    cleanup_disk_redundancy(root)
    write(root / "last_recovery_check.json", {"utc": datetime.now(timezone.utc).isoformat(),
        "disk_free_gib": round(shutil.disk_usage(HERO).free / GIB, 2)})


if __name__ == "__main__":
    main()
