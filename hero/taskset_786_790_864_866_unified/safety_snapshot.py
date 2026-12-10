"""Keep one resumable SF checkpoint across Trainer's delete-before-save rotation.

This watcher never writes to a training checkpoint. It hardlinks immutable files
into a separate directory and publishes each snapshot only after validation.
Run it in a separate process while the SF continuation is active.
"""

import argparse
from datetime import datetime, timezone
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import time
import uuid

from common import HERO
from extend_100k import EXPECTED
from batch_resume import rename_noreplace


REQUIRED = (
    "complete.json", "trainer_state.json", "recipe.json", "config.json",
    "model.safetensors.index.json", "optimizer.pt", "scheduler.pt",
    "rng_state.pth", "sf_projector.pt", "statistics.json",
    "processor_config.json", "embodiment_id.json", "dataset_receipt.json",
    "inference_contract.json",
)
RECEIPT = "safety_snapshot.json"
GIB = 2**30
TRANSIENT_FS_ERRORS = {errno.EAGAIN, errno.EBUSY, errno.EINTR, errno.EIO,
                       errno.ENOSPC, errno.EDQUOT, errno.ESTALE, errno.ETIMEDOUT}


def read(path):
    return json.loads(path.read_text())


def open_watcher_lock(guard):
    """Open the watcher-owned lock without following a substituted symlink."""
    fd = os.open(Path(guard) / ".watcher.lock",
                 os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("Safety watcher lock is not a regular file")
    return os.fdopen(fd, "a")


def checkpoint_step(path):
    if not path.name.startswith("checkpoint-"):
        raise ValueError(f"Not a checkpoint directory: {path}")
    suffix = path.name[len("checkpoint-"):]
    if not suffix.isdecimal() or suffix.startswith("0"):
        raise ValueError(f"Invalid checkpoint step: {path}")
    return int(suffix)


def validate_checkpoint(path, *, receipt=False, expected_step=None):
    """Require a complete, regular-file, resumable checkpoint; reject symlinks."""
    path = Path(path)
    step = checkpoint_step(path) if expected_step is None else expected_step
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Unsafe checkpoint directory: {path}")
    for entry in path.rglob("*"):
        if entry.is_symlink():
            raise ValueError(f"Symlink in checkpoint: {entry}")
        mode = entry.lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError(f"Special file in checkpoint: {entry}")
    for name in REQUIRED:
        entry = path / name
        if (entry.is_symlink() or not entry.is_file()
                or not stat.S_ISREG(entry.lstat().st_mode)
                or entry.stat().st_size == 0):
            raise ValueError(f"Missing/empty checkpoint file: {entry}")
    marker = read(path / "complete.json")
    state = read(path / "trainer_state.json")
    recipe = read(path / "recipe.json")
    if (marker.get("step") != step or marker.get("resumable") is not True
            or state.get("global_step") != step
            or state.get("train_batch_size") != recipe.get("micro_batch")
            or recipe.get("effective_batch") != 32
            or recipe.get("gradient_accumulation_steps") * recipe.get("micro_batch") != 32):
        raise ValueError(f"Inconsistent checkpoint metadata: {path}")
    shards = set(read(path / "model.safetensors.index.json")["weight_map"].values())
    if not shards or any(Path(name).name != name for name in shards):
        raise ValueError(f"Unsafe model shard name: {path}")
    if any(not (path / name).is_file() or (path / name).stat().st_size == 0 for name in shards):
        raise ValueError(f"Missing model shard: {path}")
    if receipt:
        note = read(path / RECEIPT)
        if (note.get("step") != step or note.get("mode") != "hardlink"
                or note.get("source_checkpoint") != str(path.parent.parent / path.name)):
            raise ValueError(f"Invalid safety snapshot receipt: {path}")
    return step


def validate_alias(path, output):
    output = Path(output)
    guard = output / "safety_resume"
    path = Path(path)
    if (guard.is_symlink() or path.is_symlink() or path.parent != guard
            or guard.parent != output):
        raise ValueError(f"Unsafe safety alias path: {path}")
    return validate_checkpoint(path, receipt=True)


def projected_resume_reserve(path):
    """One full save, the Trainer's 28 GiB floor, plus 20 GiB shared-FS margin."""
    path = Path(path)
    step = read(path / "trainer_state.json")["global_step"]
    validate_checkpoint(path, expected_step=step)
    bytes_to_save = sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())
    return max(70 * GIB, bytes_to_save + 48 * GIB)


def snapshot_once(output):
    """Publish a newer complete checkpoint and then release older owned aliases."""
    output = Path(output).absolute()
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f"Unsafe training output: {output}")
    guard = output / "safety_resume"
    if guard.is_symlink():
        raise ValueError(f"Unsafe safety directory: {guard}")
    guard.mkdir(exist_ok=True)
    if guard.resolve() != output.resolve() / "safety_resume":
        raise ValueError("Safety directory resolved outside training output")
    with open_watcher_lock(guard) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        aliases = []
        for path in guard.iterdir():
            if path.name == ".watcher.lock":
                continue
            if path.name.startswith(".checkpoint-") and path.name.endswith(".incomplete"):
                # Failed staging is retained for diagnosis. Never delete unknown
                # paths or let an incomplete staging directory masquerade as an alias.
                if path.is_symlink() or not path.is_dir():
                    raise ValueError(f"Unsafe safety staging path: {path}")
                continue
            aliases.append((validate_alias(path, output), path))
        latest_alias_step = max((step for step, _ in aliases), default=0)
        if latest_alias_step:
            # A prior watcher may have been interrupted after publishing the
            # newer alias but before retiring its predecessor.
            latest = next(path for step, path in aliases if step == latest_alias_step)
            validate_alias(latest, output)
            for old_step, old in aliases:
                if old_step < latest_alias_step:
                    validate_alias(old, output)
                    shutil.rmtree(old)
            aliases = [(latest_alias_step, latest)]
        sources = []
        for path in output.glob("checkpoint-*"):
            if path.is_symlink():
                raise ValueError(f"Symlink direct checkpoint: {path}")
            try:
                step = checkpoint_step(path)
            except ValueError:
                continue
            if step <= latest_alias_step:
                continue
            try:
                validate_checkpoint(path)
            except (FileNotFoundError, OSError, ValueError, KeyError, TypeError,
                    json.JSONDecodeError):
                # A checkpoint may be in the middle of a save; its marker is
                # only published at the end. Keep the preceding safety alias.
                continue
            sources.append((step, path))
        if not sources:
            return latest_alias_step or None
        step, source = max(sources)
        target = guard / source.name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Safety alias unexpectedly exists: {target}")
        stage = guard / f".{source.name}.{uuid.uuid4().hex}.incomplete"
        try:
            try:
                shutil.copytree(source, stage, copy_function=os.link, symlinks=True)
                # The source may disappear during hardlinking, but a full copied
                # marker and all required files still prove a complete snapshot.
                note = {"step": step, "mode": "hardlink",
                        "source_checkpoint": str(source),
                        "created_utc": datetime.now(timezone.utc).isoformat()}
                (stage / RECEIPT).write_text(json.dumps(note, sort_keys=True) + "\n")
                validate_checkpoint(stage, receipt=False, expected_step=step)
            except (FileNotFoundError, shutil.Error, ValueError, KeyError,
                    json.JSONDecodeError):
                try:
                    validate_checkpoint(source)
                except (FileNotFoundError, OSError, ValueError, KeyError,
                        TypeError, json.JSONDecodeError):
                    # Trainer started deleting this source during the hardlink
                    # pass. Keep the previous alias and retry the next save.
                    return latest_alias_step or None
                raise
            rename_noreplace(stage, target)
            validate_alias(target, output)
            for old_step, old in aliases:
                if old_step < step:
                    validate_alias(old, output)
                    shutil.rmtree(old)
            return step
        finally:
            if stage.is_dir() and not stage.is_symlink():
                shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not 5 <= args.interval <= 60:
        raise ValueError("Snapshot interval must be between 5 and 60 seconds")
    if (args.output.is_symlink() or args.output.resolve() != EXPECTED.resolve()
            or Path("/etc/hostname").read_text().strip() != "Robotis"
            or "docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope"
            not in Path("/proc/1/cgroup").read_text()):
        raise RuntimeError("Wrong SF output or container")
    last_reported = None
    while True:
        try:
            step = snapshot_once(args.output)
        except OSError as exc:
            if args.once or exc.errno not in TRANSIENT_FS_ERRORS:
                raise
            print(f"SAFETY_SNAPSHOT_RETRY utc={datetime.now(timezone.utc).isoformat()} "
                  f"errno={exc.errno} error={type(exc).__name__}", flush=True)
            time.sleep(args.interval)
            continue
        if step and step != last_reported:
            print(f"SAFETY_SNAPSHOT_READY step={step}", flush=True)
            last_reported = step
        if args.once:
            return
        complete = args.output / "training_complete.json"
        if complete.is_file() and read(complete).get("steps") == 100000:
            if step != 100000:
                raise RuntimeError("100k completion receipt without final safety snapshot")
            print("SAFETY_WATCHER_DONE step=100000", flush=True)
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
