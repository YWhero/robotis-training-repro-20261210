"""Make an immutable-source SF checkpoint alias for a batch-size transition.

Only the alias's trainer_state.json and recipe.json are rewritten. Model,
optimizer, scheduler, RNG, and projector files remain hardlinked to the source.
This is needed because Transformers restores train_batch_size from the saved
TrainerState before constructing its resumed dataloader.
"""

import argparse
import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

from common import HERO
from extend_100k import EXPECTED, valid_checkpoint


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomically(path, value):
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def require_resumable(path, step):
    if not valid_checkpoint(path, expected_step=step):
        raise RuntimeError(f"Incomplete checkpoint: {path}")
    if read_json(path / "complete.json").get("resumable") is not True:
        raise RuntimeError(f"Checkpoint is not marked resumable: {path}")
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "sf_projector.pt",
                 "recipe.json", "trainer_state.json", "complete.json"):
        file = path / name
        if not file.is_file() or file.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty checkpoint file: {file}")


def rename_noreplace(source, destination):
    """Publish the complete alias atomically, refusing an existing target."""
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = libc.renameat2
    renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                          ctypes.c_char_p, ctypes.c_uint)
    renameat2.restype = ctypes.c_int
    at_fdcwd, rename_noreplace_flag = -100, 1
    result = renameat2(at_fdcwd, os.fsencode(source), at_fdcwd,
                       os.fsencode(destination), rename_noreplace_flag)
    if result == 0:
        return
    code = ctypes.get_errno()
    if code not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
        raise OSError(code, os.strerror(code), str(destination))
    # Lustre may not implement RENAME_NOREPLACE. Reserve the empty destination
    # exclusively under the caller's flock, then rename over only our own
    # reserved inode. The complete staged directory becomes visible at once.
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    reserved = destination.stat()
    try:
        current = destination.stat()
        if (current.st_dev, current.st_ino) != (reserved.st_dev, reserved.st_ino) or any(destination.iterdir()):
            raise RuntimeError("Reserved alias destination changed before publication")
        os.rename(source, destination)
    except Exception:
        if destination.is_dir() and not destination.is_symlink():
            current = destination.stat()
            if (current.st_dev, current.st_ino) == (reserved.st_dev, reserved.st_ino) and not any(destination.iterdir()):
                destination.rmdir()
        raise


def checked_paths(source_argument, target_argument):
    source_argument = Path(source_argument).absolute()
    target_argument = Path(target_argument).absolute()
    if source_argument.is_symlink() or target_argument.is_symlink():
        raise ValueError("Checkpoint source and target must not be symlinks")
    source = source_argument.resolve(strict=True)
    output = EXPECTED.resolve(strict=True)
    if source.parent != output or not source.is_dir() or not source.name.startswith("checkpoint-"):
        raise ValueError("Source must be a direct SF training checkpoint")
    step = int(source.name.removeprefix("checkpoint-"))
    require_resumable(source, step)
    for entry in source.rglob("*"):
        if entry.is_symlink():
            raise ValueError(f"Source checkpoint contains a symlink: {entry}")

    continuation = output / "continuation_resume"
    if continuation.is_symlink():
        raise ValueError("Continuation directory is a symlink")
    continuation.mkdir(exist_ok=True)
    if target_argument.name != source.name:
        raise ValueError("Alias must retain the checkpoint-<step> directory name")
    if not target_argument.parent.resolve().is_relative_to(continuation.resolve()):
        raise ValueError("Alias target must be inside this run's continuation_resume")
    parent = target_argument.parent
    while parent != continuation:
        if parent.is_symlink():
            raise ValueError(f"Alias parent is a symlink: {parent}")
        parent = parent.parent
    target_argument.parent.mkdir(parents=True, exist_ok=True)
    if target_argument.resolve() == source:
        raise ValueError("Alias target equals source")
    if not target_argument.is_relative_to(HERO):
        raise ValueError("Alias target is outside hero")
    return source, target_argument, step, continuation


def validate_alias(source, target, step, transition):
    require_resumable(source, step)
    require_resumable(target, step)
    if read_json(target / "batch_transition.json") != transition:
        raise RuntimeError("Alias transition receipt does not match")
    state = read_json(target / "trainer_state.json")
    recipe = read_json(target / "recipe.json")
    if (state["global_step"] != step or state["train_batch_size"] != transition["new_micro_batch"]
            or recipe["micro_batch"] != transition["new_micro_batch"]
            or recipe["gradient_accumulation_steps"] != transition["new_gradient_accumulation_steps"]
            or recipe["effective_batch"] != transition["effective_batch"]
            or recipe.get("batch_transition") != transition):
        raise RuntimeError("Alias TrainerState/recipe batch settings disagree")
    if (sha256(source / "trainer_state.json") != transition["source_trainer_state_sha256"]
            or sha256(source / "recipe.json") != transition["source_recipe_sha256"]):
        raise RuntimeError("Source metadata changed while preparing alias")
    for entry in source.rglob("*"):
        if not entry.is_file():
            continue
        relative = entry.relative_to(source)
        alias_entry = target / relative
        if relative.name in ("trainer_state.json", "recipe.json"):
            if entry.stat().st_ino == alias_entry.stat().st_ino:
                raise RuntimeError(f"Alias metadata still hardlinked to source: {relative}")
        elif not alias_entry.is_file() or (entry.stat().st_dev, entry.stat().st_ino) != (
                alias_entry.stat().st_dev, alias_entry.stat().st_ino):
            raise RuntimeError(f"Alias payload is not hardlinked to source: {relative}")
    return target


def make_alias(source_argument, target_argument, micro_batch, effective_batch=32):
    if micro_batch not in (2, 4) or effective_batch != 32:
        raise ValueError("Only microbatch 2 or 4 with effective batch 32 is supported")
    source, target, step, continuation = checked_paths(source_argument, target_argument)
    lock_path = continuation / ".batch_resume.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source_state = read_json(source / "trainer_state.json")
        source_recipe = read_json(source / "recipe.json")
        old_batch = source_recipe["micro_batch"]
        old_accumulation = source_recipe["gradient_accumulation_steps"]
        if (old_batch not in (2, 4) or source_recipe["effective_batch"] != effective_batch
                or old_accumulation != effective_batch // old_batch
                or source_state["train_batch_size"] != old_batch
                or source_state["global_step"] != step):
            raise RuntimeError("Source batch settings are inconsistent")
        transition = {
            "step": step,
            "source_checkpoint": str(source),
            "target_checkpoint": str(target),
            "old_micro_batch": old_batch,
            "old_gradient_accumulation_steps": old_accumulation,
            "new_micro_batch": micro_batch,
            "new_gradient_accumulation_steps": effective_batch // micro_batch,
            "effective_batch": effective_batch,
            "source_trainer_state_sha256": sha256(source / "trainer_state.json"),
            "source_recipe_sha256": sha256(source / "recipe.json"),
        }
        if target.exists() or target.is_symlink():
            if target.is_symlink() or not target.is_dir():
                raise FileExistsError(f"Unsafe existing alias target: {target}")
            return validate_alias(source, target, step, transition)

        stage = target.with_name(f".{target.name}.{uuid.uuid4().hex}.incomplete")
        try:
            shutil.copytree(source, stage, copy_function=os.link)
            # These two files were hardlinked by copytree. Unlink the alias
            # first so the immutable source metadata cannot be modified.
            (stage / "trainer_state.json").unlink()
            source_state["train_batch_size"] = micro_batch
            write_json_atomically(stage / "trainer_state.json", source_state)
            (stage / "recipe.json").unlink()
            source_recipe["micro_batch"] = micro_batch
            source_recipe["gradient_accumulation_steps"] = effective_batch // micro_batch
            source_recipe["batch_transition"] = transition
            write_json_atomically(stage / "recipe.json", source_recipe)
            write_json_atomically(stage / "batch_transition.json", transition)
            validate_alias(source, stage, step, transition)
            rename_noreplace(stage, target)
            return validate_alias(source, target, step, transition)
        finally:
            if stage.is_dir() and not stage.is_symlink():
                shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--micro-batch", type=int, choices=(2, 4), required=True)
    parser.add_argument("--effective-batch", type=int, default=32)
    args = parser.parse_args()
    alias = make_alias(args.source, args.target, args.micro_batch, args.effective_batch)
    print("BATCH_RESUME_ALIAS_READY", alias, flush=True)


if __name__ == "__main__":
    main()
