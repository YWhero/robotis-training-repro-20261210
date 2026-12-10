"""Preserve complete training milestones outside Trainer's rotation glob."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

MILESTONES = (20000, 40000, 60000, 100000)


def validate(path, *, step=20000, spatial_forcing=False):
    path = Path(path)
    if step not in MILESTONES or path.is_symlink() or not path.is_dir():
        raise RuntimeError(f"Missing or unsafe milestone checkpoint: {path}")
    if json.loads((path / "complete.json").read_text())["step"] != step:
        raise RuntimeError(f"Wrong checkpoint completion step: {path}")
    if json.loads((path / "trainer_state.json").read_text())["global_step"] != step:
        raise RuntimeError(f"Wrong trainer state step: {path}")
    required = ("config.json", "model.safetensors.index.json", "processor_config.json",
                "statistics.json", "embodiment_id.json", "optimizer.pt", "scheduler.pt",
                "rng_state.pth", "recipe.json", "dataset_receipt.json",
                "inference_contract.json")
    if spatial_forcing:
        required += ("sf_projector.pt",)
    if any(not (path / name).is_file() or not (path / name).stat().st_size for name in required):
        raise RuntimeError(f"Incomplete resumable milestone checkpoint: {path}")
    shards = set(json.loads((path / "model.safetensors.index.json").read_text())["weight_map"].values())
    if not shards or any(not (path / name).is_file() or not (path / name).stat().st_size for name in shards):
        raise RuntimeError(f"Incomplete model shards: {path}")
    return path


def preserve(output, *, step=20000, spatial_forcing=False):
    output = Path(output).resolve()
    if step not in MILESTONES:
        raise ValueError(f"Unplanned milestone: {step}")
    target = output / f"milestones/step_{step}"
    if target.exists() or target.is_symlink():
        return validate(target, step=step, spatial_forcing=spatial_forcing)
    source = validate(output / f"checkpoint-{step}", step=step, spatial_forcing=spatial_forcing)
    parent = target.parent
    parent.mkdir(exist_ok=True)
    temporary = parent / f".step_{step}.incomplete"
    if temporary.exists() or temporary.is_symlink():
        if temporary.is_symlink() or not temporary.is_dir():
            raise RuntimeError(f"Unsafe temporary milestone: {temporary}")
        shutil.rmtree(temporary)
    # Immutable checkpoint payloads are hardlinked, so Trainer can rotate its
    # checkpoint-* directory without copying another full model to disk.
    shutil.copytree(source, temporary, copy_function=os.link)
    validate(temporary, step=step, spatial_forcing=spatial_forcing)
    temporary.replace(target)
    receipt = {"step": step, "path": str(target), "source": str(source),
               "preservation": "hardlink", "utc": datetime.now(timezone.utc).isoformat()}
    marker = output / f"milestone_{step}.json"
    pending = marker.with_name(marker.name + ".writing")
    pending.write_text(json.dumps(receipt, indent=2) + "\n")
    pending.replace(marker)
    return target


def validate_all(output, *, steps=MILESTONES, spatial_forcing=False):
    output = Path(output)
    return {step: validate(output / f"milestones/step_{step}", step=step,
                           spatial_forcing=spatial_forcing) for step in steps}
