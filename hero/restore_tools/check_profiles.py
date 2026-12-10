#!/usr/bin/env python3
"""Inspect all migrated training profiles and weight headers without GPU/model loading."""
import datetime
import json
import math
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "three_cam": "groot_workspace/train_groot_n17_3cam_mask_vlm.sh",
    "right_arm_730": "groot_workspace/train_groot_n17.sh",
    "right_arm_726": "groot_workspace/train_groot_n17_726_729_right_arm_only.sh",
    "tune_h20_base": "grootn1.7_tune/train_groot_n17_3cam_arms16_h20_basevision.sh",
    "tune_h20_stage1": "grootn1.7_tune/train_groot_n17_3cam_arms16_h20_stage1vision.sh",
    "tune_h40_stage1": "grootn1.7_tune/train_groot_n17_3cam_arms16_h40_stage1vision.sh",
}


def inside(path):
    path = Path(path)
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"Path escapes hero: {path}")
    return path


def weight_header(path):
    """Read only the safetensors JSON header, then validate shapes and file bounds."""
    path = inside(path)
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        if length > 32 * 1024 * 1024:
            raise ValueError(f"Unreasonable safetensors header: {path}")
        header = json.loads(stream.read(length))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    bits = {"BOOL": 8, "U8": 8, "I8": 8, "I16": 16, "I32": 32, "I64": 64,
            "F16": 16, "BF16": 16, "F32": 32, "F64": 64}
    intervals = []
    for name, value in tensors.items():
        start, end = value["data_offsets"]
        size = math.prod(value["shape"]) * bits[value["dtype"]] // 8
        if start < 0 or end - start != size:
            raise ValueError(f"Invalid tensor layout: {path}:{name}")
        intervals.append((start, end))
    previous = 0
    for start, end in sorted(intervals):
        if start != previous:
            raise ValueError(f"Overlapping or incomplete tensor ranges: {path}")
        previous = end
    if previous + length + 8 != path.stat().st_size:
        raise ValueError(f"Weight payload size mismatch: {path}")
    return tensors


def inspect_profile(name, wrapper):
    # Do not inherit a user's active dataset/profile/batch override into a defaults audit.
    env = {key: os.environ[key] for key in ("PATH", "LANG") if key in os.environ}
    env.update(HERO_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(["bash", "-c", 'source ./site.sh; bash "$1" --dry-run',
                             "hero-profile-check", str(ROOT / wrapper)],
                            cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    destination = inside(ROOT / f"logs/profiles/{name}.txt")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(result.stdout + result.stderr)
    command = next(shlex.split(line) for line in result.stdout.splitlines()
                   if line.startswith("  ") and "/gr00t/experiment/launch_finetune.py" in line)
    values = {arg: command[i + 1] for i, arg in enumerate(command[:-1])
              if arg.startswith("--") and not command[i + 1].startswith("--")}
    for flag in ("--base-model-path", "--dataset-path", "--output-dir", "--modality-config-path"):
        inside(values[flag])
    repo = Path(next(arg for arg in command if arg.endswith("/gr00t/experiment/launch_finetune.py"))).parents[2]
    prepare = next(shlex.split(line) for line in result.stdout.splitlines()
                   if line.startswith("  ") and "prepare_groot_n17_dataset.py" in line)
    modality_path = inside(prepare[prepare.index("--modality") + 1])
    metadata = json.loads(modality_path.read_text())
    probe = '''import json,runpy,sys
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag
runpy.run_path(sys.argv[1])
c=MODALITY_CONFIGS[EmbodimentTag.NEW_EMBODIMENT.value]
print("HERO_CONFIG="+json.dumps({"camera_order":c["video"].modality_keys,
"state_order":c["state"].modality_keys,"action_order":c["action"].modality_keys,
"active_action_steps":len(c["action"].delta_indices),
"action_representation":[a.rep.value for a in c["action"].action_configs]}))
'''
    probe_env = dict(env, PYTHONPATH=str(repo), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                     XDG_CACHE_HOME=str(ROOT / ".cache"), TMPDIR=str(ROOT / "tmp"),
                     HF_HOME=str(ROOT / ".cache/huggingface"), NO_ALBUMENTATIONS_UPDATE="1")
    probe_result = subprocess.run([str(ROOT / "Isaac-GR00T/.venv/bin/python"), "-B", "-c", probe,
                                   values["--modality-config-path"]], env=probe_env, cwd=ROOT,
                                  capture_output=True, text=True, check=True, timeout=60)
    config = json.loads(next(line.removeprefix("HERO_CONFIG=") for line in probe_result.stdout.splitlines()
                             if line.startswith("HERO_CONFIG=")))
    if config["camera_order"] != list(metadata["video"]):
        raise ValueError(f"Camera order differs between Python and JSON for {name}")
    for group in ("state", "action"):
        keys = config[group + "_order"]
        if keys != list(metadata[group]):
            raise ValueError(f"{group} order differs for {name}")
        config[group + "_dimensions"] = sum(metadata[group][key]["end"] - metadata[group][key]["start"] for key in keys)
    base_config = json.loads((ROOT / "models/GR00T-N1.7-3B/config.json").read_text())
    if config["active_action_steps"] > base_config["action_horizon"]:
        raise ValueError(f"Action horizon exceeds model capacity: {name}")
    config["model_padded_action_shape"] = [base_config["action_horizon"], base_config["max_action_dim"]]
    missing = []
    dataset = Path(values["--dataset-path"])
    if not (dataset / "meta/info.json").is_file():
        missing.append("dataset")
    stage1 = values.get("--stage1-grounding-checkpoint")
    if stage1 and not Path(stage1).is_file():
        missing.append("stage1_initializer")
    batch = int(values["--global-batch-size"])
    accumulation = int(values["--gradient-accumulation-steps"])
    return dict(config, wrapper=wrapper, repository=str(repo.relative_to(ROOT)),
                dataset_path=str(dataset), missing_inputs=missing,
                global_batch_argument=batch, gradient_accumulation_steps=accumulation,
                effective_batch=batch * accumulation, num_gpus=int(values["--num-gpus"]),
                max_steps=int(values["--max-steps"]),
                dataloader_workers=int(values["--dataloader-num-workers"]),
                configuration_check="passed", training_validated=False)


def main():
    report = {"checked_at_kst": datetime.datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
              "profiles": {}, "weight_headers": {}, "failures": [],
              "scope": "Offline configuration and tensor-header inspection; no GPU, weight loading or training"}
    for name, wrapper in PROFILES.items():
        try:
            report["profiles"][name] = inspect_profile(name, wrapper)
        except Exception as error:
            report["failures"].append(f"{name}: {type(error).__name__}: {error}")
    try:
        base = ROOT / "models/GR00T-N1.7-3B"
        index = json.loads((base / "model.safetensors.index.json").read_text())
        seen = {}
        for filename in set(index["weight_map"].values()):
            tensors = weight_header(base / filename)
            for key in tensors:
                if key in seen:
                    raise ValueError(f"Duplicate tensor key: {key}")
                seen[key] = filename
            report["weight_headers"][filename] = {"tensors": len(tensors), "layout_valid": True}
        if seen != index["weight_map"]:
            raise ValueError("GR00T shard index differs from actual tensor headers")
        tensors = weight_header(ROOT / "models/Cosmos-Reason2-2B/model.safetensors")
        report["weight_headers"]["Cosmos/model.safetensors"] = {"tensors": len(tensors), "layout_valid": True}
    except Exception as error:
        report["failures"].append(f"weights: {type(error).__name__}: {error}")
    destination = inside(ROOT / "logs/profile_readiness.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return bool(report["failures"])


if __name__ == "__main__":
    raise SystemExit(main())
