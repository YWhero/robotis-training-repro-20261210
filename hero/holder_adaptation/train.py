"""Controlled native GR00T holder ablations. Default action prints a dry-run.

Use --run explicitly on an available assigned GPU. This launcher never stops or
reserves another process and never changes the historical training launchers.
"""
import argparse
from datetime import datetime
import importlib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

from prepare_data import HERO, DEFAULT_HOLDOUT, inside_hero


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=list(DEFAULT_HOLDOUT), default="730_732_733")
    p.add_argument("--profile", choices=["baseline", "state_dropout", "vision_tail", "vision_tail_384"], default="vision_tail")
    p.add_argument("--holdout-task")
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--effective-batch", type=int, default=32)
    p.add_argument("--action-lr", type=float, default=1e-4)
    p.add_argument("--vision-lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--base-model", type=Path, default=HERO / "models/GR00T-N1.7-3B")
    p.add_argument("--output", type=Path)
    p.add_argument("--min-free-gib", type=float, default=20.)
    p.add_argument("--smoke", action="store_true", help="2 CUDA optimizer steps, batch1, no weight checkpoint")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Start training; otherwise print the plan")
    mode.add_argument("--dry-run", action="store_true", help="Print validated settings without CUDA/model loading")
    return p


def plan(args):
    if min(args.max_steps, args.micro_batch, args.effective_batch) < 1 or args.workers < 0:
        raise ValueError("Steps and batches must be positive; workers must be nonnegative")
    if args.effective_batch % args.micro_batch:
        raise ValueError("Effective batch must be divisible by microbatch (single GPU)")
    if not 0 < args.vision_lr <= args.action_lr or (args.min_free_gib < 16 and not args.smoke):
        raise ValueError("Require 0 < vision LR <= action LR and at least16GiB free-space threshold")
    recipe = json.loads((Path(__file__).parent / "recipes.json").read_text())[args.profile]
    estimate_path = Path(__file__).parent / "base_weight_size_estimate.json"
    upper_bound = json.loads(estimate_path.read_text())["all_fp32_weight_upper_bound_gib"] if estimate_path.exists() else 13.
    required_space = 1. if args.smoke else max(args.min_free_gib, upper_bound + 8.)
    holdout = args.holdout_task or DEFAULT_HOLDOUT[args.dataset]
    dataset_root = inside_hero(HERO / f"groot_workspace/datasets/holder_adaptation/{args.dataset}_holdout_{holdout}")
    timestamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d_%H-%M-%S")
    output = inside_hero(args.output or HERO / f"groot_workspace/checkpoints/holder_adaptation/{timestamp}_{args.dataset}_{args.profile}_s{args.seed}")
    micro = 1 if args.smoke else args.micro_batch
    effective = 1 if args.smoke else args.effective_batch
    return {"dataset": args.dataset, "profile": args.profile, **recipe,
            "train_dataset": str(dataset_root / "train"), "validation_dataset": str(dataset_root / "validation"),
            "selector": str(dataset_root / "selector.json"), "base_model": str(args.base_model.resolve()),
            "output": str(output), "micro_batch": micro,
            "gradient_accumulation_steps": effective // micro,
            "effective_batch": effective, "max_steps": 2 if args.smoke else args.max_steps,
            "action_lr": args.action_lr, "vision_lr": args.vision_lr, "seed": args.seed,
            "minimum_free_gib": required_space, "fp32_weight_upper_bound_gib": upper_bound,
            "horizon": 24, "cameras": ["cam_left_head", "cam_left_wrist", "cam_right_wrist"],
            "action": "absolute right arm+gripper,8D", "normalization": "train only",
            "checkpoint_policy": "no weight checkpoint; CUDA capacity smoke" if args.smoke else
                "one final complete model+processor; no optimizer resume state",
            "gpu_capacity_validated": False}


def build_config(args, resolved):
    # Register the exact historical right-arm contract, retaining the24-step horizon.
    sys.path.insert(0, str(HERO / "groot_workspace"))
    importlib.import_module("groot_n17_modality_config_3cam_right_arm_only")
    from gr00t.configs.base_config import get_default_config
    from gr00t.data.embodiment_tags import EmbodimentTag
    tag = EmbodimentTag.NEW_EMBODIMENT.value
    config = get_default_config().load_dict({"data": {"datasets": [
        {"dataset_paths": [resolved["train_dataset"]], "embodiment_tag": tag, "mix_ratio": 1.}]
    }})
    model = config.model
    model.tune_llm = False
    model.tune_top_llm_layers = 0
    model.tune_visual = bool(resolved["vision_tail_blocks"])
    model.tune_projector = model.tune_diffusion_model = model.tune_vlln = True
    model.load_bf16 = model.backbone_trainable_params_fp32 = True
    model.use_relative_action = True
    model.state_dropout_prob = resolved["state_dropout"]
    model.image_crop_size = model.image_target_size = None
    model.shortest_image_edge = resolved["image_size"]
    model.crop_fraction = .95
    training = config.training
    training.start_from_checkpoint = resolved["base_model"]
    training.output_dir = resolved["output"]
    training.num_gpus = 1
    # Upstream global_batch_size means ranks×microbatch, excluding accumulation.
    training.global_batch_size = resolved["micro_batch"]
    training.gradient_accumulation_steps = resolved["gradient_accumulation_steps"]
    training.max_steps = resolved["max_steps"]
    training.learning_rate = args.action_lr
    training.optim = "adamw_torch"
    training.weight_decay = 1e-5
    training.warmup_ratio = .05
    training.save_steps = resolved["max_steps"] + 1
    training.save_total_limit = 1
    training.save_only_model = True
    training.dataloader_num_workers = args.workers
    training.eval_strategy = "no"  # Native sharded trainer asserts this; evaluation is separate.
    training.use_wandb = False
    training.transformers_local_files_only = True
    config.data.seed = args.seed
    config.data.episode_sampling_rate = 1.
    config.data.shard_size = 128
    config.data.num_shards_per_epoch = 1000
    config.data.allow_padding = False
    config.validate()
    return config


def main():
    args = parser().parse_args()
    resolved = plan(args)
    if not args.run:
        build_config(args, resolved)
        print(json.dumps(resolved | {"mode": "dry-run; no weights loaded and no CUDA initialized"}, indent=2))
        return
    for name in ("train_dataset", "validation_dataset"):
        if not (Path(resolved[name]) / "meta/info.json").is_file():
            raise FileNotFoundError(f"Prepare input first: {resolved[name]}")
    selector = json.loads(Path(resolved["selector"]).read_text())
    if set(selector["selection"]["train"]) & set(selector["selection"]["validation"]):
        raise ValueError("Train/validation episodes overlap")
    output = Path(resolved["output"])
    if output.exists():
        raise ValueError("Choose a new output; this pilot intentionally does not resume an old run")
    if not Path(resolved["base_model"]).is_dir():
        raise FileNotFoundError(resolved["base_model"])
    free = shutil.disk_usage(HERO).free / 2**30
    if free < resolved["minimum_free_gib"]:
        raise RuntimeError(f"Only {free:.1f}GiB free; need {resolved['minimum_free_gib']:.1f}GiB for final weights and margin")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one assigned GPU/MIG using CUDA_VISIBLE_DEVICES")
    config = build_config(args, resolved)
    output.mkdir(parents=True)
    (output / "holder_recipe.json").write_text(json.dumps(resolved, indent=2) + "\n")
    shutil.copy2(resolved["selector"], output / "dataset_selector.json")
    code_dir = output / "holder_code"
    code_dir.mkdir()
    code_hashes = {}
    for name in ("train.py", "extensions.py", "prepare_data.py", "evaluate.py", "recipes.json"):
        source = Path(__file__).parent / name
        shutil.copy2(source, code_dir / name)
        code_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    commit = subprocess.run(["git", "-C", str(HERO / "Isaac-GR00T"), "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    (output / "source_identity.json").write_text(json.dumps(
        {"gr00t_commit": commit, "holder_code_sha256": code_hashes,
         "dataset_selector_sha256": hashlib.sha256(Path(resolved["selector"]).read_bytes()).hexdigest()}, indent=2) + "\n")
    from extensions import install_extensions
    install_extensions(resolved, args.vision_lr, skip_weight_saving=args.smoke)
    from gr00t.experiment.experiment import run
    run(config)
    memory = {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
              "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
              "max_steps": resolved["max_steps"], "micro_batch": resolved["micro_batch"],
              "smoke_only": args.smoke}
    (output / "cuda_memory.json").write_text(json.dumps(memory, indent=2) + "\n")
    if args.smoke:
        print(f"2-step CUDA smoke completed: {output}; no model weights retained")
        return
    # Upstream final-save does not copy the processor callback into the root.
    # Match standard deployable GR00T layout without duplicating weight files.
    for path in (output / "processor").iterdir():
        if path.is_file():
            shutil.copy2(path, output / path.name)
    print(f"Final model+processor: {output}; optimizer resume state was not retained")


if __name__ == "__main__":
    main()
