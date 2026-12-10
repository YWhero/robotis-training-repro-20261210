"""Task905 TTG expert training; optional probes use the exact production pipeline."""

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import time

from checkpoint_integrity import verify_checkpoint
from gr00t.configs.base_config import get_default_config
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment import experiment
from gr00t.experiment.launch_finetune import load_modality_config
from gr00t.experiment.trainer import Gr00tTrainer
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
import numpy as np
import torch
from transformers import TrainerCallback
from ttg_stability_guard import StabilityError, clip_checked


REPO = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get("TTG_RUN_DIR", REPO / "outputs/task905_ttg/train"))
DATA = Path(os.environ.get("TTG_DATA_DIR", REPO / "datasets/task905"))
BATCH = int(os.environ.get("TTG_BATCH_SIZE", "128"))
PROBE = int(os.environ.get("TTG_PROBE_STEPS", "0"))
MAX_STEPS = int(os.environ.get("TTG_MAX_STEPS", "200000"))
SAVE_STEPS = int(os.environ.get("TTG_SAVE_STEPS", "50000"))
BASE = Path(
    "/home/k_humanoid_3/.cache/huggingface/hub/models--nvidia--GR00T-N1.7-3B/snapshots/2fc962b973bccdd5d8ce4f67cc63b264d6886495"
)
COSMOS = Path(
    "/home/k_humanoid_3/.cache/huggingface/hub/models--nvidia--Cosmos-Reason2-2B/snapshots/9ce19a195e423419c349abfc86fd07178b230561"
)
LAST_TRAINER = None


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def config(use_ttg=True):
    cfg = get_default_config()
    cfg.load_config_path = None
    cfg.load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": [
                    {
                        "dataset_paths": [str(DATA / "train")],
                        "mix_ratio": 1.0,
                        "embodiment_tag": "new_embodiment",
                    }
                ],
            }
        }
    )
    mods, touch = load_modality_config(
        str(REPO / "examples/CYCLO/ffw_sh5_rev1/ffw_sh5_rev1_config.py"),
        embodiment_tag="new_embodiment",
        use_tactile=True,
    )
    # Same head camera and 78/9 split as the running Molmo baseline, without overlays.
    mods["video"].modality_keys = ["cam_left_head"]
    cfg.data.modality_configs = {"new_embodiment": mods}
    for key, value in {
        **touch,
        "use_ttg": use_ttg,
        "ttg_scale": 1000.0,
        "ttg_loss_weight": 0.1,
        "ttg_huber_beta": 0.1,
        "tune_llm": False,
        "tune_visual": False,
        "tune_projector": True,
        "tune_diffusion_model": True,
        "state_dropout_prob": 0.0,
        "load_bf16": False,
        "reproject_vision": False,
        "model_name": "nvidia/Cosmos-Reason2-2B",
        "backbone_trainable_params_fp32": True,
        "use_relative_action": True,
        "use_percentiles": True,
        "color_jitter_params": {},
        "extra_augmentation_config": None,
        "action_horizon": 40,
        "image_target_size": (256, 256),
        "image_crop_size": (256, 256),
        "letter_box_transform": False,
    }.items():
        setattr(cfg.model, key, value)
    for key, value in dict(
        experiment_name=None,
        start_from_checkpoint=str(BASE),
        optim="adamw_torch",
        global_batch_size=BATCH,
        gradient_accumulation_steps=1,
        dataloader_num_workers=2,
        learning_rate=2e-5,
        output_dir=str(RUN),
        save_steps=SAVE_STEPS,
        # Keep previous checkpoint until the new one passes integrity checks.
        save_total_limit=100000,
        num_gpus=1,
        use_wandb=os.environ.get("TTG_USE_WANDB", "0") == "1",
        wandb_project=os.environ.get("TTG_WANDB_PROJECT", "sh5-gr00t-ttg"),
        max_steps=MAX_STEPS,
        weight_decay=1e-5,
        warmup_ratio=min(1.0, 1000 / MAX_STEPS),
        warmup_steps=0,
        save_only_model=False,
        transformers_local_files_only=True,
        tf32=True,
        bf16=True,
    ).items():
        setattr(cfg.training, key, value)
    cfg.data.shard_size = max(256, BATCH * 2)
    cfg.data.episode_sampling_rate = 0.1
    cfg.data.allow_padding = True
    return cfg


class Validation:
    def __init__(self):
        self.processor = Gr00tN1d7Processor.from_pretrained(
            RUN / "processor", local_files_only=True
        )
        self.processor.eval()
        self.features, self.targets = [], []
        mods = self.processor.modality_configs["new_embodiment"]
        loader = LeRobotEpisodeLoader(DATA / "validation", mods)
        # Real held-out RGB and touch, including first and terminal observations.
        for ep in range(2 if PROBE else len(loader)):
            episode = loader[ep]
            for idx in (0, len(episode) // 2, len(episode) - 1):
                row = extract_step_data(
                    episode, idx, mods, EmbodimentTag.NEW_EMBODIMENT, allow_padding=True
                )
                self.targets.append(row.metadata["time_to_goal"])
                row.actions = {}
                self.features.append(self.processor([{"type": "step", "content": row}]))
            del episode
            gc.collect()

    def evaluate(self, model, step):
        was_training = model.training
        model.eval()
        predictions = []
        try:
            with torch.random.fork_rng(devices=[0]), torch.inference_mode():
                for start in range(0, len(self.features), 3):
                    torch.manual_seed(905 + start)
                    batch = self.processor.collator(self.features[start : start + 3])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = model.get_action(**batch)
                    assert torch.isfinite(pred["action_pred"]).all(), "Nonfinite inference actions"
                    if model.config.use_ttg:
                        assert pred["ttg_pred"].shape == (len(self.features[start : start + 3]), 1)
                        assert torch.isfinite(pred["ttg_pred"]).all()
                        predictions.extend(pred["ttg_pred"].float().cpu().flatten().tolist())
        finally:
            model.train(was_training)
        result = {
            "step": step,
            "anchors": len(self.features),
            "finite_actions": True,
            "ttg_predictions": predictions,
            "ttg_targets": self.targets,
            "units": "frames",
        }
        if predictions:
            result["ttg_mae_frames"] = float(np.abs(np.array(predictions) - self.targets).mean())
        write(RUN / "validation" / f"step_{step:06d}.json", result)
        return result


class Monitor(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.started = time.monotonic()
        self.zero_steps = 0

    def on_train_begin(self, args, state, control, model, **kwargs):
        self.validation = Validation()
        self.validation.evaluate(model, state.global_step)
        torch.cuda.reset_peak_memory_stats()
        self.started = time.monotonic()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        values = self.trainer.metrics
        bad = values.get("tactile/raw_gradient_norm", 0) == 0 or (
            self.trainer.model.config.use_ttg and values.get("ttg/gradient_norm", 0) == 0
        )
        self.zero_steps = self.zero_steps + 1 if bad else 0
        if self.zero_steps >= 20:
            raise StabilityError("20 consecutive disconnected tactile/TTG gradients")

    def on_step_end(self, args, state, control, model, **kwargs):
        step = state.global_step
        if PROBE and step >= PROBE:
            control.should_training_stop = True
            control.should_save = False
            self.validation.evaluate(model, step)
        elif step == args.max_steps:
            control.should_save = True
        if step % 5000 == 0:
            self.validation.evaluate(model, step)
        if control.should_save and shutil.disk_usage(RUN).free < 26 * 2**30:
            raise RuntimeError("Need 26 GiB free for the next full checkpoint")
        if step % 10 == 0 or (PROBE and step >= PROBE):
            free, total = torch.cuda.mem_get_info()
            write(
                RUN / "progress.json",
                {
                    "phase": "training",
                    "step": step,
                    "max_steps": args.max_steps,
                    "save_steps": args.save_steps,
                    "batch_size": BATCH,
                    "use_ttg": model.config.use_ttg,
                    "elapsed_seconds": time.monotonic() - self.started,
                    **self.trainer.metrics,
                    "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                    "gpu_free_gib": free / 2**30,
                    "gpu_total_gib": total / 2**30,
                },
            )


class CompleteCheckpoint(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_save(self, args, state, control, **kwargs):
        target = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        receipt = verify_checkpoint(target, state.global_step)
        write(target / "complete.json", receipt)
        write(RUN / "latest_checkpoint.json", receipt)
        for old in RUN.glob("checkpoint-*"):
            if old != target and (old / "complete.json").is_file():
                shutil.rmtree(old)


class TaskTrainer(Gr00tTrainer):
    def __init__(self, *args, **kwargs):
        global LAST_TRAINER
        self.metrics = {}
        super().__init__(*args, **kwargs)
        LAST_TRAINER = self
        self.add_callback(Monitor(self))

        def checked_clip(parameters, max_norm, norm_type=2):
            self.accelerator.unscale_gradients()
            ttg = [
                p.grad.float().norm()
                for name, p in self.model.named_parameters()
                if "ttg_" in name and p.grad is not None
            ]
            if self.model.config.use_ttg:
                if not ttg:
                    raise StabilityError("Disconnected TTG token")
                self.metrics["ttg/gradient_norm"] = float(torch.stack(ttg).norm())
            norm, metrics = clip_checked(
                self.model.named_parameters(), max_norm=max_norm, max_raw_norm=100.0
            )
            self.metrics.update(metrics)
            return norm

        self.accelerator.clip_grad_norm_ = checked_clip

    def add_callback(self, callback):
        result = super().add_callback(callback)
        if type(callback).__name__ == "CheckpointFormatCallback":
            super().add_callback(CompleteCheckpoint(self))
        return result

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, out = super().compute_loss(model, inputs, True, num_items_in_batch)
        if not torch.isfinite(loss.detach()).all():
            raise StabilityError("Nonfinite loss")
        for key in ("ttg_loss", "action_loss_scalar", "ttg_mae_frames"):
            if key in out:
                self.metrics[key] = float(out[key].detach())
        return (loss, out) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        return super().log({**logs, **self.metrics}, *args, **kwargs)

    def create_optimizer(self):
        optimizer = super().create_optimizer()
        # Avoid Adam foreach's extra full-size optimizer-state temporary allocation.
        for group in self.optimizer.param_groups:
            group["foreach"] = False
        self.optimizer.defaults["foreach"] = False
        return optimizer

    def save_model(self, output_dir=None, _internal_call=False):
        if PROBE:
            return
        if output_dir is None and not _internal_call:
            assert (RUN / f"checkpoint-{self.state.global_step}" / "complete.json").is_file()
            return
        return super().save_model(output_dir, _internal_call)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--use-ttg", "--use_ttg", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (RUN / "progress.json").exists() and not args.resume:
        raise RuntimeError("Existing run requires --resume")
    if args.resume:
        candidates = sorted(
            RUN.glob("checkpoint-*/complete.json"), key=lambda p: int(p.parent.name.split("-")[-1])
        )
        if not candidates:
            raise RuntimeError("No complete checkpoint to resume")
        verify_checkpoint(candidates[-1].parent, int(candidates[-1].parent.name.split("-")[-1]))
    RUN.mkdir(parents=True, exist_ok=True)
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processing

    original = processing.build_processor
    processing.build_processor = lambda name, kwargs: original(
        str(COSMOS) if name == "nvidia/Cosmos-Reason2-2B" else name, kwargs
    )
    cfg = config(args.use_ttg)
    write(
        RUN / "launch_settings.json",
        {
            "batch_size": BATCH,
            "max_steps": MAX_STEPS,
            "save_steps": SAVE_STEPS,
            "use_ttg": args.use_ttg,
            "use_tactile": True,
            "tactile_encoder": cfg.model.tactile_encoder,
            "tune_tactile_encoder": cfg.model.tune_projector,
            "letter_box_transform": False,
            "base_checkpoint": str(BASE),
            "dataset": str(DATA),
            "probe_steps": PROBE,
        },
    )
    experiment.Gr00tTrainer = TaskTrainer
    try:
        experiment.run(cfg)
    except BaseException as exc:
        oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
            "cuda out of memory" in str(exc).lower()
        )
        write(
            RUN / "failure.json",
            {
                "kind": "cuda_oom" if oom else type(exc).__name__,
                "message": str(exc),
                "batch_size": BATCH,
                "step": LAST_TRAINER.state.global_step if LAST_TRAINER else 0,
            },
        )
        if oom:
            raise SystemExit(42)
        raise
    write(
        RUN / "completion.json",
        {
            "phase": "probe_completed" if PROBE else "completed",
            "steps": LAST_TRAINER.state.global_step,
        },
    )


if __name__ == "__main__":
    main()
