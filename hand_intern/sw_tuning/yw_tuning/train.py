"""Train B/C from the same NVIDIA base + frozen VisionKL initialization as A."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import train_task905_ttg as native
from checkpoint_integrity import verify_checkpoint
from gr00t.experiment.trainer import Gr00tTrainer
from gr00t.model.modules.vision_overlay import load_vlm_overlay
from transformers import TrainerCallback

from data_io import Replay, local_data
from planner import use_local_processor
from prepare import BASELINE, SCAN, SIDE, WORK, load, sha256

VLM = SCAN / "checkpoints/vision/task905_943_vision_kl-vlm.safetensors"
WANDB_ENTITY = os.environ.get("WANDB_ENTITY", "donggunkim-kyung-hee-university")
WANDB_PROJECT = "sw-tuning-905-943"


def settings(args):
    native.DATA = local_data()
    native.BATCH = args.batch
    native.RUN = args.run
    native.MAX_STEPS = args.steps
    native.SAVE_STEPS = args.save_steps
    os.environ["TTG_USE_WANDB"] = "0"
    cfg = native.config(use_ttg=True)
    cfg.model.yw_target_mode = args.mode
    cfg.training.gradient_accumulation_steps = args.grad_accum
    # Match the A recipe and keep all storage local to this separate run.
    cfg.training.warmup_ratio = 0 if args.smoke else min(0.05, 1000 / args.steps)
    cfg.training.use_wandb = args.wandb
    if args.wandb:
        cfg.training.wandb_project = WANDB_PROJECT
    cfg.training.save_total_limit = 100000 if args.hf_repo else 1
    cfg.training.logging_steps = 1 if args.smoke else 10
    cfg.training.dataloader_num_workers = 0 if args.smoke else 2
    cfg.training.remove_unused_columns = False
    return cfg


class Validation(TrainerCallback):
    def __init__(self, args, trainer):
        self.args = args
        self.trainer = trainer
        self.features = None

    def on_train_begin(self, args, state, control, model, **kwargs):
        self.started = time.monotonic()
        self.paused_seconds = 0.0
        torch.cuda.reset_peak_memory_stats()
        if self.args.hf_repo:
            from publication import Publisher
            self.publisher = Publisher(self.args.run, self.args.hf_repo)
        if self.args.smoke:
            self.initial = model.action_head.yw_target.target_projection[0].weight.detach().clone()
        if self.args.wandb:
            import wandb

            run = wandb.run
            if run is None:
                raise RuntimeError("W&B run did not initialize")
            run.name = f"yw-{self.args.run.parent.name}-{self.args.mode}"
            run.config.update(
                {
                    "microbatch": self.args.batch,
                    "effective_batch": self.args.batch * self.args.grad_accum,
                    "variant": self.args.mode,
                }
            )
            native.write(self.args.run / "wandb.json", {"id": run.id, "url": run.url})

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        if state.global_step != 0:
            return
        assert not any(p.requires_grad or p.grad is not None for p in model.backbone.parameters())
        named = dict(model.action_head.named_parameters())
        groups = ["yw_target.target_projection", "model", "tactile_encoder", "ttg_decoder"]
        norms = {}
        for group in groups:
            values = [
                value.grad.float().norm()
                for name, value in named.items()
                if name.startswith(group + ".") and value.grad is not None
            ]
            norm = float(torch.stack(values).norm()) if values else 0.0
            if not np.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"Invalid {group} gradient: {norm}")
            norms[group] = norm
        if self.args.mode == "C":
            projection = [
                value.grad.float().norm()
                for name, value in named.items()
                if name.startswith("yw_target.plan_projection.") and value.grad is not None
            ]
            plan_grad = float(torch.stack(projection).norm()) if projection else 0.0
            if not np.isfinite(plan_grad):
                raise RuntimeError("Nonfinite waypoint-projection gradient")
            norms["yw_target.plan_projection"] = plan_grad
            assert not any(
                value.requires_grad or value.grad is not None
                for value in model.action_head.yw_target.planner.parameters()
            )
        native.write(self.args.run / "first_step_gradients.json", norms)

    def on_step_end(self, args, state, control, model, **kwargs):
        step = state.global_step
        final = step == self.args.steps
        self.new_best = False
        if self.args.smoke and final:
            current = model.action_head.yw_target.target_projection[0].weight.detach()
            if torch.equal(self.initial, current):
                raise RuntimeError("Target projection did not update")
        if step % self.args.eval_steps == 0 or final:
            began = time.monotonic()
            result = self.evaluate(model, step)
            self.paused_seconds += time.monotonic() - began
            if self.args.hf_repo:
                self.new_best = self.publisher.is_best(result["loss"])
                self.validation_result = result
            if self.args.wandb:
                should_log = control.should_log
                self.trainer.log(
                    {
                        "eval_loss": result["loss"],
                        "eval_action_loss": result["action"],
                        "eval_ttg_loss": result["ttg"],
                        "eval_anchors": result["anchors"],
                    }
                )
                control.should_log = should_log
        if self.args.smoke:
            control.should_save = False
        elif control.should_save or final or self.new_best:
            if shutil.disk_usage(self.args.run).free < 28 * 2**30:
                raise RuntimeError(
                    "Insufficient workspace space to write a model and optimizer checkpoint"
                )
            control.should_save = True
        if step % 10 == 0 or final:
            elapsed = time.monotonic() - self.started - self.paused_seconds
            speed = elapsed / max(1, step)
            progress = dict(step=step, max_steps=self.args.steps, seconds_per_step=speed,
                            eta_hours=(self.args.steps-step)*speed/3600,
                            gpu_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                            gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                            batch=self.args.batch, accumulation=self.args.grad_accum)
            native.write(self.args.run / "progress.json", progress)
            print(f"[progress] {step}/{self.args.steps} {speed:.3f}s/step ETA {progress['eta_hours']:.2f}h GPU peak {progress['gpu_peak_reserved_gib']:.2f}GiB", flush=True)

    def on_save(self, args, state, control, **kwargs):
        checkpoint = self.args.run / f"checkpoint-{state.global_step}"
        receipt = verify_checkpoint(checkpoint, state.global_step)
        native.write(checkpoint / "complete.json", receipt)
        if self.args.hf_repo:
            began = time.monotonic()
            self.publisher.saved(checkpoint, state.global_step, self.validation_result,
                                 self.new_best, state.global_step % self.args.save_steps == 0)
            self.paused_seconds += time.monotonic() - began
        if self.args.wandb:
            import wandb

            wandb.run.summary["latest_verified_checkpoint_step"] = state.global_step

    def on_train_end(self, args, state, control, **kwargs):
        if self.args.hf_repo and state.global_step == self.args.steps:
            self.publisher.finish()

    def evaluate(self, model, step):
        processor_dir = self.args.run / "processor"
        if self.features is None:
            replay = Replay("validation", processor_dir)
            self.collate = replay.processor.collator
            self.features = []
            wanted = (0, 9) if self.args.smoke else range(len(replay.loader))
            for episode in wanted:
                data = replay.loader[episode]
                for frame in (0, len(data) // 2, len(data) - 1):
                    self.features.append(replay.encode(data, frame, include_action=True))
                del data
        metrics = []
        model.eval()
        try:
            with (
                torch.random.fork_rng(devices=[0]),
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                for index in range(0, len(self.features), 2):
                    torch.manual_seed(20261120 + index)
                    batch = self.collate(self.features[index : index + 2])
                    output = model(**batch)
                    metrics.append(
                        [float(output[k]) for k in ("loss", "action_loss_scalar", "ttg_loss")]
                    )
                    if index == 0:
                        del batch["inputs"]["action"]
                        predicted = model.get_action(**batch)
                        if not torch.isfinite(predicted["action_pred"]).all():
                            raise RuntimeError("Nonfinite replay actions")
        finally:
            model.train()
        means = np.mean(metrics, axis=0)
        if not np.isfinite(means).all():
            raise RuntimeError("Nonfinite validation terms")
        result = {
            "anchors": len(self.features),
            "loss": float(means[0]),
            "action": float(means[1]),
            "ttg": float(means[2]),
            "finite_action_inference": True,
        }
        native.write(self.args.run / "validation" / f"step_{step:06d}.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("B", "C"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--grad-accum", type=int, default=1, help="Microbatches per optimizer step")
    parser.add_argument("--save-steps", type=int, default=20000)
    parser.add_argument("--eval-steps", type=int, default=2000)
    parser.add_argument("--planner", type=Path)
    parser.add_argument("--vlm", type=Path, default=VLM)
    parser.add_argument("--hf-repo", help="Upload each milestone and final best; delete verified local copies")
    parser.add_argument(
        "--allow-pilot",
        action="store_true",
        help="Allow action training with the small pilot waypoint set",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--wandb", action="store_true", help="Report training and validation to W&B"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print settings without loading the model or using CUDA",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Short throughput/gradient probe plus replay, without saving weights",
    )
    args = parser.parse_args()
    args.run = args.run.resolve()
    if min(args.steps, args.batch, args.grad_accum, args.save_steps, args.eval_steps) < 1:
        parser.error("steps, batch size, accumulation and intervals must be positive")
    if args.smoke and (args.resume or args.hf_repo):
        parser.error("--smoke requires a new local-only run")
    if args.hf_repo and (args.steps % args.save_steps or args.save_steps % args.eval_steps):
        parser.error("Upload milestones must align with validation and final step")
    if (args.mode == "C") != (args.planner is not None):
        parser.error("Only C requires --planner")
    if args.dry_run:
        training = settings(args).training
        microbatch = training.global_batch_size // training.num_gpus
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "run": str(args.run),
                    "optimizer_steps": training.max_steps,
                    "microbatch": microbatch,
                    "gradient_accumulation_steps": training.gradient_accumulation_steps,
                    "effective_batch": microbatch
                    * training.gradient_accumulation_steps
                    * training.num_gpus,
                    "learning_rate": training.learning_rate,
                    "warmup_ratio": training.warmup_ratio,
                    "save_steps": training.save_steps,
                    "save_total_limit": training.save_total_limit,
                    "eval_steps": args.eval_steps,
                    "dataloader_workers": training.dataloader_num_workers,
                },
                indent=2,
            )
        )
        return
    prepared_names = {"training_source.tar.gz", "run_manifest.json"}
    if (args.run.exists() and not args.resume and
        any(p.name not in prepared_names for p in args.run.iterdir())) or (
        args.resume and not any(args.run.glob("checkpoint-*"))
    ):
        parser.error("Use a new directory, or --resume an existing run with a checkpoint")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Select one allocated CUDA device before launching")
    targets = sha256(SIDE / "manifest.json")
    planner = (
        torch.load(args.planner, map_location="cpu", weights_only=True) if args.planner else None
    )
    if planner:
        if planner["manifest"]["targets_sha256"] != targets:
            parser.error("Planner and action training must use the same target mask snapshot")
        if planner["manifest"]["scope"] == "pilot" and not (args.allow_pilot or args.smoke):
            parser.error(
                "Pilot planner: use --allow-pilot for exploratory runs or expand reviewed labels"
            )
    os.environ["YW_TARGET_TRAIN"] = "1"
    use_local_processor()
    cfg = settings(args)
    provenance = {
        "mode": args.mode,
        "steps": args.steps,
        "batch": args.batch,
        "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
        "effective_batch": args.batch * cfg.training.gradient_accumulation_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "smoke": args.smoke,
        "baseline_initial_checkpoint": str(native.BASE),
        "visionkl_overlay": str(args.vlm.resolve()),
        "visionkl_sha256": sha256(args.vlm),
        "hf_repo": args.hf_repo,
        "target_manifest_sha256": targets,
        "planner_manifest": planner["manifest"] if planner else None,
        "planner_sha256": sha256(args.planner) if args.planner else None,
        "runtime_sha256": sha256(WORK / ".runtime/source.json"),
        "condition_code_sha256": sha256(WORK / "target_condition.py"),
    }
    if args.resume:
        previous = load(args.run / "launch.json")
        previous.setdefault("gradient_accumulation_steps", 1)
        previous.setdefault(
            "effective_batch", previous["batch"] * previous["gradient_accumulation_steps"]
        )
        if provenance != previous:
            raise ValueError("Resume arguments or input provenance changed")
        candidate = max(args.run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        completed_steps = int(candidate.name.split("-")[-1])
        if completed_steps >= args.steps:
            raise ValueError("The requested run already reached its step target")
        verify_checkpoint(candidate, completed_steps)
    else:
        args.run.mkdir(parents=True, exist_ok=True)
        native.write(args.run / "launch.json", provenance)

    if args.wandb:
        receipt = args.run / "wandb.json"
        os.environ.update(
            WANDB_MODE="online",
            WANDB_ENTITY=WANDB_ENTITY,
            WANDB_DIR=str(args.run),
            WANDB_LOG_MODEL="false",
            WANDB_WATCH="false",
            WANDB_DISABLE_GIT="true",
            WANDB_SAVE_CODE="false",
            WANDB_CONSOLE="off",
            WANDB_RUN_GROUP=f"yw-{args.run.parent.name}",
        )
        if args.resume and receipt.is_file():
            os.environ.update(WANDB_RUN_ID=load(receipt)["id"], WANDB_RESUME="must")
        else:
            os.environ.pop("WANDB_RUN_ID", None)
            os.environ["WANDB_RESUME"] = "never"

    class Trainer(Gr00tTrainer):
        def __init__(self, *pos, **kw):
            self.metrics = {}
            super().__init__(*pos, **kw)
            def checked_clip(parameters, max_norm, norm_type=2):
                self.accelerator.unscale_gradients()
                norm, metrics = native.clip_checked(self.model.named_parameters(), max_norm=max_norm)
                self.metrics.update(metrics)
                return norm
            self.accelerator.clip_grad_norm_ = checked_clip
            count = load_vlm_overlay(self.model.backbone, args.vlm)
            self.model.backbone.requires_grad_(False)
            adapter = self.model.action_head.yw_target
            if planner:
                adapter.planner.load_state_dict(planner["state_dict"], strict=True)
                adapter.planner.requires_grad_(False)
            native.write(
                args.run / "initialization.json",
                {
                    "vlm_keys_strict_loaded": count,
                    "vlm_trainable": False,
                    "action_horizon": self.model.action_head.action_horizon,
                    "target_mode": self.model.config.yw_target_mode,
                },
            )

        def add_callback(self, callback):
            super().add_callback(callback)
            if type(callback).__name__ == "CheckpointFormatCallback":
                super().add_callback(Validation(args, self))

        def create_optimizer(self):
            result = super().create_optimizer()
            for group in self.optimizer.param_groups:
                group["foreach"] = False
            self.optimizer.defaults["foreach"] = False
            return result

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, output = super().compute_loss(model, inputs, True, num_items_in_batch)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite action/TTG loss")
            for key in ("action_loss_scalar", "ttg_loss", "ttg_mae_frames"):
                if key in output:
                    self.metrics[key] = float(output[key].detach())
            return (loss, output) if return_outputs else loss

        def log(self, logs, *pos, **kw):
            return super().log({**logs, **self.metrics}, *pos, **kw)

        def save_model(self, output_dir=None, _internal_call=False):
            # The periodic final checkpoint contains both the model and processor.
            if output_dir is not None or _internal_call:
                return super().save_model(output_dir, _internal_call)

    native.experiment.Gr00tTrainer = Trainer
    native.experiment.run(cfg)
    native.write(
        args.run / "completed.json", {"steps": args.steps, "mode": args.mode, "smoke": args.smoke}
    )


if __name__ == "__main__":
    main()
