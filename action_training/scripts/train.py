"""Train the SH5 action expert with a fixed VLM, tactile input, TTG and latent recovery."""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from transformers import TrainerCallback
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment import experiment
from gr00t.experiment.trainer import Gr00tTrainer
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
from gr00t.model.modules.vision_overlay import load_vlm_overlay
from common import DATA, write, digest, power2
from checkpoint_integrity import verify_checkpoint
from local_retention import retain_latest_best
from sh5_config import config, COSMOS

CRITERION = "action_FM + 0.1 * TTG_Huber + 0.1 * latent_recovery_NLL"


class Heldout:
    def __init__(self):
        self.processor = Gr00tN1d7Processor.from_pretrained(
            args.run / "processor", local_files_only=True
        )
        self.processor.eval()
        self.features = []
        mods = self.processor.modality_configs["new_embodiment"]
        loader = LeRobotEpisodeLoader(DATA / "validation", mods)
        for ep in range(len(loader)):
            episode = loader[ep]
            for idx in (0, len(episode) // 2, len(episode) - 1):
                row = extract_step_data(
                    episode, idx, mods, EmbodimentTag.NEW_EMBODIMENT, allow_padding=True
                )
                self.features.append(self.processor([{"type": "step", "content": row}]))

    def evaluate(self, model):
        self.sensitivity = {}
        mode = model.training
        model.eval()
        terms = []
        action_terms = []
        ttg_terms = []
        mi_terms = []
        try:
            with torch.random.fork_rng(devices=[0]), torch.no_grad():
                for start in range(0, len(self.features), 2):
                    torch.manual_seed(20261120 + start)
                    batch = self.processor.collator(self.features[start : start + 2])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        output = model(**batch)
                        loss = output["loss"]
                    assert torch.isfinite(loss).all()
                    terms.append(float(loss))
                    action_terms.append(float(output["action_loss_scalar"]))
                    ttg_terms.append(float(output["ttg_loss"]))
                    if "latent_mi_loss" in output:
                        mi_terms.append(float(output["latent_mi_loss"]))
                # Swapping observations requires two distinct validation episodes.
                if len(self.features) >= 6:
                    from copy import deepcopy

                    batch = self.processor.collator(
                        [self.features[0], self.features[3]]
                    )
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        backbone_inputs, action_inputs = model.prepare_input(
                            batch["inputs"]
                        )
                        backbone = model.backbone(backbone_inputs)
                        target = action_inputs.pop("action")
                        mask = action_inputs.action_mask
                        noise = torch.zeros(
                            2, model.config.latent_mode_dim, device=target.device
                        )

                        def predict(features, mode_noise):
                            torch.manual_seed(42)
                            return model.action_head.get_action(
                                deepcopy(features),
                                action_inputs,
                                options={"mode_noise": mode_noise},
                            )["action_pred"]

                        base = predict(backbone, noise)
                        other_mode = predict(backbone, torch.ones_like(noise))
                        swapped = deepcopy(backbone)
                        for key, value in swapped.items():
                            if torch.is_tensor(value) and value.shape[0] == 2:
                                swapped[key] = value.flip(0)
                        other_vlm = predict(swapped, noise)

                        def mse(a, b):
                            return float(
                                ((a.float() - b.float()).square() * mask).sum()
                                / mask.sum()
                            )

                        self.sensitivity = {
                            "validation/rollout_action_mse": mse(base, target),
                            "validation/vlm_swap_action_rms": mse(base, other_vlm)
                            ** 0.5,
                            "validation/mode_change_action_rms": mse(base, other_mode)
                            ** 0.5,
                        }
        finally:
            model.train(mode)
        self.last_metrics = {
            "validation/action_loss": sum(action_terms) / len(action_terms),
            "validation/ttg_loss": sum(ttg_terms) / len(ttg_terms),
        }
        self.last_metrics.update(self.sensitivity)
        if mi_terms:
            self.last_metrics["validation/latent_mi_loss"] = sum(mi_terms) / len(
                mi_terms
            )
        return sum(terms) / len(terms)


class Monitor(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.best = float("inf")
        self.pending = None

    def on_train_begin(self, args_hf, state, control, model, **kw):
        assert not any(p.requires_grad for p in model.backbone.parameters())
        self.initial = digest(model.backbone)
        self.start_step = state.global_step
        state.save_steps = args.interval
        parameter_names = {id(p): n for n, p in model.named_parameters()}
        for group in self.trainer.optimizer.param_groups:
            names = [parameter_names[id(p)] for p in group["params"]]
            assert group.get("param_names", names) == names, (
                "Optimizer parameter names differ"
            )
            group["param_names"] = names
        self.validation = Heldout()
        self.started = time.monotonic()
        self.initial_action = (
            next(p for p in model.action_head.model.parameters() if p.requires_grad)
            .detach()
            .cpu()
            .clone()
        )
        write(
            args.run / "freeze.json",
            dict(
                vlm_sha256=self.initial,
                frozen=True,
                trainable_parameters=sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                trainable_groups=sorted(
                    {
                        n.split(".")[0]
                        for n, p in model.named_parameters()
                        if p.requires_grad
                    }
                ),
            ),
        )
        initial_loss = self.validation.evaluate(model)
        self.trainer.log(
            {"validation/loss": initial_loss, **self.validation.last_metrics}
        )
        torch.cuda.reset_peak_memory_stats()

    def on_pre_optimizer_step(self, args_hf, state, control, model, **kw):
        if state.global_step < self.start_step + 4:
            evidence = {}
            for group in (
                "ttg_",
                "tactile_encoder",
                "action_head.model",
                "mode_encoder",
                "mode_recovery",
            ):
                grads = [
                    p.grad.detach().float().norm()
                    for n, p in model.named_parameters()
                    if group in n and p.grad is not None
                ]
                assert grads, f"Disconnected {group}"
                norm = torch.stack(grads).norm()
                assert torch.isfinite(norm) and norm > 0, f"Invalid {group} gradients"
                evidence[group] = float(norm)
            write(
                args.run / "gradient_verification.json",
                dict(step=state.global_step, **evidence),
            )

    def on_step_end(self, args_hf, state, control, model, **kw):
        step = state.global_step
        control.should_save = False
        if step % args.interval == 0 or step == args.steps:
            loss = self.validation.evaluate(model)
            should_log = control.should_log
            self.trainer.log({"validation/loss": loss, **self.validation.last_metrics})
            control.should_log = should_log
            improved = loss < self.best
            if improved:
                self.best = loss
            self.pending = loss
            control.should_save = True
            write(
                args.run / "validation" / f"step_{step:06d}.json",
                dict(
                    step=step,
                    composite_loss=loss,
                    criterion=CRITERION,
                    improved=improved,
                    **self.validation.last_metrics,
                ),
            )
            if control.should_save and shutil.disk_usage(args.run).free < 28 * 2**30:
                raise RuntimeError(
                    "Need 28 GiB free to save a complete resumable checkpoint"
                )
        if step % 10 == 0 or step == args.steps:
            elapsed = time.monotonic() - self.started
            eta = elapsed / max(step - self.start_step, 1) * (args.steps - step)
            write(
                args.run / "progress.json",
                dict(
                    step=step,
                    target_steps=args.steps,
                    batch=args.batch,
                    best_validation_loss=self.best,
                    save_steps=args.interval,
                    eval_steps=args.interval,
                    resumed_from_step=self.start_step,
                    elapsed_seconds=elapsed,
                    eta_seconds=eta,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    free_gib=torch.cuda.mem_get_info()[0] / 2**30,
                ),
            )
        if step == args.steps:
            assert digest(model.backbone) == self.initial, "Frozen VLM changed"
            now = (
                next(p for p in model.action_head.model.parameters() if p.requires_grad)
                .detach()
                .cpu()
            )
            assert not torch.equal(now, self.initial_action), (
                "Action weights did not update"
            )
            write(
                args.run / "freeze_verified.json",
                dict(
                    step=step,
                    vlm_sha256=self.initial,
                    frozen_unchanged=True,
                    action_changed=True,
                ),
            )

    def on_save(self, args_hf, state, control, **kw):
        # This callback is moved after CheckpointFormatCallback at initialization.
        target = args.run / f"checkpoint-{state.global_step}"
        receipt = verify_checkpoint(target, state.global_step)
        receipt["validation_loss"] = self.pending
        write(target / "complete.json", receipt)
        retain_latest_best(args.run, target, receipt)


class Trainer(Gr00tTrainer):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        global TRAINER
        TRAINER = self
        count = load_vlm_overlay(self.model.backbone, args.vlm)
        write(
            args.run / "vlm_load.json",
            dict(path=str(args.vlm), tensors=count, strict=True, prefixed=True),
        )
        self.model.backbone.requires_grad_(False)
        self.monitor = Monitor(self)

    def add_callback(self, callback):
        super().add_callback(callback)
        if type(callback).__name__ == "CheckpointFormatCallback":
            super().add_callback(self.monitor)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        loss, out = super().compute_loss(model, inputs, True, num_items_in_batch)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        self.loss_parts = {
            k: float(out[k].detach())
            for k in (
                "ttg_loss",
                "action_loss_scalar",
                "ttg_mae_frames",
                "latent_mi_loss",
                "mode_variance",
            )
            if k in out
        }
        return (loss, out) if return_outputs else loss

    def log(self, logs, *a, **kw):
        if hasattr(self, "monitor") and hasattr(self.monitor, "started"):
            logs = {
                **logs,
                "eta_hours": (time.monotonic() - self.monitor.started)
                / max(self.state.global_step - self.monitor.start_step, 1)
                * (args.steps - self.state.global_step)
                / 3600,
            }
        return super().log({**logs, **getattr(self, "loss_parts", {})}, *a, **kw)

    def create_optimizer(self):
        result = super().create_optimizer()
        for group in self.optimizer.param_groups:
            group["foreach"] = False
        self.optimizer.defaults["foreach"] = False
        return result

    def save_model(self, output_dir=None, _internal_call=False):
        if output_dir is None and not _internal_call:
            assert (args.run / "best.json").is_file()
            return
        return super().save_model(output_dir, _internal_call)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--vlm", type=Path, required=True)
    parser.add_argument("--batch", type=power2, default=128)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    args.steps, args.interval = (1, 1) if args.probe else (35000, 5000)
    if args.probe:
        args.batch = 1
    args.run.mkdir(parents=True, exist_ok=False)
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processing

    original = processing.build_processor
    processing.build_processor = lambda name, kwargs: original(
        str(COSMOS) if name == "nvidia/Cosmos-Reason2-2B" else name, kwargs
    )
    cfg = config(args.run, args.batch, args.steps, args.interval, args.probe)
    experiment.Gr00tTrainer = Trainer
    try:
        experiment.run(cfg)
        write(
            args.run / "completion.json",
            dict(
                state="completed",
                step=TRAINER.state.global_step,
                best=json.loads((args.run / "best.json").read_text()),
            ),
        )
    except BaseException as exc:
        oom = (
            isinstance(exc, torch.cuda.OutOfMemoryError)
            or "cuda out of memory" in str(exc).lower()
        )
        write(
            args.run / "failure.json",
            dict(kind="cuda_oom" if oom else type(exc).__name__, message=str(exc)),
        )
        raise SystemExit(42) if oom else exc
