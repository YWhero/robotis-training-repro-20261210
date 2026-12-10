"""Isolated action/TTG training with a frozen VisionKL-1000 teacher."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import uuid

HERE = Path(__file__).resolve().parent
YW = HERE.parent
REPO = Path(os.environ["GROOT_TTG_ROOT"])
RUNS = YW / "runs/attention_transfer"
SOURCE = REPO / "outputs/masked_sequence_20261120/data"
VLM = YW.parent / "checkpoints/vision/task905_943_vision_kl-vlm.safetensors"
SHA = "2c41b2d644f57c3b07026d79658c63b6697c4254ac1748c234b4d3f89e2e6684"
HUB = "RobotisSW/Task905-943-GR00T-YW-Attention"
PROJECT = "sh5-yw-attention-transfer"


def file_hash(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def archive_step(base, api, archive, run, step, val_loss):
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    folder = run / f"checkpoint-{step}"
    receipt = base.verify_checkpoint(folder, step)
    if (folder / "complete.json").exists():
        if json.loads((folder / "complete.json").read_text()) != receipt or file_hash(
            folder / "transfer.py"
        ) != file_hash(HERE / "transfer.py"):
            raise ValueError("Local checkpoint completion record differs")
    else:
        shutil.copy2(HERE / "transfer.py", folder / "transfer.py")
        base.write(folder / "complete.json", receipt)
    archive.archive_checkpoints(run, step, api=api)
    saved = json.loads((run / "hf_archive" / (folder.name + ".json")).read_text())
    receipt.update(
        step=step,
        path_in_repo=saved["path_in_repo"],
        revision=saved["revision"],
        repo_id=HUB,
        validation_loss=val_loss,
    )
    receipt.pop("path", None)
    previous = (
        json.loads((run / "best.json").read_text())
        if (run / "best.json").exists()
        else None
    )
    if previous is None or val_loss < previous["validation_loss"]:
        ops = [
            CommitOperationAdd(
                path_in_repo=f"{run.name}/best.json",
                path_or_fileobj=json.dumps(receipt).encode(),
            )
        ]
        head = api.repo_info(HUB).sha
        if previous and previous["step"] % 20000:
            old_name = f"checkpoint-{int(previous['step'])}"
            old_path = f"{run.name}/{old_name}"
            if previous["path_in_repo"] != old_path:
                raise ValueError("Best pointer outside run")
            old_saved = json.loads(
                (run / "hf_archive" / (old_name + ".json")).read_text()
            )
            if archive.remote_files(api, HUB, old_path, head):
                archive.verify_remote(api, HUB, old_path, head, old_saved["files"])
                ops.append(CommitOperationDelete(path_in_repo=old_path, is_folder=True))
            else:
                # A previous attempt may have committed best+delete atomically.
                from huggingface_hub import hf_hub_download

                pointer = hf_hub_download(
                    HUB, f"{run.name}/best.json", revision=head, token=api.token
                )
                if json.loads(Path(pointer).read_text()) != receipt:
                    raise ValueError("Remote best pointer and local receipts disagree")
        api.create_commit(
            HUB,
            operations=ops,
            parent_commit=head,
            commit_message=f"Update {run.name} best to {step}",
        )
        base.write(run / "best.json", receipt)
        import wandb

        if wandb.run:
            wandb.run.summary.update(
                {"best_step": step, "best_composite_loss": val_loss}
            )
    base.write(run / "latest_checkpoint.json", receipt)
    archive.cleanup_completed_run(run, step, remove_checkpoint=True, api=api)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["baseline", "kl", "floor"], default="floor")
    parser.add_argument(
        "--name", help="Unique experiment name below runs/attention_transfer"
    )
    parser.add_argument(
        "--batch", type=int, default=8, help="Microbatch (effective batch is 128)"
    )
    parser.add_argument("--lambda-kl", type=float, default=0.01)
    parser.add_argument("--region-fraction", type=float, default=0.8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One real update and two-task offline replay",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Verified local copy of this run's full checkpoint",
    )
    parser.add_argument(
        "--recover-archive",
        action="store_true",
        help="Finish a pending checkpoint upload and exit",
    )
    opt = parser.parse_args()
    if (
        opt.batch <= 0
        or 128 % opt.batch
        or not 0 <= opt.lambda_kl <= 1
        or not 0 < opt.region_fraction < 1
    ):
        parser.error(
            "Batch must divide 128; KL weight in [0,1] and region fraction in (0,1)"
        )
    if opt.recover_archive and (not opt.name or opt.resume_from or opt.smoke):
        parser.error(
            "--recover-archive requires an existing production --name and --mode"
        )
    if opt.resume_from and (not opt.name or opt.smoke):
        parser.error("Resume requires --name and a production checkpoint")
    name = (
        opt.name
        or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    )
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,75}", name):
        parser.error("Use letters, digits, _ and - for --name")
    run = RUNS / f"yw-{opt.mode}-{name}"
    if run.resolve() != run or RUNS.resolve() != RUNS:
        raise ValueError("Output path must stay in the isolated experiment directory")
    smoke = opt.smoke
    steps = 1 if smoke else 200000
    batch = 2 if smoke else opt.batch
    accum = 1 if smoke else 128 // batch
    attention = dict(
        mode=opt.mode,
        teacher_layer=15,
        blocks=[26, 30],
        region_fraction=opt.region_fraction,
        lambda_kl=0 if opt.mode == "baseline" else opt.lambda_kl,
        lambda_warmup_steps=1000,
    )
    manifest = dict(
        attention=attention,
        vlm_sha256=SHA,
        vlm_source={
            "repo": "RobotisSW/Task905-943-GR00T-VisionKL-Tactile",
            "revision": "cef0653dbca86b05997cfb9f76e4f9308eb1425c",
            "path": "task905_943_vision_kl/checkpoint-1000",
        },
        base_revision="2fc962b973bccdd5d8ce4f67cc63b264d6886495",
        data=str(SOURCE),
        run=run.name,
        max_steps=steps,
        microbatch=batch,
        accumulation=accum,
        effective_batch=batch * accum,
        lr=2e-5,
        ttg_weight=0.1,
        save_steps=20000,
        eval_steps=2000,
        first_eval_step=10,
        best="min held-out action flow MSE + 0.1 * normalized TTG SmoothL1",
        wandb_project=None if smoke else PROJECT,
        hf_repository=None if smoke else HUB,
        source_sha256={
            f: file_hash(HERE / f)
            for f in ("train.py", "transfer.py", "validation.py", "run.sh")
        },
        data_receipt_sha256=file_hash(SOURCE / "receipt.json"),
    )
    if not all(
        p.is_file()
        for p in (
            VLM,
            YW / "prepared/manifest.json",
            SOURCE / "validation/meta/episodes.jsonl",
        )
    ):
        raise FileNotFoundError("Missing VLM, data split or SAM inventory")
    if opt.dry_run:
        print(json.dumps({"path": str(run), **manifest}, indent=2))
        return

    import torch

    if not opt.recover_archive and (
        not torch.cuda.is_available() or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("Select one allocated CUDA device")
    minimum = 38 if batch <= 8 else 60
    if not opt.recover_archive and torch.cuda.mem_get_info()[0] < minimum * 2**30:
        raise RuntimeError(
            f"Selected GPU has less than {minimum} GiB free for this run"
        )
    if not opt.recover_archive and file_hash(VLM) != SHA:
        raise ValueError("VisionKL overlay digest mismatch")
    if opt.resume_from:
        checkpoint = opt.resume_from.resolve()
        if json.loads((checkpoint / "run_manifest.json").read_text()) != manifest:
            raise ValueError("Resume checkpoint belongs to a different run or settings")
        if json.loads((run / "run_manifest.json").read_text()) != manifest:
            raise ValueError("Local run settings differ from checkpoint")
    elif opt.recover_archive:
        if json.loads((run / "run_manifest.json").read_text()) != manifest:
            raise ValueError("Recovery settings differ from original run")
    else:
        run.mkdir(parents=True, exist_ok=False)
    # Hold through training, including HF reconciliation after each save.
    lock = (run / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(
        WANDB_MODE="disabled" if smoke else "online",
        WANDB_DIR=str(run),
        WANDB_RUN_ID=run.name,
        WANDB_RESUME="must" if opt.resume_from else "never",
        WANDB_LOG_MODEL="false",
        HF_CHECKPOINT_REPO=HUB,
        HF_CHECKPOINT_TOKEN_NAME="sw",
    )
    os.environ.update(HF_XET_CACHE=str(run / "xet"), HF_XET_CHUNK_CACHE_SIZE_BYTES="0")
    os.environ["HF_HUB_OFFLINE"] = "1" if smoke else "0"
    os.environ["WANDB_ENTITY"] = os.environ.get(
        "YW_WANDB_ENTITY", "donggunkim-kyung-hee-university"
    )
    # Import the existing trainer with its own argument contract in this process.
    sys.argv = [
        "action.py",
        "--run",
        str(run),
        "--vlm",
        str(VLM),
        "--batch",
        str(batch),
        "--steps",
        str(steps),
        "--save-steps",
        "20000",
        "--eval-steps",
        "2000",
        "--wandb-project",
        PROJECT,
    ] + (["--probe"] if smoke else ["--archive-all", "--keep-best"])
    if opt.resume_from:
        sys.argv.extend(["--resume-from", str(checkpoint)])
    import action as base
    from transfer import attach
    from validation import Heldout
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processing

    original_processor = processing.build_processor

    def processor(name, kwargs):
        return original_processor(
            str(base.old.COSMOS) if name == "nvidia/Cosmos-Reason2-2B" else name, kwargs
        )

    processing.build_processor = processor
    data = run / "dataset"
    if not opt.resume_from and not opt.recover_archive:
        for split in ("train", "validation"):
            dest = data / split
            shutil.copytree(SOURCE / split / "meta", dest / "meta")
            for payload in ("data", "videos"):
                (dest / payload).symlink_to(
                    SOURCE / split / payload, target_is_directory=True
                )
        base.write(run / "run_manifest.json", manifest)
    base.DATA = base.old.DATA = data
    if not smoke:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import get_stored_tokens

        api = HfApi(token=get_stored_tokens()["sw"])
        if api.whoami()["name"] != "RobotisSW":
            raise ValueError("Selected credential must own RobotisSW")
        api.create_repo(HUB, private=False, exist_ok=True)
        archive = base.support(
            "yw_checkpoint_archive", "gr00t/experiment/checkpoint_archive.py"
        )
        head = api.repo_info(HUB).sha
        if opt.recover_archive:
            pending = list(run.glob("checkpoint-*"))
            if len(pending) != 1:
                raise ValueError("Expected one pending local checkpoint")
            (folder,) = pending
            step = int(folder.name.split("-")[-1])
            val_loss = json.loads(
                (run / "validation" / f"step_{step:06d}.json").read_text()
            )["composite_loss"]
            archive_step(base, api, archive, run, step, val_loss)
            return
        if not opt.resume_from and archive.remote_files(api, HUB, run.name, head):
            raise FileExistsError(f"{HUB}/{run.name}")
        if opt.resume_from:
            receipt = json.loads((run / "latest_checkpoint.json").read_text())
            if checkpoint.name != f"checkpoint-{receipt['step']}":
                raise ValueError(
                    "Resume the latest archived step to preserve this run's history"
                )
            base.verify_checkpoint(checkpoint, receipt["step"])
            saved = json.loads(
                (run / "hf_archive" / (checkpoint.name + ".json")).read_text()
            )
            if archive.inventory(checkpoint) != saved["files"]:
                raise ValueError("Restored checkpoint differs from verified archive")
    base.Heldout = lambda: Heldout(
        base.old, data, run, YW / "prepared/manifest.json", smoke
    )

    class Monitor(base.Monitor):
        def on_step_end(self, args, state, control, model, **kwargs):
            if smoke:
                loss = self.validation.evaluate(model)
                current = next(
                    p for p in model.action_head.model.parameters() if p.requires_grad
                )
                action_updated = not torch.equal(
                    current.detach().cpu(), self.initial_action
                )
                frozen = base.digest(model.backbone) == self.initial
                if not frozen or not action_updated:
                    raise RuntimeError("Expected updated action weights and frozen VLM")
                base.write(
                    run / "smoke.json",
                    {
                        "step": state.global_step,
                        "validation_loss": loss,
                        **self.validation.last_metrics,
                        "train": self.trainer.loss_parts,
                        "frozen": frozen,
                        "action_updated": action_updated,
                        "finite_replay": True,
                    },
                )
                control.should_save = False
                return
            return super().on_step_end(args, state, control, model, **kwargs)

        def on_save(self, args, state, control, **kwargs):
            import time

            started = time.monotonic()
            if base.digest(self.trainer.model.backbone) != self.initial:
                raise ValueError("Frozen VLM changed before save")
            archive_step(base, api, archive, run, state.global_step, self.pending)
            self.archive_seconds += time.monotonic() - started

    base.Monitor = Monitor

    class Trainer(base.Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            attach(self.model, attention)
            import wandb

            if wandb.run:
                wandb.config.update(
                    {"attention_transfer": attention, "effective_batch": batch * accum}
                )

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            loss, out = super().compute_loss(model, inputs, True, num_items_in_batch)
            weight = attention["lambda_kl"] * min(
                1, (self.state.global_step + 1) / attention["lambda_warmup_steps"]
            )
            if weight:
                loss = loss + weight * out["yw/kl"]
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite transfer loss")
            self.loss_parts.update(
                {k: float(v.detach()) for k, v in out.items() if k.startswith("yw/")}
            )
            self.loss_parts["yw/lambda"] = weight
            return (loss, out) if return_outputs else loss

        def save_model(self, output_dir=None, _internal_call=False):
            if smoke and output_dir is None and not _internal_call:
                return
            return super().save_model(output_dir, _internal_call)

    cfg = base.old.config(True)
    cfg.training.start_from_checkpoint = str(
        checkpoint if opt.resume_from else base.BASE
    )
    cfg.training.gradient_accumulation_steps = accum
    cfg.training.save_steps = 20000
    cfg.training.logging_steps = 1 if smoke else 10
    cfg.training.warmup_ratio = 0.0 if smoke else 1000 / steps
    if smoke:
        cfg.training.dataloader_num_workers = 0
    base.old.experiment.Gr00tTrainer = Trainer
    base.old.experiment.run(cfg)
    base.write(
        run / "completed.json", {"step": base.TRAINER.state.global_step, "smoke": smoke}
    )


if __name__ == "__main__":
    main()
