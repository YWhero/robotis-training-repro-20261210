#!/usr/bin/env python3
"""Read the native checkpoint and perform one update without modifying it."""

import argparse
import json
import math
import runpy
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args()
    repo = Path("/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/Isaac-GR00T")
    workspace = Path("/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace")
    sys.path.insert(0, str(repo))
    from transformers import TrainerCallback
    from gr00t.experiment.trainer import Gr00tTrainer

    output = options.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    link = output / "checkpoint-4000"
    try:
        link.symlink_to(options.checkpoint.resolve(), target_is_directory=True)
    except FileExistsError:
        assert link.resolve() == options.checkpoint.resolve()

    class VerifyNativeResume(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer
            self.start_verified = False

        def on_train_begin(self, args, state, control, **kwargs):
            schedule = self.trainer.lr_scheduler.state_dict()
            assert state.global_step == 4000 and state.max_steps == 20000
            assert self.trainer.deepspeed.global_steps == 4000
            assert schedule["last_epoch"] == 4000
            expected_lr = 1e-4 * (1 + math.cos(math.pi * (4000 - 1000) / (20000 - 1000))) / 2
            assert all(math.isclose(lr, expected_lr, rel_tol=1e-10) for lr in schedule["_last_lr"])
            self.start_verified = True
            print(f"Verified native resume at step 4000, scheduler LR={expected_lr}.", flush=True)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            assert self.start_verified and state.global_step == 4001
            control.should_save = False
            control.should_training_stop = True
            return control

        def on_train_end(self, args, state, control, **kwargs):
            assert self.start_verified and state.global_step == 4001
            record = {
                "initial_global_step": 4000,
                "completed_global_step": state.global_step,
                "deepspeed_global_steps": self.trainer.deepspeed.global_steps,
                "scheduler_last_epoch": self.trainer.lr_scheduler.state_dict()["last_epoch"],
                "scheduler_total_steps": state.max_steps,
                "original_checkpoint_modified": False,
            }
            assert record["deepspeed_global_steps"] == record["scheduler_last_epoch"] == 4001
            (output / f"native-resume-verified-rank-{args.process_index}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(f"Native resume round trip verified: {record}", flush=True)
            return control

    original_init = Gr00tTrainer.__init__
    original_save = Gr00tTrainer.save_model

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.add_callback(VerifyNativeResume(self))

    def save_model(self, output_dir=None, _internal_call=False):
        if output_dir is None:
            print("Smoke test complete; keeping the source checkpoint at step 4000.", flush=True)
            return
        return original_save(self, output_dir=output_dir, _internal_call=_internal_call)

    Gr00tTrainer.__init__ = initialize
    Gr00tTrainer.save_model = save_model
    launch = repo / "gr00t/experiment/launch_finetune.py"
    dataset = workspace / "datasets/groot_paper_towel_roll_726_729/after_filter/Task_Place_PaperTowelRoll_On_Holder_726_729_merge_lerobot_right_arm_filtered"
    sys.argv = [
        str(launch), "--base-model-path", str(options.checkpoint.resolve()),
        "--dataset-path", str(dataset), "--embodiment-tag", "NEW_EMBODIMENT",
        "--modality-config-path", str(workspace / "groot_n17_modality_config_3cam_right_arm_only.py"),
        "--num-gpus", "2", "--output-dir", str(output), "--max-steps", "20000",
        "--global-batch-size", "96", "--dataloader-num-workers", "8",
        "--save-steps", "1000", "--save-total-limit", "2",
        "--learning-rate", "1e-4", "--state-dropout-prob", "0.1",
    ]
    runpy.run_path(str(launch), run_name="__main__")


if __name__ == "__main__":
    main()
