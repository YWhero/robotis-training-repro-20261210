#!/usr/bin/env python3
"""Launch the existing GR00T fine-tuner with a startup-installed stop callback."""

import argparse
import json
import runpy
import sys
from pathlib import Path

from transformers import TrainerCallback

from gr00t.experiment.trainer import Gr00tTrainer


class StopAtStepCallback(TrainerCallback):
    def __init__(self, stop_at_step):
        self.stop_at_step = stop_at_step

    def on_step_end(self, args, state, control, **kwargs):
        if self.stop_at_step and state.global_step >= self.stop_at_step:
            args.save_only_model = False
            control.should_save = True
            control.should_training_stop = True
            print(f"Saving full training state at step {state.global_step} and stopping.", flush=True)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if self.stop_at_step:
            marker = Path(args.output_dir) / f"stopped-rank-{args.process_index}.json"
            marker.write_text(json.dumps({"global_step": state.global_step}) + "\n")
        return control


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stop-at-step", type=int, default=0)
    parser.add_argument("--gr00t-repo", type=Path, required=True)
    options, remaining = parser.parse_known_args()
    original_init = Gr00tTrainer.__init__

    def initialize_with_stop(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.add_callback(StopAtStepCallback(options.stop_at_step))

    Gr00tTrainer.__init__ = initialize_with_stop
    launch = options.gr00t_repo / "gr00t/experiment/launch_finetune.py"
    sys.argv = [str(launch), *remaining]
    runpy.run_path(str(launch), run_name="__main__")


if __name__ == "__main__":
    main()
