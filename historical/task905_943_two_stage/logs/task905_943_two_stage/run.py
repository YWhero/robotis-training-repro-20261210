"""This authorized run: vision -> verified VLM -> action -> scoped cleanup."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess

from gr00t.experiment.checkpoint_archive import cleanup_completed_run, fingerprint, write_json

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
PLAN = json.loads((RUN / "launch_manifest.json").read_text())
SESSION = PLAN["tmux_session"]
status = {"tmux_session": SESSION, "wandb": PLAN["wandb"], "hf_repo": PLAN["hf_repo"]}


def update(phase, **fields):
    status.update(phase=phase, updated_at_kst=datetime.now(timezone(timedelta(hours=9))).isoformat(), **fields)
    write_json(RUN / "status.json", status)
    print(json.dumps(status, ensure_ascii=False), flush=True)
    subprocess.run(["tmux", "rename-window", "-t", f"{SESSION}:0", phase], check=False)


def train(phase, script):
    settings = PLAN["phases"][phase]
    environment = dict(os.environ)
    # Do not inherit old experiment settings retained by the tmux server.
    for key in PLAN["clear_environment"]:
        environment.pop(key, None)
    environment.update(PLAN["common_environment"])
    environment.update(settings["environment"])
    update(phase, active_wandb_url=PLAN["wandb"][phase]["url"])
    subprocess.run(["bash", script, "--foreground"], cwd=ROOT, env=environment, check=True)


os.chdir(ROOT)
os.environ.update(PLAN["common_environment"])
try:
    train("vision", "./vision-kl.sh")
    update("vision_cleanup")
    export = ROOT / "checkpoints/vision/task905_943_vision_kl-vlm.safetensors"
    export_info = json.loads(export.with_suffix(".json").read_text())
    expected_checkpoint = ROOT / "checkpoints/vision_runs/task905_943_vision_kl/checkpoint-1000"
    if Path(export_info["checkpoint"]).resolve() != expected_checkpoint.resolve():
        raise RuntimeError("VLM export did not come from vision checkpoint 1000")
    if fingerprint(export)["sha256"] != export_info["sha256"]:
        raise RuntimeError("Final VLM export checksum mismatch")
    vision_cleanup = cleanup_completed_run(expected_checkpoint.parent, 1000, remove_checkpoint=True)
    update("vision_ready", vision_cleanup=vision_cleanup, selected_vision_step=1000)
    train("action", "./action-train.sh")
    update("action_cleanup")
    action_cleanup = cleanup_completed_run(ROOT / "checkpoints/groot/task905_943_vlm_action", 100000)
    update("complete", action_cleanup=action_cleanup,
           final_action_checkpoint="checkpoints/groot/task905_943_vlm_action/checkpoint-100000",
           vlm_export=str(export.relative_to(ROOT)))
except BaseException as error:
    failed_phase = status.get("phase", "initialization")
    update("failed", failed_phase=failed_phase, error_type=type(error).__name__, error=str(error))
    raise
