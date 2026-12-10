"""Retire the pad-only action run and start its successor."""

import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import time


WORKSPACE = Path(__file__).resolve().parent
OLD_RUN = WORKSPACE / "runs/whitepad_direct_mi01_35k_20261203/train"
STEP = 5000


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def command_is_old_trainer(pid):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    return b"scripts/masked_sequence/action.py" in args and os.fsencode(OLD_RUN) in args


def verified_archive():
    status = read_json(OLD_RUN / "archive_status.json")
    receipt = read_json(OLD_RUN / "hf_archive" / f"checkpoint-{STEP}.json")
    if (
        status.get("state") == "verified_and_removed"
        and status.get("step") == STEP
        and status.get("index_revision")
        and receipt.get("status") == "verified"
        and status.get("revision") == receipt.get("revision")
        and receipt.get("local_removed_at_utc")
        and not (OLD_RUN / f"checkpoint-{STEP}").exists()
    ):
        return receipt
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-trainer-pid", type=int, required=True)
    parser.add_argument("--stop-before-first-save", action="store_true")
    args = parser.parse_args()
    old_pid = args.old_trainer_pid
    if not command_is_old_trainer(old_pid) and verified_archive() is None:
        raise RuntimeError("No matching trainer or verified old checkpoint")

    reported = None
    while (receipt := verified_archive()) is None:
        if not command_is_old_trainer(old_pid):
            raise RuntimeError(
                "Pad-only trainer exited before publishing a verified checkpoint"
            )
        current = read_json(OLD_RUN / "progress.json").get("step", 0)
        status = read_json(OLD_RUN / "archive_status.json")
        if (
            args.stop_before_first_save
            and 0 < current < STEP - 10
            and status.get("state") != "uploading"
            and not (OLD_RUN / f"checkpoint-{STEP}").exists()
        ):
            print(
                f"Stopping before the first checkpoint at the user's requested transition ({current=})",
                flush=True,
            )
            break
        marker = current // 100
        if marker != reported:
            print(f"Pad-only trainer at {current}/{STEP}", flush=True)
            reported = marker
        time.sleep(5)

    if command_is_old_trainer(old_pid):
        old_process = Path(f"/proc/{old_pid}")
        workers = (old_process / f"task/{old_pid}/children").read_text().split()
        os.kill(old_pid, signal.SIGINT)
        stop_deadline = time.monotonic() + 60
        while any(command_is_old_trainer(pid) for pid in [old_pid, *workers]):
            if time.monotonic() > stop_deadline:
                raise RuntimeError("The pad-only trainer is still shutting down")
            time.sleep(1)
    stopped_steps = read_json(OLD_RUN / "progress.json").get("step", STEP)
    stop_receipt = dict(
        reason="user_requested_relative_2d_retraining",
        stopped_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        old_trainer_pid=old_pid,
        last_logged_step=stopped_steps,
        checkpoint_step=STEP if receipt else None,
        checkpoint_repo=receipt["repo_id"] if receipt else None,
        checkpoint_path=receipt["path_in_repo"] if receipt else None,
        checkpoint_revision=receipt["revision"] if receipt else None,
    )
    (OLD_RUN / "transition_stop.json").write_text(
        json.dumps(stop_receipt, indent=2) + "\n"
    )
    if receipt:
        print(f"Pad-only checkpoint preserved at {receipt['revision']}.", flush=True)
    print("Starting relative 2D training.", flush=True)
    launcher = WORKSPACE / "launch_relative_action.sh"
    os.execvp("bash", ["bash", str(launcher)])


if __name__ == "__main__":
    main()
