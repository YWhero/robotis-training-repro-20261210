"""Verified Molmo handover -> measured maximum safe batch -> persistent TTG training."""

import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from checkpoint_integrity import verify_checkpoint


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs/task905_ttg"
MIN_HEADROOM_GIB = 2.0


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def run_probe(batch, steps=8):
    print(f"Probing batch={batch}, steps={steps}", flush=True)
    run = ROOT / f"probe_b{batch}_s{steps}"
    if (run / "completion.json").exists():
        assert json.loads((run / "completion.json").read_text())["steps"] == steps
        progress = json.loads((run / "progress.json").read_text())
        return progress["gpu_free_gib"] >= MIN_HEADROOM_GIB, progress
    if run.exists():
        raise RuntimeError(f"Inspect unfinished probe before retrying: {run}")
    run.mkdir(parents=True)
    env = {
        **os.environ,
        "TTG_BATCH_SIZE": str(batch),
        "TTG_RUN_DIR": str(run),
        "TTG_PROBE_STEPS": str(steps),
    }
    with (run / "train.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(REPO / "scripts/train_task905_ttg.py")],
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        write(
            ROOT / "supervisor_state.json",
            {"phase": "batch_probe", "batch_size": batch, "probe_steps": steps, "pid": process.pid},
        )
        code = process.wait()
    if code == 0:
        progress = json.loads((run / "progress.json").read_text())
        assert json.loads((run / "completion.json").read_text())["steps"] == steps
        return progress["gpu_free_gib"] >= MIN_HEADROOM_GIB, progress
    failure = (
        json.loads((run / "failure.json").read_text()) if (run / "failure.json").exists() else {}
    )
    if code == 42 and failure.get("kind") == "cuda_oom":
        return False, failure
    # This MIG has restricted NVML process queries; the allocator's OOM diagnostic
    # can itself fail in NVML. Treat only this exact allocator failure as capacity failure.
    if "NVML_SUCCESS == r INTERNAL ASSERT FAILED" in failure.get(
        "message", ""
    ) and "CUDACachingAllocator.cpp" in failure.get("message", ""):
        return False, {**failure, "capacity_failure": "MIG allocator/NVML assertion"}
    raise RuntimeError(
        f"Probe failed for a non-capacity reason: batch={batch}, exit={code}, failure={failure}"
    )


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    proof = ROOT / "molmo_30000_verified_and_stopped.json"
    while not proof.exists() or not (ROOT / "ready.json").exists():
        write(
            ROOT / "supervisor_state.json",
            {"phase": "waiting_for_verified_handover_and_ready_source"},
        )
        time.sleep(30)
    receipt = json.loads(proof.read_text())
    verify_checkpoint(receipt["path"], 30000)
    process_path = Path(f"/proc/{receipt['stopped_pid']}/cmdline")
    if process_path.exists() and process_path.read_bytes():
        raise RuntimeError("Molmo PID still present after handover")
    print("Verified Molmo handover; starting maximum safe batch search", flush=True)
    tests = []
    low, high = 0, 128
    while True:
        good, result = run_probe(high)
        tests.append({"batch_size": high, "passed": good, "result": result})
        write(ROOT / "batch_search.json", {"headroom_gib": MIN_HEADROOM_GIB, "tests": tests})
        if not good:
            break
        low, high = high, high * 2
        if high > 2048:
            raise RuntimeError("Unexpected unbounded capacity search")
    while high - low > 1:
        mid = (low + high) // 2
        good, result = run_probe(mid)
        tests.append({"batch_size": mid, "passed": good, "result": result})
        write(ROOT / "batch_search.json", {"headroom_gib": MIN_HEADROOM_GIB, "tests": tests})
        if good:
            low = mid
        else:
            high = mid
    if not low:
        raise RuntimeError("No safe batch fits")
    # Confirm the boundary across many independently shuffled real-data batches.
    while True:
        good, result = run_probe(low, steps=100)
        tests.append({"batch_size": low, "probe_steps": 100, "passed": good, "result": result})
        if good:
            break
        low -= 1
        if low < 1:
            raise RuntimeError("No stable batch found")
    selection = {
        "selected_batch_size": low,
        "next_batch_boundary": high,
        "minimum_headroom_gib": MIN_HEADROOM_GIB,
        "criterion": "largest integer batch with >=2 GiB observed headroom, 100-step confirmation",
        "tests": tests,
        "selected_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    write(ROOT / "batch_selection.json", selection)
    print(f"Selected batch={low}; starting 200000-step TTG training", flush=True)
    run = ROOT / "train"
    assert not (run / "progress.json").exists(), "Existing production run requires explicit resume"
    env = {
        **os.environ,
        "TTG_BATCH_SIZE": str(low),
        "TTG_RUN_DIR": str(run),
        "TTG_PROBE_STEPS": "0",
        "TTG_MAX_STEPS": "200000",
        "TTG_SAVE_STEPS": "50000",
    }
    with (run / "train.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(REPO / "scripts/train_task905_ttg.py")],
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        write(
            ROOT / "supervisor_state.json",
            {
                "phase": "training",
                "pid": process.pid,
                "batch_size": low,
                "max_steps": 200000,
                "save_steps": 50000,
                "run_dir": str(run.resolve()),
            },
        )
        code = process.wait()
    write(
        ROOT / "supervisor_exit.json",
        {"exit_code": code, "phase": "completed" if code == 0 else "failed"},
    )
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
