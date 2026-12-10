"""Wait for the preceding SF run to finish publication and for the MIG to be free."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from common import HERO, CODE, DATA, write
from recovery import active_writer, complete_checkpoint

EXPECTED_CGROUP = "docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope"
PREDECESSOR = HERO / "groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k/training"
MIG_UUID = "MIG-8ad57bb6-6975-5c1d-a0e2-ea1cfdd2b4b1"
PREDECESSOR_CODE = HERO / "taskset_786_790_864_866_unified"
PREDECESSOR_REPO = "Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-Unified-SF-100k-20261029"
PREDECESSOR_TMUX = HERO / ".tmux/unified_786_866.sock"
GIB = 2**30


def read(path):
    return json.loads(path.read_text())


def verify_plan(root):
    plan = read(root / "queue_plan.json")
    if (plan["predecessor_output"] != str(PREDECESSOR) or plan["max_steps"] != 100000
            or plan.get("milestone_steps") != [20000,40000,60000,100000] or not plan["repo"].startswith("Dongkkka/")):
        raise RuntimeError("Queue plan changed")
    if hashlib.sha256((DATA / "receipt.json").read_bytes()).hexdigest() != plan["dataset_receipt_sha256"]:
        raise RuntimeError("Prepared training dataset changed after reservation")
    if hashlib.sha256((HERO / "milestone_uploader.py").read_bytes()).hexdigest() != plan["milestone_uploader_sha256"]:
        raise RuntimeError("Milestone uploader changed after reservation")
    for name, expected in plan["code_sha256"].items():
        path = (CODE / name).resolve()
        if path.parent != CODE or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Queued source changed after reservation: {name}")


def predecessor_ready():
    try:
        complete = read(PREDECESSOR / "training_complete.json")
        upload = read(PREDECESSOR / "upload_verified.json")
        cleanup = read(PREDECESSOR / "cleanup_complete.json")
        expected_steps=[20000,40000,60000,100000]
        if (complete["steps"] != 100000 or complete["smoke"]
                or upload["public"] is not True or upload.get("repo") != PREDECESSOR_REPO
                or upload.get("steps") != 100000
                or upload.get("milestone_steps") != expected_steps
                or cleanup.get("uploaded_milestone_steps") != expected_steps):
            return False, "preceding_100k_or_milestone_publication_incomplete"
        for key in ("final", "best"):
            checkpoint = Path(complete[key]).resolve()
            if checkpoint.parent != PREDECESSOR or not (checkpoint / "complete.json").is_file():
                return False, f"preceding_{key}_checkpoint_unverified"
        if not isinstance(cleanup.get("removed"), list):
            return False, "preceding_cleanup_unverified"
        return True, "preceding_100k_milestones_uploaded_and_cleaned"
    except (FileNotFoundError, KeyError, ValueError, TypeError, json.JSONDecodeError):
        return False, "waiting_for_preceding_100k_upload_cleanup"


def predecessor_pipeline_active():
    result = subprocess.run(["tmux", "-S", str(PREDECESSOR_TMUX), "list-panes", "-t",
        "hero_unified_sf_786_866:0", "-F", "#{pane_dead}"], capture_output=True, text=True)
    return result.returncode == 0 and "0" in result.stdout.split()


def predecessor_recovery(root):
    """Act only after the original pipeline and its training/upload writers exit."""
    if predecessor_pipeline_active() or active_writer(PREDECESSOR.parent):
        return "original_pipeline_still_running"
    complete = PREDECESSOR / "training_complete.json"
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="1", WANDB_MODE="online",
        WANDB_ENTITY="youngwoong95-hanyang-university", CUDA_VISIBLE_DEVICES=MIG_UUID,
        OMP_NUM_THREADS="2", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("WANDB_API_KEY", None)
    env.pop("WANDB_RUN_ID", None)
    if not complete.is_file():
        checkpoints = []
        for path in PREDECESSOR.glob("checkpoint-*"):
            if complete_checkpoint(path) and (path / "sf_projector.pt").is_file():
                checkpoints.append(path)
        if not checkpoints:
            return "preceding_training_stopped_without_resumable_checkpoint"
        ready, _ = resources_ready()
        if not ready:
            return "waiting_resources_to_resume_preceding_training"
        for path in PREDECESSOR.glob("checkpoint-*"):
            if path.is_dir() and path not in checkpoints:
                if path.is_symlink() or path.parent != PREDECESSOR:
                    raise RuntimeError(f"Unsafe preceding checkpoint: {path}")
                with (root / "predecessor_recovery_history.jsonl").open("a") as stream:
                    stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(),
                        "action": "discard_incomplete_preceding_checkpoint", "path": str(path)}) + "\n")
                shutil.rmtree(path)
        checkpoint = max(checkpoints, key=lambda p: int(p.name.split("-")[-1]))
        command = [sys.executable, "-B", str(PREDECESSOR_CODE / "train.py"),
            "--output", str(PREDECESSOR), "--resume", str(checkpoint),
            "--micro-batch", "2", "--effective-batch", "32", "--max-steps", "50000",
            "--save-steps", "1000", "--workers", "0"]
        with (root / "predecessor_resume.log").open("ab", buffering=0) as log:
            code = subprocess.run(command, cwd=HERO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        return "preceding_resume_completed" if code == 0 else f"preceding_resume_failed_{code}"
    command = [sys.executable, "-B", str(PREDECESSOR_CODE / "publish.py"),
        "--output", str(PREDECESSOR), "--repo", PREDECESSOR_REPO]
    with (root / "predecessor_publication_recovery.log").open("ab", buffering=0) as log:
        code = subprocess.run(command, cwd=HERO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    return "preceding_publication_completed" if code == 0 else f"preceding_publication_failed_{code}"


def resources_ready():
    import pynvml
    pynvml.nvmlInit()
    try:
        device = pynvml.nvmlDeviceGetHandleByUUID(MIG_UUID)
        memory = pynvml.nvmlDeviceGetMemoryInfo(device)
        others = []
        for process in pynvml.nvmlDeviceGetComputeRunningProcesses(device):
            try:
                command = Path(f"/proc/{process.pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
            except (FileNotFoundError, PermissionError):
                command = "unknown"
            # This pre-existing 2.3-GiB service stays untouched and is not a training job.
            if "robotis-gpu-lowload/gpu_lowload.py worker" not in command:
                others.append(process.pid)
        gpu = {"total_gib": round(memory.total/GIB, 2), "free_gib": round(memory.free/GIB, 2),
               "other_compute_pids": others}
    finally:
        pynvml.nvmlShutdown()
    cgroup = Path("/sys/fs/cgroup/system.slice") / EXPECTED_CGROUP
    limit = int((cgroup / "memory.max").read_text())
    current = int((cgroup / "memory.current").read_text())
    stat = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
    working = current - int(stat.get("inactive_file", 0))
    available = (limit - working) / GIB
    disk = shutil.disk_usage(HERO).free / GIB
    reasons = []
    if others: reasons.append("assigned_MIG_has_other_compute_processes")
    if memory.free < 60*GIB: reasons.append("assigned_MIG_free_below_60GiB")
    if available < 60: reasons.append("container_working_memory_headroom_below_60GiB")
    if disk < 100: reasons.append("disk_free_below_100GiB")
    return not reasons, {"gpu": gpu, "container_working_memory_headroom_gib": round(available,2),
                         "disk_free_gib": round(disk,2), "reasons": reasons}


def diagnose_failure(root, code):
    category = "unknown"
    if (root / "training/training_complete.json").is_file():
        names = ("publication.log",)
    elif (root / "smoke_verified.json").is_file():
        names = ("training.log",)
    elif (root / "smoke/training_complete.json").is_file():
        names = ("smoke_resume.log", "smoke.log")
    else:
        names = ("smoke.log", "validation.log")
    for name in names:
        path = root / name
        if not path.is_file():
            continue
        tail = path.read_text(errors="replace")[-24000:].lower()
        if "no space left" in tail or "disk reserve" in tail or "insufficient disk" in tail:
            category = "disk_capacity"
            break
        if "out of memory" in tail or "cuda error: out of memory" in tail:
            category = "gpu_or_container_oom"
            break
        if "429" in tail or "timeout" in tail or "connectionerror" in tail or "503" in tail:
            category = "network_or_rate_limit"
        if "wrong w&b account" in tail or "credentials are required" in tail:
            category = "account_authentication"
    checkpoint_status = root / "training/checkpoint_status.json"
    step = None
    if checkpoint_status.is_file():
        try:
            step = read(checkpoint_status).get("step")
        except (ValueError, OSError):
            pass
    return {"utc": datetime.now(timezone.utc).isoformat(), "exit_code": code,
        "category": category, "last_complete_step": step,
        "disk_free_gib": round(shutil.disk_usage(HERO).free / GIB, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    if not root.is_relative_to(HERO) or Path("/etc/hostname").read_text().strip() != "Robotis":
        raise RuntimeError("Wrong workspace or host")
    if EXPECTED_CGROUP not in Path("/proc/1/cgroup").read_text():
        raise RuntimeError("Refusing to run outside verified robotis-container")
    if read(DATA / "validation.json")["status"] != "pass":
        raise RuntimeError("Prepared data has no passing validation receipt")
    root.mkdir(parents=True, exist_ok=True)
    verify_plan(root)
    with (root / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last_phase = None
        last_predecessor_recovery = 0.0
        failures = 0
        while True:
            preceding, reason = predecessor_ready()
            if not preceding:
                if not predecessor_pipeline_active() and not active_writer(PREDECESSOR.parent):
                    if time.monotonic() - last_predecessor_recovery >= 300:
                        last_predecessor_recovery = time.monotonic()
                        try:
                            reason = predecessor_recovery(root)
                        except Exception as error:
                            reason = "preceding_recovery_failed_" + type(error).__name__
                            write(root / "predecessor_recovery_attention.json", {"utc": datetime.now(timezone.utc).isoformat(),
                                "error_type": type(error).__name__, "message": str(error)[:300]})
                preceding, verified_reason = predecessor_ready()
                if preceding:
                    reason = verified_reason
            if preceding:
                verify_plan(root)
                recover = subprocess.run([sys.executable, "-B", str(CODE / "recovery.py"),
                    "--run-root", str(root)], cwd=HERO)
                if recover.returncode:
                    ready, resources = False, None
                    phase = "owned_artifact_recovery_failed"
                elif (root / "training/training_complete.json").is_file():
                    ready, resources = True, {"publication_only": True}
                    phase = "ready_to_publish"
                else:
                    ready, resources = resources_ready()
                    phase = "ready_to_start" if ready else "waiting_for_gpu_memory_or_disk"
            else:
                ready, resources, phase = False, None, reason
            status = {"utc": datetime.now(timezone.utc).isoformat(), "phase": phase,
                "predecessor_output": str(PREDECESSOR), "resources": resources,
                "new_output": str(root / "training"), "pipeline_failures": failures}
            write(root / "queue_status.json", status)
            if phase != last_phase:
                print("QUEUE_STATUS", json.dumps(status, ensure_ascii=False), flush=True)
                last_phase = phase
            if ready:
                verify_plan(root)
                write(root / "queue_status.json", status | {"phase": "pipeline_running"})
                code = subprocess.call(["bash", str(CODE / "run_pipeline.sh"), str(root)], cwd=HERO)
                if code == 0 and (root / "training/upload_verified.json").is_file() and (root / "training/cleanup_complete.json").is_file():
                    write(root / "queue_status.json", status | {"phase": "complete_uploaded_and_cleaned"})
                    return
                failures += 1
                diagnosis = diagnose_failure(root, code)
                write(root / "failure_diagnosis.json", diagnosis)
                write(root / "queue_status.json", status | {"phase": "pipeline_failed_retry_pending",
                    "exit_code": code, "diagnosis": diagnosis})
                print("PIPELINE_FAILURE", json.dumps(diagnosis, ensure_ascii=False), flush=True)
                # A failed process has exited; the next loop verifies checkpoints,
                # cleans only abandoned owned writes, and rechecks memory/disk.
                time.sleep(min(3600, 120 * (2 ** min(failures - 1, 5))))
                continue
            time.sleep(60)


if __name__ == "__main__":
    main()
