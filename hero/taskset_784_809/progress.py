"""Read-only progress and ETA for the recovered-809 GR00T training run."""
import argparse
import json
import re
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

HERO = Path(__file__).resolve().parents[1]
RUN = HERO / "groot_workspace/checkpoints/taskset_784_809/2026-10-15_11-07-00_subtasks_right8_50k"
KST = ZoneInfo("Asia/Seoul")
TOTAL = 50_000
LOG_INTERVAL = 10


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}"


def live_trainer():
    result = subprocess.run(
        ["pgrep", "-f", "/code_recovered_809/train.py --output"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def read_progress():
    log = (RUN / "pipeline.log").read_text(errors="replace")
    markers = list(re.finditer(r"Current global step:\s*(\d+)", log))
    anchor = markers[-1] if markers else None
    anchor_step = int(anchor.group(1)) if anchor else 0
    suffix = log[anchor.end():] if anchor else log
    training_lines = [
        line.strip() for line in suffix.splitlines()
        if line.strip().startswith("{'loss':") and "'learning_rate':" in line
    ]
    step = anchor_step + LOG_INTERVAL * len(training_lines)
    resume_time = None
    if anchor:
        candidates = list(re.finditer(
            r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ INFO Resuming from checkpoint",
            log[:anchor.start()],
        ))
        if candidates:
            resume_time = datetime.strptime(
                candidates[-1].group(1), "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=KST)
    checkpoint = json.loads((RUN / "training/checkpoint_status.json").read_text())
    step = min(TOTAL, max(step, int(checkpoint["step"])))
    complete = RUN / "training/training_complete.json"
    if complete.exists():
        step = TOTAL
    loss = None
    if training_lines:
        match = re.search(r"'loss':\s*([0-9.eE+-]+)", training_lines[-1])
        if match:
            loss = float(match.group(1))
    return step, anchor_step, resume_time, loss, checkpoint, complete.exists()


def render():
    now = datetime.now(KST)
    step, anchor, resume_time, loss, checkpoint, complete = read_progress()
    active = live_trainer()
    percent = step / TOTAL * 100
    filled = round(step / TOTAL * 30)
    bar = "#" * filled + "-" * (30 - filled)
    phase = json.loads((RUN / "pipeline_status.json").read_text()).get("phase", "unknown")
    status = phase if complete else "training" if active else "stopped"
    lines = [
        f"HERO GR00T N1.7 | {now:%Y-%m-%d %H:%M:%S} KST",
        f"Status: {status}",
        f"Progress: {step:,} / {TOTAL:,} steps ({percent:.2f}%) [{bar}]",
    ]
    if loss is not None:
        lines.append(f"Last logged training loss: {loss:.4f}")
    if resume_time and step > anchor and active:
        elapsed = max(1, (now - resume_time).total_seconds())
        rate = (step - anchor) / elapsed
        eta = (TOTAL - step) / rate
        finish = now + timedelta(seconds=eta)
        lines.extend([
            f"Since resume: +{step-anchor:,} steps in {duration(elapsed)} ({rate:.3f} steps/s)",
            f"ETA: {duration(eta)} | estimated finish: {finish:%Y-%m-%d %H:%M} KST",
        ])
    else:
        lines.append("ETA: unavailable until resumed steps are logged and trainer is active")
    if (RUN / "training/cleanup_complete.json").exists():
        lines.append("Local checkpoints: removed after verified public upload")
    else:
        lines.append(
            f"Saved: step {checkpoint['step']:,}; best step "
            f"{Path(checkpoint['best']).name.removeprefix('checkpoint-')} "
            f"(validation loss {checkpoint['best_validation_loss']:.5f})"
        )
    verified = RUN / "training/upload_verified.json"
    if verified.exists():
        repo = json.loads(verified.read_text())["repo"]
        lines.append(f"Verified upload: https://huggingface.co/{repo}")
    lines.append("ETA uses the average rate since the latest resume; updates every 10 steps.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="refresh the screen every 10 seconds")
    args = parser.parse_args()
    if not args.watch:
        print(render())
        return
    while True:
        print("\033[2J\033[H" + render(), flush=True)
        time.sleep(10)


if __name__ == "__main__":
    main()
