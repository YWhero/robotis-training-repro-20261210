"""Compact, read-only tmux status for the ongoing 50k-step training run."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path


KST = timezone(timedelta(hours=9))
TOTAL_STEPS = 50_000


def process_start(pid: int) -> datetime:
    stat = Path(f"/proc/{pid}/stat").read_text()
    fields = stat[stat.rfind(")") + 2 :].split()
    start_ticks = int(fields[19])
    boot_seconds = next(
        int(line.split()[1])
        for line in Path("/proc/stat").read_text().splitlines()
        if line.startswith("btime ")
    )
    return datetime.fromtimestamp(
        boot_seconds + start_ticks / os.sysconf("SC_CLK_TCK"), timezone.utc
    )


def history_samples(path: Path, now: datetime) -> list[tuple[datetime, int]]:
    if not path.is_file():
        return []
    samples = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
            stamp = datetime.fromisoformat(row["utc"])
            step = int(row["logged_optimizer_step_lower_bound"])
            if 0 <= (now - stamp).total_seconds() <= 1800:
                samples.append((stamp, step))
        except (ValueError, KeyError, TypeError):
            continue
    return samples


def format_remaining(seconds: float) -> str:
    hours = round(seconds / 3600)
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h" if days else f"{hours}h"


def status(root: Path) -> str:
    state = json.loads((root / "monitor_status.json").read_text())
    phase = state.get("phase", "unknown")
    step = min(int(state.get("logged_optimizer_step_lower_bound", 0)), TOTAL_STEPS)
    if phase == "complete_uploaded_cleaned":
        return "50,000/50,000 | upload/cleanup complete"
    if phase != "training" or not state.get("pid_identity_unchanged"):
        return f"{step:,}/{TOTAL_STEPS:,} | {phase}"
    now = datetime.now(timezone.utc)
    stamp = datetime.fromisoformat(state["utc"])
    if (now - stamp).total_seconds() > 180:
        return f"{step:,}/{TOTAL_STEPS:,} | monitor stale"
    samples = history_samples(root / "monitor_history.jsonl", now)
    earlier = next(
        ((time, previous) for time, previous in samples
         if (stamp - time).total_seconds() >= 120 and step - previous >= 20),
        None,
    )
    if earlier:
        elapsed = (stamp - earlier[0]).total_seconds()
        advanced = step - earlier[1]
    else:
        elapsed = (stamp - process_start(int(state["training_pid"]))).total_seconds()
        advanced = step
    if elapsed <= 0 or advanced <= 0:
        return f"{step:,}/{TOTAL_STEPS:,} | ETA pending"
    seconds_per_step = elapsed / advanced
    remaining = (TOTAL_STEPS - step) * seconds_per_step
    finish = (now + timedelta(seconds=remaining)).astimezone(KST)
    return (f"{step:,}/{TOTAL_STEPS:,} | 남음 ~{format_remaining(remaining)}"
            f" | 예상 {finish:%m/%d %H:%M} KST")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    try:
        print(status(args.run_root))
    except (OSError, ValueError, KeyError, TypeError):
        print("ETA unavailable")
