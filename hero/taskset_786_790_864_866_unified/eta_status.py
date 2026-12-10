"""Compact, read-only tmux status for the extended 100k-step SF run."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path


KST = timezone(timedelta(hours=9))
TOTAL_STEPS = 100_000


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


def live_monitored_step(root: Path, now: datetime, source_step: int) -> int | None:
    """Use a fresh, PID-checked lower bound between complete checkpoints."""
    try:
        record = json.loads((root / "monitor_status.json").read_text())
        stamp = datetime.fromisoformat(record["utc"])
        age = (now - stamp).total_seconds()
        if (record.get("phase") != "training"
                or record.get("pid_identity_unchanged") is not True
                or int(record.get("target_steps", 0)) != TOTAL_STEPS
                or int(record.get("continuation_source_step", -1)) != source_step
                or not 0 <= age <= 180):
            return None
        # A dead or reused PID cannot make a previous monitor sample look live.
        if process_start(int(record["training_pid"])) > stamp:
            return None
        step = int(record["logged_optimizer_step_lower_bound"])
        return step if source_step <= step <= TOTAL_STEPS else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def status(root: Path) -> str:
    training = root / "training"
    summary_path = training / "training_complete.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    # A recovery replay can run while the previous 50k completion receipt still
    # exists. Show its live progress before interpreting that receipt as current.
    replay_marker = training / 'rebuild_50k_resume_path.txt'
    replay_log = root / 'rebuild_44k_to_50k.log'
    if (summary.get('steps') == 50_000 and replay_marker.is_file()
            and replay_log.is_file()
            and replay_marker.stat().st_mtime > summary_path.stat().st_mtime):
        now = datetime.now(timezone.utc)
        age = now.timestamp() - replay_log.stat().st_mtime
        if age > 300:
            return '44k→50k 복구 재시도/대기 | ETA pending'
        logged = replay_log.read_text(errors='replace').count("'loss':")
        step = min(50_000, 44_000 + 10 * logged)
        elapsed = now.timestamp() - replay_marker.stat().st_mtime
        if step <= 44_000 or elapsed <= 0:
            return f'44k→50k 복구 {step:,}/100,000 | ETA pending'
        seconds_per_step = elapsed / (step - 44_000)
        remaining = (TOTAL_STEPS - step) * seconds_per_step
        finish = (now + timedelta(seconds=remaining)).astimezone(KST)
        return (f'44k→50k 복구 약 {step:,}/100,000 | 남음 ~{format_remaining(remaining)}'
                f' | 예상 {finish:%m/%d %H:%M} KST')
    upload = training / "upload_verified.json"
    cleanup = training / "cleanup_complete.json"
    if summary.get("steps") == TOTAL_STEPS:
        phase = "upload/cleanup complete" if upload.is_file() and cleanup.is_file() else "upload/cleanup pending"
        return f"100,000/100,000 | {phase}"
    if summary.get("steps") == 50_000:
        continuation = training / "continuation_status.json"
        if not continuation.is_file():
            return "50,000/100,000 | continuation pending"
        record = json.loads(continuation.read_text())
        if record.get('phase') == 'failed_retry_pending':
            return '50,000+/100,000 | continuation retry pending'
        checkpoint = training / "checkpoint_status.json"
        state = json.loads(checkpoint.read_text()) if checkpoint.is_file() else {}
        step = max(50_000, min(TOTAL_STEPS, int(state.get("step", 50_000))))
        source_step = int(record.get("source_step", 50_000))
        started = datetime.fromisoformat(record["utc"])
        now = datetime.now(timezone.utc)
        monitored = live_monitored_step(root, now, source_step)
        if monitored is not None:
            step = max(step, monitored)
            decision_path = training / 'performance_tuning_decision.json'
            if decision_path.is_file():
                decision = json.loads(decision_path.read_text())
                rate = float(decision['selected_seconds_per_optimizer_step'])
                if 0 < rate < 60:
                    remaining = (TOTAL_STEPS - step) * rate
                    finish = (now + timedelta(seconds=remaining)).astimezone(KST)
                    return (f"{step:,}/{TOTAL_STEPS:,} | 실측 기반 남음 ~{format_remaining(remaining)}"
                            f" | 예상 {finish:%m/%d %H:%M} KST (잠정)")
        advanced = step - source_step
        if advanced <= 0 or (now - started).total_seconds() <= 0:
            decision_path=training/'performance_tuning_decision.json'
            if decision_path.is_file():
                decision=json.loads(decision_path.read_text())
                rate=float(decision['selected_seconds_per_optimizer_step'])
                if 0 < rate < 60:
                    remaining=(TOTAL_STEPS-step)*rate
                    finish=(now+timedelta(seconds=remaining)).astimezone(KST)
                    return (f"{step:,}/{TOTAL_STEPS:,} | 실측 기반 남음 ~{format_remaining(remaining)}"
                            f" | 예상 {finish:%m/%d %H:%M} KST (잠정)")
            return f"{step:,}/{TOTAL_STEPS:,} | continuation running; ETA pending"
        seconds_per_step = (now - started).total_seconds() / advanced
        remaining = (TOTAL_STEPS - step) * seconds_per_step
        finish = (now + timedelta(seconds=remaining)).astimezone(KST)
        return (f"{step:,}/{TOTAL_STEPS:,} | 남음 ~{format_remaining(remaining)}"
                f" | 예상 {finish:%m/%d %H:%M} KST")
    state = json.loads((root / "monitor_status.json").read_text())
    phase = state.get("phase", "unknown")
    step = min(int(state.get("logged_optimizer_step_lower_bound", 0)), TOTAL_STEPS)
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
