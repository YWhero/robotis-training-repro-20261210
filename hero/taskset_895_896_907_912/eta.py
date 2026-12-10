"""Read-only training ETA display based on observed wall-clock step progress."""
import argparse
from collections import deque
from datetime import datetime, timedelta
import json
import math
import shutil
from pathlib import Path
import time
from zoneinfo import ZoneInfo

CODE = Path(__file__).resolve().parent
KST = ZoneInfo('Asia/Seoul')


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def duration(seconds):
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def running(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split()[2] != 'Z'
    except (FileNotFoundError, PermissionError):
        return False


def snapshot(root, samples):
    output = root / 'training'
    status = read_json(root / 'status.json', {})
    recipe = read_json(output / 'recipe.json', {})
    progress_path = output / 'throughput.json'
    progress = read_json(progress_path, {})
    phase_complete = read_json(output / 'training_complete.json')
    extension = read_json(root / 'extension_plan.json', {})
    target = max(int(recipe.get('max_steps', 150000)), int(extension.get('target_steps', 0)))
    complete = phase_complete if phase_complete and phase_complete['steps'] >= target else None
    step = min(target, max(int(progress.get('step', 0)), int((phase_complete or {}).get('steps', 0))))
    first_step = output / 'first_step_gradient_audit.json'
    baseline_step = read_json(first_step, {}).get('optimizer_step', 0)
    if baseline_step:
        while samples and samples[0][1] <= baseline_step:
            samples.popleft()
    now = time.time()
    updated = progress_path.stat().st_mtime if progress_path.exists() else now
    point = (updated, step)
    if step and (not samples or samples[-1] != point):
        if samples and (step < samples[-1][1] or updated < samples[-1][0]):
            samples.clear()
        samples.append(point)
    while len(samples) > 2 and samples[1][0] < updated - 120:
        samples.popleft()
    elapsed = samples[-1][0] - samples[0][0] if len(samples) > 1 else 0
    advanced = samples[-1][1] - samples[0][1] if len(samples) > 1 else 0
    seconds_per_step = elapsed / advanced if elapsed >= 20 and advanced > 0 else None
    basis = f'last {elapsed:.0f}s wall time' if seconds_per_step else 'wall time since first step'
    if seconds_per_step is None and first_step.exists() and step:
        started = read_json(first_step, {}).get('optimizer_step', 0)
        if updated > first_step.stat().st_mtime and step > started:
            seconds_per_step = (updated - first_step.stat().st_mtime) / (step - started)
    alive = running(status.get('trainer_pid', -1))
    waiting = bool(extension and not complete and not alive and (phase_complete or {}).get('steps') == 150000)
    active = (alive or waiting) and not complete
    eta = None
    if complete:
        eta = 0
    elif active and seconds_per_step and math.isfinite(seconds_per_step):
        eta = max(0, target - step) * seconds_per_step
    next_step = min(target, (step // 30000 + 1) * 30000)
    uploaded = sorted(int(p.stem.split('_')[-1]) for p in (output / 'uploads').glob('step_*.json'))
    state = 'COMPLETE' if complete else ('RUNNING' if alive else ('WAITING' if waiting else 'STOPPED'))
    lines = [
        f'GR00T 895/896/907/912 | {datetime.fromtimestamp(now, KST):%Y-%m-%d %H:%M:%S} KST | {state}',
        f'STEP {step:,} / {target:,} ({100 * step / target:.2f}%) | batch {recipe.get("micro_batch", "?")}',
    ]
    if eta is not None:
        end = datetime.fromtimestamp(now, KST) + timedelta(seconds=eta)
        lines.append(f'REMAINING {duration(eta)} | FINISH {end:%Y-%m-%d %H:%M:%S} KST')
    else:
        lines.append('REMAINING --:--:-- | FINISH unavailable' if not active else 'REMAINING collecting progress samples...')
    if seconds_per_step:
        lines.append(f'SPEED {seconds_per_step:.3f} s/step | {basis} (includes data loading)')
    else:
        lines.append('SPEED waiting for step progress')
    if active and seconds_per_step:
        lines.append(f'NEXT SAVE {next_step:,} | in {duration((next_step - step) * seconds_per_step)} | uploads {uploaded or "pending"}')
    else:
        lines.append(f'UPLOADS {uploaded or "pending"}')
    age = max(0, now - updated)
    lines.append(f'STEP UPDATED {age:.0f}s ago | training ETA; save/upload completion can add time')
    width = shutil.get_terminal_size((80, 24)).columns
    if width < 70:
        lines = [
            f'GR00T {state} {datetime.fromtimestamp(now, KST):%H:%M:%S} KST',
            f'{step:,}/{target:,} ({100 * step / target:.1f}%) B{recipe.get("micro_batch", "?")}',
            f'ETA {duration(eta)}' if eta is not None else 'ETA unavailable',
            f'END {(datetime.fromtimestamp(now, KST) + timedelta(seconds=eta)):%Y-%m-%d %H:%M} KST' if eta is not None else 'END waiting for progress',
            f'RATE {seconds_per_step:.3f}s/step (wall)' if seconds_per_step else 'RATE collecting samples',
            f'NEXT {next_step // 1000}k in {duration((next_step-step)*seconds_per_step)}' if active and seconds_per_step else f'UPLOADS {uploaded or "pending"}',
            f'Updated {age:.0f}s; save/upload extra',
        ]
    return '\n'.join(line[:max(10, width - 1)] for line in lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    plan = read_json(CODE / 'current_run.json')
    root = Path(plan['root'])
    samples = deque()
    while True:
        try:
            display = snapshot(root, samples)
            print(('' if args.once else '\033[H\033[2J') + display, end='\n' if args.once else '', flush=True)
        except (OSError, ValueError, KeyError) as error:
            print(f'ETA display waiting: {error}', flush=True)
        if args.once:
            return
        time.sleep(max(1, args.interval))


if __name__ == '__main__':
    main()
