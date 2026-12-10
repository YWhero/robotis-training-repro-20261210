"""Render a tmux ETA using the trainer's existing throughput receipt."""
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo


def read_json(path):
    return json.loads(path.read_text())


def status(run):
    training = run / 'training'
    phase = (run / 'phase').read_text().strip()
    if phase == 'complete' or (training / 'publication_complete.json').is_file():
        return 'Training and upload complete'
    if phase == 'publishing' or (training / 'training_complete.json').is_file():
        return 'Training complete | uploading'
    if phase != 'training':
        return phase.replace('_', ' ')
    path = training / 'throughput.json'
    progress = read_json(path)
    target = int(read_json(training / 'recipe.json')['max_steps'])
    step = min(target, int(progress['step']))
    now = datetime.now(ZoneInfo('Asia/Seoul'))
    progress_label = f'{step:,}/{target:,}'
    if now.timestamp() - path.stat().st_mtime > 180:
        return f'{progress_label} | progress stale'
    baseline = training / 'first_step_gradient_audit.json'
    first_step = int(read_json(baseline)['optimizer_step'])
    elapsed = path.stat().st_mtime - baseline.stat().st_mtime
    if step - first_step < 100 or elapsed <= 0:
        return f'{progress_label} | calculating ETA'
    # A step-to-step wall-clock average covers batch loading and checkpoint saves.
    rate = elapsed / (step - first_step)
    minutes = math.ceil((target - step) * rate / 60)
    hours, minute = divmod(minutes, 60)
    finish = now + timedelta(minutes=minutes)
    return f'{progress_label} | ETA {hours}h {minute:02d}m | {finish:%m-%d %H:%M} KST'


if __name__ == '__main__':
    try:
        print(status(Path(sys.argv[1])))
    except (OSError, ValueError, KeyError):
        print('ETA waiting for progress')
