"""Capture live 20k/40k SF checkpoints without interrupting its 50k process."""
import argparse
from pathlib import Path
import time

from common import HERO
from milestone import preserve, validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    expected = HERO / 'groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k/training'
    if output != expected or Path('/etc/hostname').read_text().strip() != 'Robotis':
        raise RuntimeError('Wrong SF run or host')
    if 'docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope' not in Path('/proc/1/cgroup').read_text():
        raise RuntimeError('Wrong container')
    remaining = {20000, 40000}
    while remaining:
        for step in sorted(remaining):
            target = output / f'milestones/step_{step}'
            if target.is_dir():
                validate(target, step=step, spatial_forcing=True)
                print('MILESTONE_PRESERVED', step, target, flush=True)
                remaining.remove(step)
                continue
            source = output / f'checkpoint-{step}'
            if (source / 'complete.json').is_file():
                target = preserve(output, step=step, spatial_forcing=True)
                print('MILESTONE_PRESERVED', step, target, flush=True)
                remaining.remove(step)
        if remaining and (output / 'training_complete.json').is_file():
            raise RuntimeError(f'SF 50k phase completed without milestones: {sorted(remaining)}')
        time.sleep(10)


if __name__ == '__main__':
    main()
