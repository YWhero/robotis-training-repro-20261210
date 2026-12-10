"""Use only the task's explicitly authenticated W&B account."""
import netrc
import os
from pathlib import Path

import requests

from common import HERO

EMAIL = 'heroywkim@hanyang.ac.kr'
NETRC = HERO/'.config/wandb/core-training.netrc'


def verified_entity():
    if not NETRC.is_file():
        raise RuntimeError('Waiting for the task-specific W&B login')
    auth = netrc.netrc(str(NETRC)).authenticators('api.wandb.ai')
    if not auth or not auth[2]:
        raise RuntimeError('The task-specific netrc has no W&B credential')
    response = requests.post('https://api.wandb.ai/graphql', auth=('api',auth[2]),
        json={'query':'{viewer{email defaultEntity{name}}}'}, timeout=15)
    response.raise_for_status()
    viewer = (response.json().get('data') or {}).get('viewer') or {}
    if viewer.get('email','').casefold() != EMAIL:
        raise RuntimeError(f'W&B login email must be {EMAIL}')
    os.environ['WANDB_API_KEY'] = auth[2]
    os.environ['NETRC'] = str(NETRC)
    return viewer['defaultEntity']['name']


if __name__ == '__main__':
    try:
        print('W&B account verified:', EMAIL, verified_entity(), flush=True)
    except (RuntimeError, ValueError, OSError, requests.RequestException) as error:
        raise SystemExit(f'W&B login pending ({type(error).__name__})')
