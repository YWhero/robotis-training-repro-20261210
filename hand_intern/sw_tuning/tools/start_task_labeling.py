"""Start both task backends without touching independent training sessions."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from labeling_storage import Dataset, atomic_json
from task_labeling_dashboard import ROOT, read_catalog, service_tasks


def get(port, path):
    with urlopen(f'http://127.0.0.1:{port}{path}', timeout=5) as response:
        return json.load(response)


def has_session(name):
    return subprocess.run(['tmux', 'has-session', '-t', '=' + name],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def session_name(task, camera):
    # Keep old browser tokens and pilot routes valid until the user refreshes.
    if task['id'] == 'pilot000943':
        return 'refilling-label-' + camera['camera']
    return f'sh5-label-{task["id"]}-{camera["camera"]}'


def stop(name):
    if has_session(name):
        subprocess.run(['tmux', 'kill-session', '-t', '=' + name], check=True)


def start(name, arguments, log):
    command = f'cd {shlex.quote(str(ROOT))} && exec {shlex.join(arguments)} >> {shlex.quote(str(log))} 2>&1'
    subprocess.run(['tmux', 'new-session', '-d', '-s', name, command], check=True)


def occupied(port):
    with socket.socket() as sock:
        return sock.connect_ex(('127.0.0.1', port)) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=ROOT / 'configs/labeling_tasks.json')
    parser.add_argument('--stop', action='store_true')
    args = parser.parse_args()
    catalog = read_catalog(args.catalog)
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    with (logs / 'labeling-start.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        services = []
        for task in service_tasks(catalog):
            modality_path = Path(task['dataset']) / 'meta/modality.json'
            modality = json.loads(modality_path.read_text()) if modality_path.exists() else {}
            for camera in task['cameras']:
                key = modality.get('video', {}).get(camera['camera'], {}).get('original_key', 'observation.images.rgb.' + camera['camera'])
                name = session_name(task, camera)
                if args.stop:
                    stop(name)
                    continue
                dataset = Dataset(task['dataset'], key)
                if not dataset.episodes:
                    raise ValueError(f'Empty dataset: {task["dataset"]}')
                for ep, metadata in dataset.episodes.items():
                    if not dataset.video(ep).is_file():
                        raise FileNotFoundError(dataset.video(ep))
                    dataset.instruction(ep, 0)
                    dataset.instruction(ep, metadata['length'] - 1)
                try:
                    current = get(camera['port'], '/api/state')
                except Exception:
                    current = None
                    if occupied(camera['port']):
                        raise RuntimeError(f'Port {camera["port"]} occupied by an unresponsive service')
                if current and any(e.get('status') == 'running' for e in current['episodes']):
                    raise RuntimeError('SAM generation is running; wait for it before restarting labeling services')
                if current and not has_session(name):
                    raise RuntimeError(f'Port {camera["port"]} is not managed by this launcher')
                reuse = current is not None and Path(current['dataset']).resolve() == dataset.root and current['camera'] == key
                services.append((task, camera, key, name, reuse))
        if args.stop:
            stop('refilling-label-dashboard')
            print('Task labeling servers stopped.')
            return

        try:
            running_catalog = get(8770, '/api/catalog')
        except Exception:
            running_catalog = None
        if occupied(8770) and not has_session('refilling-label-dashboard'):
            raise RuntimeError('Port 8770 is not managed by this launcher')
        from labeling_sam_client import request
        try:
            worker = request(logs / 'labeling_sam.sock', command='status')
        except (OSError, RuntimeError):
            worker = {}
        if worker.get('jobs'):
            raise RuntimeError('Shared SAM worker still has queued/running jobs; wait for completion')
        if running_catalog != catalog:
            stop('refilling-label-dashboard')
            for _ in range(100):
                if not occupied(8770):
                    break
                time.sleep(.1)
            else:
                raise RuntimeError('Old dashboard did not release port 8770')
        for task, camera, key, name, reuse in services:
            if reuse:
                continue
            stop(name)
            config = logs / f'labeling_{task["id"]}_{camera["key"]}.json'
            atomic_json(config, {'dataset': task['dataset'], 'camera': key, 'gpu': 0,
                                 'render_review_video': False, 'resident_socket': str(logs / 'labeling_sam.sock')})
            start(name, [sys.executable, '-u', 'tools/labeling_app.py', '--config', str(config),
                         '--port', str(camera['port'])], logs / f'labeling_{task["id"]}_{camera["key"]}.log')
        if not has_session('refilling-label-dashboard'):
            start('refilling-label-dashboard', [sys.executable, '-u', 'tools/task_labeling_dashboard.py',
                  '--catalog', str(args.catalog.resolve())], logs / 'labeling_tasks_dashboard.log')
        for attempt in range(180):
            try:
                assert get(8770, '/api/catalog') == catalog
                assert request(logs / 'labeling_sam.sock', command='status')['ready']
                for task, camera, key, _, _ in services:
                    state = get(8770, camera['route'] + '/api/state')
                    assert Path(state['dataset']).resolve() == Path(task['dataset']) and state['camera'] == key
                    assert len(state['episodes']) == len(Dataset(task['dataset'], key).episodes)
                break
            except Exception as exc:
                if attempt == 179:
                    raise RuntimeError(f'Startup failed: {exc}; see logs/labeling_tasks_dashboard.log')
                time.sleep(1)
        for task in catalog['tasks']:
            print(f'{task["label"]}: {len(Dataset(task["dataset"]).episodes)} episodes')
        print('Ready: http://localhost:8770/ — refresh the browser, then choose Task.')


if __name__ == '__main__':
    main()
