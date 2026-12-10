"""Resume the preserved queue after the replacement SAM model is ready."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl, json, os, signal
from labeling_storage import atomic_json, digest
from labeling_sam_client import request

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOCKET = ROOT / 'logs/labeling_sam.sock'

def read(path):
    return json.loads(path.read_text())

def main():
    record = read(OUT / 'priority_receipt.json')
    snapshots = read(OUT / 'queue_before_restart.json')
    by_episode = {j['episode']: j for j in snapshots.values()}
    order = [by_episode[ep] for ep in record['order']]
    assert record['order'] == [29] + list(range(8, 29))
    lock = (ROOT / 'logs/labeling-start.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    paused = []
    try:
        state = request(SOCKET, command='status')
        assert state['ready'] and not state['jobs'], state
        for j in order:
            folder = Path(j['directory'])
            assert read(folder.parent / 'latest.json')['job_id'] == j['job_id']
            assert digest(read(folder / 'seed.json')) == j['seed_hash']
            assert digest(read(folder.parent / 'seed.json')) == j['seed_hash']
            assert not (folder / 'object_masks.npz').exists(), 'Do not overwrite completed masks'
        atomic_json(OUT / 'state_before_queue_recovery.json', {
            j['job_id']: read(Path(j['directory']).parent / 'latest.json') for j in order})
        for pid in (541382, 541386):
            assert b'tools/labeling_app.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
            os.kill(pid, signal.SIGSTOP)
            paused.append(pid)
        for j in order:
            request(SOCKET, command='submit', job=str(Path(j['directory']) / 'job.json'))
            j.update(status='running', pid=state['pid'], resident_instance=state['instance'],
                     resident_socket=str(SOCKET), stage='queued', completed=0, total=j['frames'])
            j.pop('error', None)
            atomic_json(Path(j['directory']).parent / 'latest.json', j)
        state = request(SOCKET, command='status')
        assert {j['job_id'] for j in order} == set(state['jobs'])
        record['initial_error'] = record.pop('error', None)
        record.update(phase='reordered', resumed_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                      new_worker=state, preserved_job_ids=[j['job_id'] for j in order])
        atomic_json(OUT / 'priority_receipt.json', record)
        print('Resumed in order:', record['order'], flush=True)
    finally:
        for pid in paused:
            os.kill(pid, signal.SIGCONT)
        lock.close()

if __name__ == '__main__':
    main()
