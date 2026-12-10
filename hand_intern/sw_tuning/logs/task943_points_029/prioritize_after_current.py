"""One-off FIFO reconstruction at an episode boundary; no app-source edits.

Completed outputs, seeds and queued job IDs are preserved. Backends are briefly
paused during the dashboard-owned worker restart so polling cannot mark queued
jobs as failed while their worker identity is being rebound.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl, json, os, signal, sys, time
from labeling_storage import atomic_json, digest
from labeling_sam_client import request
from start_task_labeling import start, stop, occupied

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SOCKET=ROOT/'logs/labeling_sam.sock'
BACKENDS=[541382,541386]

def now():return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
def read(path):return json.loads(Path(path).read_text())
def progress(job):return read(Path(job['directory'])/'progress.json')
def alive(pid):
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False

def main():
    batch=read(ROOT/'logs/task943_points_001_028/mask_batch.json')
    priority=read(OUT/'priority_request.json')
    jobs=batch['jobs']+[priority]
    known={j['job_id'] for j in jobs}
    worker=request(SOCKET,command='status')
    assert set(worker['jobs'])<=known,'Unexpected external jobs; do not reorder them'
    active=[j for j in jobs if progress(j)['status']=='running' and progress(j).get('stage')!='queued']
    assert len(active)==1,active
    current=active[0];assert current['episode']!=29
    record={'requested_kst':now(),'wait_for_episode':current['episode'],'wait_for_job':current['job_id'],
            'priority_episode':29,'old_worker':worker,'phase':'waiting_for_current','source_modified':False}
    atomic_json(OUT/'priority_receipt.json',record)
    print('Waiting for episode',current['episode'],current['job_id'],flush=True)
    while True:
        state=progress(current);folder=Path(current['directory'])
        if state['status']=='failed':raise RuntimeError(state)
        if state['status'] in ('awaiting_review','approved') and not (folder/'frames.npy').exists() and not list(folder.glob('track-*.npy')) and not list(folder.glob('sam2-frames-*')):break
        time.sleep(.02)
    lock=(ROOT/'logs/labeling-start.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    paused=[]
    try:
        assert request(SOCKET,command='status')['instance']==worker['instance']
        for pid in BACKENDS:
            assert b'tools/labeling_app.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
            os.kill(pid,signal.SIGSTOP);paused.append(pid)
        assert b'labeling_sam_worker.py' in Path(f"/proc/{worker['pid']}/cmdline").read_bytes()
        os.kill(worker['pid'],signal.SIGSTOP)
        pending=[j for j in jobs if progress(j)['status']=='running']
        order=[priority]+[j for j in pending if j['episode']!=29]
        assert {j['job_id'] for j in order}=={j['job_id'] for j in pending}
        assert current['job_id'] not in {j['job_id'] for j in order}
        snapshots={}
        for j in order:
            directory=Path(j['directory']);latest=read(directory.parent/'latest.json')
            assert latest['job_id']==j['job_id']
            assert digest(read(directory/'seed.json'))==latest['seed_hash']
            snapshots[j['job_id']]=latest
        atomic_json(OUT/'queue_before_restart.json',snapshots)
        record.update(phase='restarting_at_boundary',completed_current_kst=now(),order=[j['episode'] for j in order])
        atomic_json(OUT/'priority_receipt.json',record)
        print('Restarting worker; order',record['order'],flush=True)
        stop('refilling-label-dashboard')
        if alive(worker['pid']):
            os.kill(worker['pid'],signal.SIGTERM)
            os.kill(worker['pid'],signal.SIGCONT)
        for _ in range(200):
            if not alive(worker['pid']) and not occupied(8770):break
            time.sleep(.1)
        else:raise RuntimeError('Old worker/dashboard did not exit')
        start('refilling-label-dashboard',[sys.executable,'-u','tools/task_labeling_dashboard.py','--catalog',str(ROOT/'configs/labeling_head_training.json')],ROOT/'logs/labeling_tasks_dashboard.log')
        new=None
        for _ in range(120):
            try:
                candidate=request(SOCKET,command='status')
                if candidate['ready'] and candidate['instance']!=worker['instance']:new=candidate;break
            except (OSError,RuntimeError):pass
            time.sleep(.5)
        assert new,'Replacement worker failed to load'
        for j in order:
            request(SOCKET,command='submit',job=str(Path(j['directory'])/'job.json'))
            latest=snapshots[j['job_id']]
            latest.update(status='running',pid=new['pid'],resident_instance=new['instance'],resident_socket=str(SOCKET))
            atomic_json(Path(j['directory']).parent/'latest.json',latest)
        state=request(SOCKET,command='status')
        assert {j['job_id'] for j in order}<=set(state['jobs'])
        record.update(phase='reordered',resumed_kst=now(),new_worker=state,
                      preserved_job_ids=[j['job_id'] for j in order])
        atomic_json(OUT/'priority_receipt.json',record)
        print('Reordered successfully',record['order'],flush=True)
    except BaseException as exc:
        record.update(phase='error',error=repr(exc),error_kst=now())
        atomic_json(OUT/'priority_receipt.json',record)
        raise
    finally:
        for pid in paused:
            if alive(pid):os.kill(pid,signal.SIGCONT)
        if alive(worker['pid']):os.kill(worker['pid'],signal.SIGCONT)
        lock.close()

if __name__=='__main__':main()
