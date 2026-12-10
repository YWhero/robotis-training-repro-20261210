"""Continue original batch receipts/checks, including priority episode 29."""
from pathlib import Path
from datetime import datetime, timezone
import json, sys, time
from labeling_storage import atomic_json, digest

OUT = Path(__file__).resolve().parent
BATCH = OUT.parent / 'task943_points_001_028'
sys.path.insert(0, str(BATCH))
import generate_masks as api
import verify_masks as checks

def read(path):
    return json.loads(path.read_text())

def main():
    batch = read(BATCH / 'mask_batch.json')
    atomic_json(OUT / 'batch_receipt_before_recovery.json', batch)
    batch.pop('finished_utc', None)
    priority = read(OUT / 'priority_request.json')
    jobs = [priority] + batch['jobs']
    results, errors = {}, {}
    last = None
    while True:
        counts = {}
        for job in jobs:
            ep = job['episode']
            state = api.get(f'/api/job?episode={ep}')
            assert state['job_id'] == job['job_id'], f'Concurrent job replacement: {ep}'
            for key in ('status', 'stage', 'completed', 'total', 'label', 'warning', 'error'):
                if key in state:
                    job[key] = state[key]
                else:
                    job.pop(key, None)
            if ep != 29:
                counts[job['status']] = counts.get(job['status'], 0) + 1
            if ep in results or ep in errors:
                continue
            if state['status'] in ('awaiting_review', 'approved'):
                checks.DEST = (OUT if ep == 29 else BATCH) / 'full_mask_checks'
                checks.DEST.mkdir(exist_ok=True)
                saved = checks.DEST / f'episode_{ep:06d}.json'
                try:
                    cached = read(saved) if saved.exists() else {}
                    results[ep] = cached if cached.get('job_id') == job['job_id'] else checks.check(job)
                    print('checked', ep, 'mismatches', results[ep]['seed_mismatch_count'], flush=True)
                except Exception as exc:
                    errors[ep] = repr(exc)
                    print('check failed', ep, repr(exc), flush=True)
            elif state['status'] == 'failed':
                errors[ep] = state.get('error', 'SAM failed')
        timestamp = datetime.now(timezone.utc).isoformat()
        batch.update(updated_utc=timestamp, counts=counts)
        if not counts.get('running'):
            assert digest(api.get('/api/seed?episode=0')) == batch['reference_episode0_seed_hash']
            batch['finished_utc'] = timestamp
        atomic_json(BATCH / 'mask_batch.json', batch)
        old_results = {ep:r for ep,r in results.items() if ep != 29}
        old_errors = {ep:e for ep,e in errors.items() if ep != 29}
        summary = {'checked':len(old_results), 'failed_checks':old_errors,
                   'total_frames_checked':sum(r['frames'] for r in old_results.values()),
                   'warning_episodes':[ep for ep,r in old_results.items() if r['seed_mismatch_count']],
                   'total_seed_mismatches':sum(r['seed_mismatch_count'] for r in old_results.values()),
                   'episodes':old_results, 'finished':len(old_results)+len(old_errors)==28, 'auto_approved':False}
        atomic_json(BATCH / 'full_mask_checks/summary.json', summary)
        atomic_json(OUT / 'reordered_batch_status.json', {
            'updated_utc':timestamp, 'priority_episode':priority, 'remaining_batch_counts':counts,
            'checked_episodes':sorted(results), 'failed_checks':errors,
            'finished':not any(j['status']=='running' for j in jobs), 'auto_approved':False})
        change = (priority['status'], json.dumps(counts,sort_keys=True))
        if change != last:
            print(timestamp, 'ep29', priority['status'], 'ep1-28', counts, flush=True)
            last = change
        if not any(j['status']=='running' for j in jobs):
            return
        time.sleep(20)

if __name__ == '__main__':
    main()
