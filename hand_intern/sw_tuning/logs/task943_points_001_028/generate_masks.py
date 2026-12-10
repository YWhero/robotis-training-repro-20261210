"""Queue current saved Task943 seeds through the existing SAM API and monitor."""
from pathlib import Path
from datetime import datetime, timezone
import json, time, urllib.request
from labeling_storage import atomic_json, digest

OUT=Path(__file__).resolve().parent
BASE='http://127.0.0.1:8770/task000943_head'

def get(path):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE+path,timeout=30) as r:return json.load(r)
        except Exception:
            if attempt==2:raise
            time.sleep(2)

def main():
    token=get('/api/server')['token']
    initial=get('/api/state')
    receipt={'started_utc':datetime.now(timezone.utc).isoformat(),'dataset':initial['dataset'],
             'camera':initial['camera'],'reference_episode0_seed_hash':digest(get('/api/seed?episode=0')),
             'render_review_video':False,'source_modified':False,'jobs':[]}
    for ep in range(1,29):
        seed=get(f'/api/seed?episode={ep}')
        assert [o['name'] for o in seed['objects']]==['target_pad_package','left_gripper']
        sh=digest(seed)
        current=get(f'/api/job?episode={ep}')
        reused=current.get('status') in ('running','awaiting_review','approved') and current.get('seed_hash')==sh
        if not reused:
            assert current.get('status')=='seed_selected',(ep,current)
            req=urllib.request.Request(BASE+'/api/complete',data=json.dumps({'episode':ep}).encode(),method='POST',headers={'Content-Type':'application/json','X-Label-Token':token})
            # A POST is never retried automatically: read job state on ambiguous errors.
            try:
                with urllib.request.urlopen(req,timeout=60) as r:current=json.load(r)
            except Exception:
                current=get(f'/api/job?episode={ep}')
                if current.get('seed_hash')!=sh or current.get('status') not in ('running','awaiting_review'):raise
        receipt['jobs'].append({'episode':ep,'job_id':current['job_id'],'directory':current['directory'],
                                'frames':current['frames'],'seed_hash':sh,'reused_existing':reused,'status':current['status']})
        atomic_json(OUT/'mask_batch.json',receipt)
        print('reused' if reused else 'submitted',ep,current['job_id'],flush=True)
    previous=None
    while True:
        counts={}
        for job in receipt['jobs']:
            state=get(f"/api/job?episode={job['episode']}")
            assert state.get('job_id')==job['job_id'],f"Concurrent job replacement: {job['episode']}"
            for key in ('status','stage','completed','total','label','warning','error'):
                if key in state:job[key]=state[key]
                else:job.pop(key,None)
            counts[job['status']]=counts.get(job['status'],0)+1
        receipt['updated_utc']=datetime.now(timezone.utc).isoformat()
        receipt['counts']=counts
        atomic_json(OUT/'mask_batch.json',receipt)
        key=json.dumps(counts,sort_keys=True)
        if key!=previous:print(receipt['updated_utc'],counts,flush=True);previous=key
        if not counts.get('running'):
            assert digest(get('/api/seed?episode=0'))==receipt['reference_episode0_seed_hash']
            receipt['finished_utc']=datetime.now(timezone.utc).isoformat()
            atomic_json(OUT/'mask_batch.json',receipt)
            return
        time.sleep(20)

if __name__=='__main__':main()
