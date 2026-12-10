"""Existing labeling API orchestration; no model/app source changes or approval."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
import fcntl, json, time, urllib.request, zipfile
import numpy as np
from labeling_storage import atomic_json, digest

OUT=Path(__file__).resolve().parent
LOGS=OUT.parent
SUCCESS={'awaiting_review','approved'}
GROUPS=[('943',range(30,58),LOGS/'task943_points_030_057/receipt.json'),
        ('943',range(58,87),LOGS/'task943_points_058_086/receipt.json'),
        ('905',range(87),LOGS/'task905_points_000_086/receipt.json')]

def now(): return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
def get(task,path):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:8770/task000{task}_head'+path,timeout=30) as r:
                return json.load(r)
        except Exception:
            if attempt==2: raise
            time.sleep(2)

def validate_artifacts(job):
    folder=Path(job['directory']);seed=json.loads((folder/'seed.json').read_text())
    assert digest(seed)==job['seed_hash']
    ann=json.loads((folder/'annotations.json').read_text())
    assert ann['frames']==job['frames'] and ann['objects']==seed['objects']
    expected=(job['frames'],seed['height'],seed['width'])
    shapes={}
    for name,keys in [('object_masks.npz',{str(o['id']) for o in seed['objects']}),('masks.npz',{'arr_0'})]:
        with zipfile.ZipFile(folder/name) as z:
            assert set(z.namelist())=={k+'.npy' for k in keys}
            for k in keys:
                with z.open(k+'.npy') as stream:
                    version=np.lib.format.read_magic(stream)
                    shape,order,dtype=np.lib.format._read_array_header(stream,version)
                    assert shape==expected and dtype==np.dtype('uint8'),(name,k,shape,dtype)
                    shapes[name+'/'+k]=list(shape)
    val=json.loads((folder/'seed_validation.json').read_text())
    return {'job_id':job['job_id'],'frames':job['frames'],'shapes':shapes,
            'seed_mismatch_count':len(val['mismatches']),'warning':val.get('warning'),
            'checked_kst':now(),'visual_approval':False}

def main():
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    checks_path=OUT/'artifact_checks.json'
    checks=json.loads(checks_path.read_text()) if checks_path.exists() else {}
    submitted_path=OUT/'submitted_jobs.json'
    submitted=json.loads(submitted_path.read_text()) if submitted_path.exists() else {}
    last=None
    while True:
        try:
            states={t:get(t,'/api/state') for t in ('943','905')}
            for t,s in states.items():
                assert Path(s['dataset']).name==f'Task_000{t}_SH5_head_tactile_lerobot_v21'
                assert s['camera']=='observation.images.rgb.cam_left_head'
                assert [e['episode'] for e in s['episodes']]==list(range(87))
            errors={}
            for t,s in states.items():
                for ep in s['episodes']:
                    key=f'{t}/{ep["episode"]}'
                    if ep['status']=='failed':errors[key]=ep.get('error','SAM failed')
                    if ep['status'] in SUCCESS and checks.get(key,{}).get('job_id')!=ep.get('job_id'):
                        try: checks[key]=validate_artifacts(ep)
                        except Exception as exc: errors[key]='artifact check: '+repr(exc)
            atomic_json(checks_path,checks)
            done943=all(e['status'] in SUCCESS and checks.get(f'943/{e["episode"]}',{}).get('job_id')==e.get('job_id') for e in states['943']['episodes'])
            for task,episodes,receipt_path in GROUPS:
                if task=='905' and not done943: continue
                if not receipt_path.exists():continue
                receipt=json.loads(receipt_path.read_text())
                if not receipt.get('complete'):continue
                records={r['episode']:r for r in receipt['episodes']}
                assert set(records)==set(episodes)
                for ep in episodes:
                    seed=get(task,f'/api/seed?episode={ep}');seed_hash=digest(seed)
                    assert seed_hash==records[ep]['seed_hash'],f'Concurrent seed edits: {task}/{ep}'
                    job=get(task,f'/api/job?episode={ep}')
                    if job['status'] in SUCCESS|{'running'}:
                        assert job['seed_hash']==seed_hash
                        continue
                    if job['status']=='failed':continue
                    assert job['status']=='seed_selected',(task,ep,job['status'])
                    token=get(task,'/api/server')['token']
                    req=urllib.request.Request(f'http://127.0.0.1:8770/task000{task}_head/api/complete',
                        data=json.dumps({'episode':ep}).encode(),method='POST',
                        headers={'Content-Type':'application/json','X-Label-Token':token})
                    try:
                        with urllib.request.urlopen(req,timeout=60) as r:job=json.load(r)
                    except Exception:
                        job=get(task,f'/api/job?episode={ep}')
                        if job.get('seed_hash')!=seed_hash or job['status'] not in SUCCESS|{'running'}:raise
                    assert job['seed_hash']==seed_hash
                    submitted[f'{task}/{ep}']={'job_id':job['job_id'],'seed_hash':seed_hash,'submitted_kst':now()}
                    atomic_json(submitted_path,submitted)
                    print('submitted',task,ep,job['job_id'],flush=True)
            status={'updated_kst':now(),'tasks':{t:dict(Counter(e['status'] for e in s['episodes'])) for t,s in states.items()},
                    'task943_generation_complete':done943,'errors':errors,'submitted_jobs':len(submitted),
                    'checked_jobs':len(checks),'auto_approved':False,'source_modified':False,
                    'order':'943 existing queue -> 30..57 -> 58..86 -> 905 0..86 after all943 complete'}
            atomic_json(OUT/'status.json',status)
            brief=(str(status['tasks']),str(errors))
            if brief!=last:print(now(),status,flush=True);last=brief
            if done943 and all(e['status'] in SUCCESS for e in states['905']['episodes']):
                status['finished_kst']=now();atomic_json(OUT/'status.json',status);return
        except Exception as exc:
            atomic_json(OUT/'controller_error.json',{'time_kst':now(),'error':repr(exc)})
            print('controller error',repr(exc),flush=True)
        time.sleep(30)

if __name__=='__main__':main()
