"""Publish reviewed offline Task905 points only after all Task943 masks exist.
Uses the existing labeling HTTP API; run_queue.py queues SAM from the final receipt.
No UI changes, model changes, review approval or overwrite of differing user seeds.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse, fcntl, json, time, urllib.request
from labeling_storage import Dataset, atomic_json, digest
P=Path(__file__).resolve().parent
Q=P.parent/'task943_905_continuation'
CAM='observation.images.rgb.cam_left_head'
SUCCESS={'awaiting_review','approved'}

def now():return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
def get(task,path):
    with urllib.request.urlopen(f'http://127.0.0.1:8770/task000{task}_head'+path,timeout=30) as r:return json.load(r)
def gate():
    status=json.loads((Q/'status.json').read_text())
    if not status.get('task943_generation_complete'):
        return False,{'reason':'waiting for all 87 Task943 SAM jobs','task943':status['tasks']['943']}
    checks=json.loads((Q/'artifact_checks.json').read_text())
    for ep in range(87):
        job=get('943',f'/api/job?episode={ep}')
        if job['status'] not in SUCCESS or checks.get(f'943/{ep}',{}).get('job_id')!=job.get('job_id'):
            return False,{'reason':'waiting for fresh Task943 artifacts','episode':ep,'status':job['status']}
        if digest(get('943',f'/api/seed?episode={ep}'))!=job['seed_hash']:
            return False,{'reason':'Task943 seed edited after generation','episode':ep}
    return True,{'reason':'all 87 Task943 jobs complete with checked artifacts'}

def candidates():
    manifest=json.loads((P/'candidates_ready.json').read_text());assert manifest['complete']
    state=get('905','/api/state')
    assert Path(state['dataset']).name=='Task_000905_SH5_head_tactile_lerobot_v21'
    assert state['camera']==CAM
    episodes={e['episode']:e for e in state['episodes']};assert set(episodes)==set(range(87))
    records={r['episode']:r for r in manifest['episodes']};assert set(records)==set(range(87))
    ds=Dataset(Path(state['dataset']));result=[]
    for ep in range(87):
        seed=json.loads((P/f'ep{ep:03d}/seed.json').read_text());ds.validate_seed(seed)
        assert digest(seed)==records[ep]['seed_hash'],f'Candidate changed after review: {ep}'
        assert seed['episode']==ep and seed['camera']==CAM
        assert [(o['id'],o['name']) for o in seed['objects']]==[(1,'target_pad_package'),(2,'right_gripper')]
        for o in seed['objects']:assert [p['frame'] for p in o['prompts']]==list(range(0,episodes[ep]['length'],20))
        current=get('905',f'/api/seed?episode={ep}')
        assert current=={} or current==seed,f'Preserving user annotation in episode {ep}'
        result.append((ep,seed,records[ep]))
    return state,manifest,result

def publish(state,manifest,items):
    path=P/'receipt.json'
    receipt=json.loads(path.read_text()) if path.exists() else {
        'started_kst':now(),'complete':False,'dataset':state['dataset'],'camera':CAM,
        'frame_step':20,'episodes':[],'source_code_modified':False,'auto_approved':False,
        'generation_gate':'All 87 Task943 masks complete and artifact checked before first write',
        'label_semantics':'Task943 target package + active hand; Task905 uses right_gripper for its right-hand task',
        'review':manifest['review']}
    done={r['episode']:r for r in receipt['episodes']}
    token=get('905','/api/server')['token']
    for ep,seed,record in items:
        current=get('905',f'/api/seed?episode={ep}')
        assert current=={} or current==seed,f'Preserving concurrent user annotation: {ep}'
        job=get('905',f'/api/job?episode={ep}')
        if current!=seed:
            assert job['status'] in ('unlabelled','seed_selected'),(ep,job['status'])
            req=urllib.request.Request('http://127.0.0.1:8770/task000905_head/api/seed',data=json.dumps(seed).encode(),method='POST',headers={'Content-Type':'application/json','X-Label-Token':token})
            try:
                with urllib.request.urlopen(req,timeout=60) as r:job=json.load(r)
            except Exception:
                if get('905',f'/api/seed?episode={ep}')!=seed:raise
        assert get('905',f'/api/seed?episode={ep}')==seed
        done[ep]={**record,'readback_verified':True,'saved_kst':done.get(ep,{}).get('saved_kst',now())}
        receipt['episodes']=[done[i] for i in sorted(done)];atomic_json(path,receipt)
        print('saved Task905',ep,flush=True)
    assert set(done)==set(range(87))
    for ep,seed,_ in items:assert get('905',f'/api/seed?episode={ep}')==seed
    receipt.update(complete=True,finished_kst=now(),total_sampled_frames=sum(r['sampled_frames'] for r in done.values()),total_include_points=sum(r['include_points'] for r in done.values()),total_exclude_points=sum(r['exclude_points'] for r in done.values()))
    atomic_json(path,receipt)
    atomic_json(P/'publisher_status.json',{'updated_kst':now(),'state':'published','episodes':87,'sam_queue_controller':str(Q/'run_queue.py'),'auto_approved':False})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');args=ap.parse_args()
    lock=(P/'publisher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            ready,detail=gate()
            status={'updated_kst':now(),'state':'ready' if ready else 'waiting','gate':detail,'candidates_ready':(P/'candidates_ready.json').exists(),'auto_approved':False}
            atomic_json(P/'publisher_status.json',status)
            if args.check:
                if status['candidates_ready']:state,manifest,items=candidates();status['validated_candidates']=len(items)
                print(json.dumps(status));return
            if ready and status['candidates_ready']:
                state,manifest,items=candidates();publish(state,manifest,items);return
        except Exception as exc:
            atomic_json(P/'publisher_status.json',{'updated_kst':now(),'state':'waiting_error','error':repr(exc),'auto_approved':False})
            print(now(),repr(exc),flush=True)
            if args.check:raise
        time.sleep(30)
if __name__=='__main__':main()
