"""Publish visually checked episode29 prompts without changing other episodes."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json, urllib.request
from labeling_storage import atomic_json, digest

OUT=Path(__file__).resolve().parent
BASE='http://127.0.0.1:8770/task000943_head'

def get(path):
    with urllib.request.urlopen(BASE+path,timeout=30) as r:return json.load(r)

def main():
    seed=json.loads((OUT/'ep029/seed.json').read_text())
    original=json.loads((OUT/'reference_episode29.json').read_text())
    state=get('/api/state');episode=next(e for e in state['episodes'] if e['episode']==29)
    expected=list(range(0,episode['length'],20))
    assert seed['episode']==29 and len(expected)==25
    for obj in seed['objects']:
        assert [p['frame'] for p in obj['prompts']]==expected
        assert all(1 in p['labels'] and 0 in p['labels'] for p in obj['prompts'])
    references={ep:digest(get(f'/api/seed?episode={ep}')) for ep in (0,28)}
    current=get('/api/seed?episode=29')
    assert current==original or current==seed,'User annotations changed; preserve and merge before publishing'
    job=get('/api/job?episode=29');assert job['status'] in ('unlabelled','seed_selected'),job
    if current!=seed:
        token=get('/api/server')['token']
        req=urllib.request.Request(BASE+'/api/seed',method='POST',data=json.dumps(seed).encode(),headers={'Content-Type':'application/json','X-Label-Token':token})
        with urllib.request.urlopen(req,timeout=60) as response:job=json.load(response)
    assert get('/api/seed?episode=29')==seed
    assert job['status']=='seed_selected'
    assert all(digest(get(f'/api/seed?episode={ep}'))==h for ep,h in references.items())
    receipt={'created_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'episode':29,'dataset':state['dataset'],
             'camera':seed['camera'],'source_frames':episode['length'],'prompt_frames':expected,'sampled_frames':len(expected),
             'labels':[o['name'] for o in seed['objects']],
             'include_points':sum(sum(p['labels']) for o in seed['objects'] for p in o['prompts']),
             'exclude_points':sum(p['labels'].count(0) for o in seed['objects'] for p in o['prompts']),
             'review':'All 25 original sampled frames visually inspected; Include points manually selected on picked package and left gripper, Exclude points on distractors, other object and background.',
             'reference_seed_hashes':references,'saved_seed_hash':digest(seed),'readback_verified':True,
             'status':job['status'],'source_code_modified':False,'dataset_sam_generation_started':False}
    atomic_json(OUT/'receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('episode','sampled_frames','include_points','exclude_points','status')},ensure_ascii=False))

if __name__=='__main__':main()
