"""Save visually reviewed Task943 prompts through the unmodified labeling API."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, urllib.request

OUT=Path(__file__).resolve().parent
BASE='http://127.0.0.1:8770/task000943_head'

def get(path):
    with urllib.request.urlopen(BASE+path,timeout=30) as r:return json.load(r)

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    reference=json.loads((OUT/'episode0_before_save.json').read_text())
    assert get('/api/seed?episode=0')==reference,'Reference episode changed during review'
    token=get('/api/server')['token']
    episodes={e['episode']:e for e in get('/api/state')['episodes']}
    candidates=[]
    for ep in range(1,29):
        seed=json.loads((OUT/f'ep{ep:03d}/seed.json').read_text())
        expected=list(range(0,episodes[ep]['length'],20))
        assert seed['episode']==ep
        assert [o['name'] for o in seed['objects']]==['target_pad_package','left_gripper']
        for obj in seed['objects']:
            assert [p['frame'] for p in obj['prompts']]==expected
            for p in obj['prompts']:
                assert 1 in p['labels'] and 0 in p['labels']
                assert len(p['points'])==len(p['labels'])
                assert all(0<=x<1280 and 0<=y<720 for x,y in p['points'])
        current=get(f'/api/seed?episode={ep}')
        assert not current.get('objects') or current==seed,f'Preserve existing user annotations: episode {ep}'
        candidates.append((ep,seed))
    records=[]
    for ep,seed in candidates:
        current=get(f'/api/seed?episode={ep}')
        assert not current.get('objects') or current==seed,f'Concurrent user edits: episode {ep}'
        state=get(f'/api/job?episode={ep}')
        assert state['status'] in ('unlabelled','seed_selected'),state
        if current!=seed:
            req=urllib.request.Request(BASE+'/api/seed',data=json.dumps(seed).encode(),method='POST',headers={'Content-Type':'application/json','X-Label-Token':token})
            with urllib.request.urlopen(req,timeout=60) as response:state=json.load(response)
        assert state['status']=='seed_selected',state
        assert get(f'/api/seed?episode={ep}')==seed
        records.append({'episode':ep,'sampled_frames':len(seed['objects'][0]['prompts']),
                        'include_points':sum(sum(p['labels']) for o in seed['objects'] for p in o['prompts']),
                        'exclude_points':sum(p['labels'].count(0) for o in seed['objects'] for p in o['prompts']),
                        'seed_sha256_canonical_json':fingerprint(seed),'status':state['status']})
        print('saved',ep,flush=True)
    assert get('/api/seed?episode=0')==reference
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(),'dataset':get('/api/state')['dataset'],
             'camera':reference['camera'],'reference_episode':0,'reference_seed_sha256_canonical_json':fingerprint(reference),
             'frame_step':20,'review':'All sampled frames inspected in contact sheets; temporary SAM tracking proposals corrected with visual point overrides.',
             'temporary_masks_are_final':False,'dataset_sam_generation_started':False,'source_code_modified':False,
             'episodes':records,'total_sampled_frames':sum(r['sampled_frames'] for r in records),
             'total_include_points':sum(r['include_points'] for r in records),'total_exclude_points':sum(r['exclude_points'] for r in records)}
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps({k:v for k,v in receipt.items() if k.startswith('total_')}),flush=True)

if __name__=='__main__':main()
