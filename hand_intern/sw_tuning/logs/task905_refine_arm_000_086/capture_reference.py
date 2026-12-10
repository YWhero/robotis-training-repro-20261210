from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,urllib.request,hashlib
from labeling_storage import atomic_json,digest
P=Path(__file__).resolve().parent;OLD=P.parent/'task905_points_000_086';B='http://127.0.0.1:8770/task000905_head'
def get(s):
 with urllib.request.urlopen(B+s,timeout=60) as r:return json.load(r)
assert not (P/'captured.json').exists()
st=get('/api/state');atomic_json(P/'state_before.json',st);changes=[];hashes={}
for row in st['episodes']:
 ep=row['episode'];s=get(f'/api/seed?episode={ep}');assert s['episode']==ep
 atomic_json(P/f'before_{ep:03d}.json',s);hashes[ep]=digest(s)
 old=json.loads((OLD/f'ep{ep:03d}/seed.json').read_text())
 for o in s['objects']:
  prev={p['frame']:p for oo in old['objects'] if oo['id']==o['id'] for p in oo['prompts']}
  for p in o['prompts']:
   if p!=prev.get(p['frame']):changes.append({'episode':ep,'id':o['id'],'frame':p['frame'],'prompt':p})
atomic_json(P/'human_changes.json',changes);atomic_json(P/'captured.json',{'kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'seed_hashes':hashes})
print('dataset',st['dataset'],'camera',st['camera'],'episodes',len(st['episodes']))
print('changed prompts',len(changes),'frames',len({(r['episode'],r['frame']) for r in changes}),'episodes',sorted({r['episode'] for r in changes}))
for ep in sorted({r['episode'] for r in changes}):print(ep,[(r['id'],r['frame'],sum(r['prompt']['labels']),r['prompt']['labels'].count(0)) for r in changes if r['episode']==ep])
