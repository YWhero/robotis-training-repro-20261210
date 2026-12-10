"""Read-only monitor of the latest requested job revision per episode."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,time
from labeling_storage import atomic_json
P=Path(__file__).resolve().parent;last=None
while True:
 r=json.loads((P/'publication.json').read_text());checks=[]
 for j in r['queued']:
  d=Path(j['directory']);p=json.loads((d/'progress.json').read_text());x={'episode':j['episode'],'job_id':j['job_id'],**p}
  if p['status']=='awaiting_review':
   assert json.loads((d/'job.json').read_text())['seed_hash']==j['seed_hash']
   x['artifacts_present']=all((d/f).is_file() and (d/f).stat().st_size>0 for f in ['object_masks.npz','masks.npz','annotations.json','seed_validation.json'])
  checks.append(x)
 counts={s:sum(x.get('stage',x['status'])==s for x in checks) for s in sorted({x.get('stage',x['status']) for x in checks})}
 result={'updated_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'counts':counts,'episodes':checks,'all_generated':all(x['status']=='awaiting_review' and x.get('artifacts_present') for x in checks),'automatic_approval':False}
 atomic_json(P/'generation_status.json',result)
 if counts!=last:print(result['updated_kst'],counts,flush=True);last=counts
 if all(x['status'] in ('awaiting_review','failed') for x in checks):break
 time.sleep(20)
print('GENERATION FINISHED',result['all_generated'],flush=True)
