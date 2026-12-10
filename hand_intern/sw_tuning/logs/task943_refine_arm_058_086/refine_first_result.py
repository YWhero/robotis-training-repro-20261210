from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,copy
from publish_and_generate import get,post
from labeling_storage import atomic_json,digest
P=Path(__file__).resolve().parent;r=json.loads((P/'publication.json').read_text());oldjob=r['queued'][0];assert oldjob['episode']==58
assert get('/api/job?episode=58')['status']=='awaiting_review'
s=json.loads((P/'final_058.json').read_text());assert get('/api/seed?episode=58')==s
atomic_json(P/'final_058_first_pass.json',s);s=copy.deepcopy(s)
hand=next(o for o in s['objects'] if o['id']==2);pr={p['frame']:p for p in hand['prompts']};ops=[]
for f,xy in [(220,[20,700]),(240,[20,690]),(240,[80,704])]:
 pr[f]['points'].append(xy);pr[f]['labels'].append(1);ops.append({'frame':f,'add_include':xy,'reason':'Visible forearm cylinder at bottom border; valid initial point was not covered by first SAM result'})
p=pr[300];assert p['points'][1]==[440,450] and p['labels'][1]==1;p['points'][1]=[475,450];ops.append({'frame':300,'move_include_from':[440,450],'move_include_to':[475,450],'reason':'Move from thumb boundary to thumb interior'})
p=pr[440];assert p['points'][1]==[140,362] and p['labels'][1]==1;p['labels'][1]=0;ops.append({'frame':440,'include_to_exclude':[140,362],'reason':'Native crop confirms adjacent background package, not left hand'})
# The target has this hand landmark as a negative; update it along with the hand point.
t=next(o for o in s['objects'] if o['id']==1)
for p in t['prompts']:
 if p['frame']==300:
  for j,(xy,l) in enumerate(zip(p['points'],p['labels'])):
   if xy==[440,450] and l==0:p['points'][j]=[475,450]
atomic_json(P/'first_sam_followup_corrections.json',ops);atomic_json(P/'final_058.json',s)
token=get('/api/server')['token'];post('/api/seed',s,token);assert get('/api/seed?episode=58')==s
j=post('/api/complete',{'episode':58},token);assert j['seed_hash']==digest(s)
r.setdefault('superseded_jobs',[]).append(oldjob);r['queued'][0]={'episode':58,'job_id':j['job_id'],'directory':j['directory'],'seed_hash':j['seed_hash'],'resident_socket':j['resident_socket'],'frames':j['frames']}
r['saved'][0]['seed_hash']=digest(s);r['first_sam_followup_kst']=datetime.now(ZoneInfo('Asia/Seoul')).isoformat();r['first_result_review']='Expanded wrist/arm coverage confirmed. One old background hand point corrected and thumb/border forearm prompts refined; episode58 requeued after other episodes.'
atomic_json(P/'publication.json',r);print('episode58 refinement queued',j['job_id'])
