"""Check every sample/coordinate and freeze reviewed candidates for gated publishing."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,urllib.request
from labeling_storage import Dataset,atomic_json,digest
P=Path(__file__).resolve().parent
DATA=P.parents[1].parent/'data/lerobot/Task_000905_SH5_head_tactile_lerobot_v21'
ds=Dataset(DATA)
fixes=json.loads((P/'fixes.json').read_text())
records=[];negative_only=[]
for ep in range(87):
 seed=json.loads((P/f'ep{ep:03d}/seed.json').read_text())
 assert seed['episode']==ep and seed['schema_version']==2 and seed['camera']==ds.camera
 assert (seed['width'],seed['height'])==(1280,720)
 assert seed['instruction']==ds.instruction(ep,0)
 assert [(o['id'],o['name']) for o in seed['objects']]==[(1,'target_pad_package'),(2,'right_gripper')]
 expected=list(range(0,ds.episode(ep)['length'],20))
 for oi,obj in enumerate(seed['objects']):
  assert [p['frame'] for p in obj['prompts']]==expected
  assert any(1 in p['labels'] for p in obj['prompts'])
  for pr in obj['prompts']:
   assert len(pr['points'])==len(pr['labels']) and set(pr['labels'])<={0,1}
   assert all(0<=x<1280 and 0<=y<720 for x,y in pr['points'])
   pos=[xy for xy,l in zip(pr['points'],pr['labels']) if l==1]
   neg=[xy for xy,l in zip(pr['points'],pr['labels']) if l==0]
   assert not {tuple(xy) for xy in pos}&{tuple(xy) for xy in neg}
   assert len(pos)<=1 and len(neg)>=4
   if not pos:negative_only.append({'episode':ep,'frame':pr['frame'],'object':obj['name'],'reason':'out of frame'})
   f=fixes.get(str(ep),{}).get(str(pr['frame']),{})
   if str(oi) in f:assert pos==([f[str(oi)]] if f[str(oi)] is not None else []),(ep,pr['frame'],oi,'correction missing')
 for a,b in zip(seed['objects'][0]['prompts'],seed['objects'][1]['prompts']):
  pa={tuple(xy) for xy,l in zip(a['points'],a['labels']) if l==1};pb={tuple(xy) for xy,l in zip(b['points'],b['labels']) if l==1}
  assert not pa&pb
 records.append({'episode':ep,'source_frames':ds.episode(ep)['length'],'sampled_frames':len(expected),'seed_hash':digest(seed),'include_points':sum(sum(p['labels']) for o in seed['objects'] for p in o['prompts']),'exclude_points':sum(p['labels'].count(0) for o in seed['objects'] for p in o['prompts'])})
assert {(r['episode'],r['frame'],r['object']) for r in negative_only}=={(30,f,o) for f in (260,280,300) for o in ('target_pad_package','right_gripper')},negative_only
ref={}
for ep in range(58):
 with urllib.request.urlopen(f'http://127.0.0.1:8770/task000943_head/api/seed?episode={ep}',timeout=30) as r:ref[ep]=digest(json.load(r))
receipt943=json.loads((P.parent/'task943_points_058_086/receipt.json').read_text())
assert all(ref[int(ep)]==h for ep,h in receipt943['reference_seed_hashes'].items())
manifest={'complete':True,'finished_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'dataset':str(DATA),'camera':ds.camera,'frame_step':20,'episodes':records,'reference_task943_seed_hashes':ref,'total_sampled_frames':sum(r['sampled_frames'] for r in records),'total_include_points':sum(r['include_points'] for r in records),'total_exclude_points':sum(r['exclude_points'] for r in records),'negative_only_frames':negative_only,'source_code_modified':False,'app_published':False,'review':'All 87 episodes sampled at every 20 frames and inspected visually; target coordinates chosen per episode. Hand candidates and ambiguous target points checked with native-resolution crops; occlusion, regrasp, drop and offscreen points corrected. These are assisted point annotations, not mask approval. SAM output requires review.','label_semantics':'Target package and active hand, adapted from Task943; Task905 right-hand instruction uses right_gripper.','next_step':'publish_after_943.py waits for all Task943 generated artifacts, then saves via the existing API; run_queue.py queues Task905 from receipt.json.'}
atomic_json(P/'candidates_ready.json',manifest)
print(json.dumps({k:manifest[k] for k in ('complete','total_sampled_frames','total_include_points','total_exclude_points')}),flush=True)
