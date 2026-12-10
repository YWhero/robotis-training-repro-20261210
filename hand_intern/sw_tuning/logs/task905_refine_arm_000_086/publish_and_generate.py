"""Reviewed seed publication and serial SAM requests through the unchanged dashboard API."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,time,urllib.request,traceback
from labeling_storage import Dataset,digest,atomic_json
P=Path(__file__).resolve().parent;BASE='http://127.0.0.1:8770/task000905_head'
def now():return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
def get(path):
 with urllib.request.urlopen(BASE+path,timeout=60) as r:return json.load(r)
def post(path,value,token):
 req=urllib.request.Request(BASE+path,data=json.dumps(value).encode(),method='POST',headers={'Content-Type':'application/json','X-Label-Token':token})
 with urllib.request.urlopen(req,timeout=120) as r:return json.load(r)
def main():
 assert not (P/'publication.json').exists(),'Already launched; inspect existing receipt instead of duplicating jobs'
 state=get('/api/state');assert Path(state['dataset']).name=='Task_000905_SH5_head_tactile_lerobot_v21'
 assert state['camera']=='observation.images.rgb.cam_left_head'
 server=get('/api/server');assert server['sam_checkpoint_ready'] and server['render_review_video'] is False
 ds=Dataset(state['dataset'],camera=state['camera']);rows={x['episode']:x for x in state['episodes']}
 seeds={ep:json.loads((P/f'final_{ep:03d}.json').read_text()) for ep in range(87)}
 human=json.loads((P/'human_changes.json').read_text());review=json.loads((P/'review_flags.json').read_text())
 assert review['review_complete'] and review['corrected_pages_reviewed']==list(range(5)) and review['reviewed_episodes']==list(range(87))
 for h in human:
  actual=next(pr for o in seeds[h['episode']]['objects'] if o['id']==h['id'] for pr in o['prompts'] if pr['frame']==h['frame'])
  assert actual==h['prompt'],h
 for ep,seed in seeds.items():
  assert get(f'/api/seed?episode={ep}')==json.loads((P/f'before_{ep:03d}.json').read_text()),f'Concurrent edit e{ep}'
  assert get(f'/api/job?episode={ep}')['status'] in ('seed_selected','awaiting_review')
  ds.validate_seed(seed)
  assert [(o['id'],o['name']) for o in seed['objects']]==[(1,'target_pad_package'),(2,'right_gripper')]
  for o in seed['objects']:assert sorted(p['frame'] for p in o['prompts'])==list(range(0,rows[ep]['length'],20))
 frames=sum(len(s['objects'][0]['prompts']) for s in seeds.values());assert frames==1652
 receipt={'started_kst':now(),'dataset':state['dataset'],'camera':state['camera'],'source_code_modified':False,'frame_step':20,
 'review_complete':True,'reviewed_sample_frames':frames,'reviewed_montage_pages':len(review['reviewed_episodes']),
 'review_method':'All 1652 sampled-frame overlays visually reviewed; 117 hand and 84 target frames enlarged; 145 false hand candidates removed; 31 target and 4 hand relocations rechecked.',
 'human_reference_episodes':[0,5,10,30,35],'human_prompts_preserved_exactly':len(human),'human_reference_frames':len({(h['episode'],h['frame']) for h in human}),
 'label_semantics':{'right_gripper':'visible right hand/gripper, wrist and arm','target_pad_package':'manipulated package including visible wrapper flaps; adjacent packages excluded'},
 'saved':[],'queued':[],'all_points_saved':False,'all_jobs_queued':False,'automatic_approval':False}
 atomic_json(P/'publication.json',receipt)
 token=server['token']
 for ep,seed in seeds.items():
  assert get(f'/api/seed?episode={ep}')==json.loads((P/f'before_{ep:03d}.json').read_text()),f'Concurrent edit e{ep}'
  result=post('/api/seed',seed,token);assert result['status']=='seed_selected'
  assert get(f'/api/seed?episode={ep}')==seed
  receipt['saved'].append({'episode':ep,'seed_hash':digest(seed),'sampled_frames':len(seed['objects'][0]['prompts']),'source_frames':rows[ep]['length'],'readback_verified':True})
  atomic_json(P/'publication.json',receipt);print('saved',ep,flush=True)
 receipt['all_points_saved']=True;receipt['points_saved_kst']=now();atomic_json(P/'publication.json',receipt)
 for ep,seed in seeds.items():
  assert get(f'/api/seed?episode={ep}')==seed,f'Concurrent edit before SAM e{ep}'
  result=post('/api/complete',{'episode':ep},token)
  assert result['seed_hash']==digest(seed) and result['status']=='running'
  assert result['runtime']['render_review_video'] is False and result.get('resident_socket')
  receipt['queued'].append({'episode':ep,'job_id':result['job_id'],'directory':result['directory'],'seed_hash':result['seed_hash'],'resident_socket':result['resident_socket'],'frames':result['frames']})
  atomic_json(P/'publication.json',receipt);print('queued',ep,result['job_id'],flush=True)
 receipt['all_jobs_queued']=True;receipt['queued_kst']=now();atomic_json(P/'publication.json',receipt)
 last=None
 while True:
  checks=[]
  for job in receipt['queued']:
   directory=Path(job['directory']);progress=json.loads((directory/'progress.json').read_text());status=progress.get('status')
   row={'episode':job['episode'],'job_id':job['job_id'],'status':status,'completed':progress.get('completed',0),'total':progress.get('total',job['frames']),'stage':progress.get('stage'),'label':progress.get('label'),'warning':progress.get('warning'),'error':progress.get('error')}
   if status=='awaiting_review':
    assert json.loads((directory/'job.json').read_text())['seed_hash']==job['seed_hash']
    row['artifacts_present']=all((directory/f).is_file() and (directory/f).stat().st_size>0 for f in ['object_masks.npz','masks.npz','annotations.json','seed_validation.json'])
   checks.append(row)
  counts={s:sum((x.get('stage') or x['status'])==s for x in checks) for s in sorted({x.get('stage') or x['status'] for x in checks})}
  summary={'updated_kst':now(),'counts':counts,'episodes':checks,'all_generated':all(x['status']=='awaiting_review' and x.get('artifacts_present') for x in checks),'automatic_approval':False}
  atomic_json(P/'generation_status.json',summary)
  if counts!=last:print(now(),counts,flush=True);last=counts
  if all(x['status'] in ('awaiting_review','failed') for x in checks):break
  time.sleep(20)
 print('GENERATION FINISHED',summary['all_generated'],flush=True)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  atomic_json(P/'run_error.json',{'at_kst':now(),'error':repr(exc),'traceback':traceback.format_exc()});raise
