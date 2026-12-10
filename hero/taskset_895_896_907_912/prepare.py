"""Compose one whole-task, three-camera v2.1 input; statistics from train only."""
import hashlib,json,os,shutil,tempfile
from pathlib import Path
import yaml
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from torchcodec.decoders import VideoDecoder
import modality
from common import HERO,CODE,DATA,write
ROOT=HERO/'data/taskset_895_896_907_912'
TASKS=('895','896','907','912')
CAMERAS=('cam_left_head','cam_left_wrist','cam_right_wrist')
TEXT='Pick up a paper towel roll from the basket using the right gripper, then retreat while holding the roll.'
HORIZON=24

def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()

def main():
 if DATA.exists():raise FileExistsError(DATA)
 audit=json.loads((CODE/'raw_audit.json').read_text())
 if audit['errors']:raise ValueError('Raw audit failed')
 raw={(r['source_task'],r['source_episode']):r for r in audit['episodes']}
 records=[];duplicates=[];seen_num={};seen_vid={};infos={}
 left_min=np.full(8,np.inf);left_max=np.full(8,-np.inf);left_intra=np.zeros(8)
 left_act_min=np.full(8,np.inf);left_act_max=np.full(8,-np.inf)
 for task in TASKS:
  root=ROOT/'converted'/task;info=json.loads((root/'meta/info.json').read_text());infos[task]=info
  assert (info['codebase_version'],info['fps'],info['robot_type'])==('v2.1',15,'ffw_sg2_rev1')
  for key in ('action','observation.state'):
   assert info['features'][key]['names'][8:16]==[f'arm_r_joint{i}' for i in range(1,8)]+['gripper_r_joint1']
   assert info['features'][key]==infos[TASKS[0]]['features'][key]
  source_paths=[Path(x) for x in json.loads((CODE/f'{task}_source_map.json').read_text())]
  episodes=rows(root/'meta/episodes.jsonl');assert len(episodes)==len(source_paths)==info['total_episodes']
  for ep in episodes:
   idx=ep['episode_index'];original=int(source_paths[idx].name);r=raw[(task,original)]
   camera_meta=yaml.safe_load((source_paths[idx]/'camera_info/camera_metadata.yaml').read_text())['cameras']
   for camera in CAMERAS:
    assert camera_meta[camera]['rotation_applied_at']=='record' and camera_meta[camera]['rotation_deg']==(0 if camera=='cam_left_head' else 270)
   assert r['robot_type']=='ffw_sg2_rev1'
   if r['subtasks']!=[TEXT] or r['task_instruction']!=TEXT:raise ValueError('Expected a single full-task instruction')
   if any(r['views'][c][0]['max_frame_gap_s']>.2 for c in CAMERAS):raise ValueError('Raw camera gap exceeds 0.2 seconds')
   file=root/info['data_path'].format(episode_chunk=idx//info['chunks_size'],episode_index=idx)
   tab=pq.read_table(file);n=len(tab)
   a=np.asarray(tab['action'].to_pylist(),dtype=np.float32);s=np.asarray(tab['observation.state'].to_pylist(),dtype=np.float32)
   t=np.asarray(tab['timestamp'],dtype=np.float64)
   assert n==ep['length'] and n>=HORIZON and a.shape==s.shape==(n,22)
   assert all(np.isfinite(x).all() for x in (a,s,t)) and np.allclose(np.diff(t),1/15,atol=2e-5)
   left_min=np.minimum(left_min,s[:,:8].min(0));left_max=np.maximum(left_max,s[:,:8].max(0));left_intra=np.maximum(left_intra,np.ptp(s[:,:8],axis=0))
   left_act_min=np.minimum(left_act_min,a[:,:8].min(0));left_act_max=np.maximum(left_act_max,a[:,:8].max(0))
   numeric=hashlib.sha256(a.tobytes()+s.tobytes()).hexdigest();videos={}
   for c in CAMERAS:
    p=root/info['video_path'].format(episode_chunk=idx//info['chunks_size'],episode_index=idx,video_key='observation.images.rgb.'+c)
    d=VideoDecoder(str(p),device='cpu',dimension_order='NHWC',num_ffmpeg_threads=1)
    assert len(d)==n and abs(d.metadata.average_fps-15)<1e-4
    videos[c]={'path':str(p),'sha256':sha256(p)};del d
   vh=hashlib.sha256(''.join(videos[c]['sha256'] for c in CAMERAS).encode()).hexdigest()
   prior=seen_num.get(numeric,seen_vid.get(vh))
   identity={'task':task,'source_episode':original}
   if prior is not None:duplicates.append(identity|{'same_as':prior});continue
   seen_num[numeric]=seen_vid[vh]=identity
   records.append(identity|{'source_index':idx,'length':n,'parquet':str(file),'videos':videos,'numeric_sha256':numeric,'videos_sha256':vh,'safe_starts':[[0,n-HORIZON+1]],'former_subtask_boundaries':[]})
  print('SOURCE_VALIDATED',task,len(episodes),flush=True)
 if max(left_max[:7]-left_min[:7])>.001 or max(left_intra[:7])>.001:
  raise ValueError(f'Left arm varies; review state exclusion: {(left_max-left_min).tolist()}')
 left={'state_min':left_min.tolist(),'state_max':left_max.tolist(),'state_range':(left_max-left_min).tolist(),'max_within_episode_state_range':left_intra.tolist(),'action_range':(left_act_max-left_act_min).tolist(),'decision':'Exclude fixed left arm+gripper from model state and action; controller must hold the documented pose.'}
 write(CODE/'left_arm_analysis.json',left)
 selected={'train':[],'validation':[]};rng=np.random.default_rng(42)
 for task in TASKS:
  group=[r for r in records if r['task']==task];assert len(group)>2
  held=set(rng.permutation(len(group))[:max(1,round(.1*len(group)))].tolist())
  for i,r in enumerate(group):selected['validation' if i in held else 'train'].append(r)
 receipt={'sources':[int(t) for t in TASKS],'action_fps':15,'action_chunk':24,'state_dim':8,'action_dim':8,'ordered_cameras':list(CAMERAS),'unified_task_instruction':TEXT,'language':'one instruction per whole recording, no subtask conditioning','split_unit':'whole original MCAP recording, source-stratified, duplicate removal before split','seed':42,'normalization':'train partition only','duplicate_recordings':duplicates,'left_arm_analysis':left,'left_arm_joint_range':left['state_range'],'unsafe_gap_threshold_seconds':.2,'safe_start_rule':'24 targets wholly within one complete original episode; no padding','source_archives':[json.loads((CODE/f'{t}_extraction_receipt.json').read_text()) for t in TASKS],'splits':{}}
 with tempfile.TemporaryDirectory(prefix='.prepared-',dir=ROOT) as td:
  stage=Path(td)/'prepared';base=infos[TASKS[0]]
  mapping=json.loads((HERO/'groot_workspace/modality_3cam_right_arm_only.json').read_text());mapping['state']={'arm_right':mapping['state']['arm_right']}
  for split,group in selected.items():
   root=stage/split;meta=root/'meta';meta.mkdir(parents=True);info=dict(base);info['chunks_size']=1000
   info['features']={k:v for k,v in base['features'].items() if not k.startswith('observation.images.rgb.') or k.rsplit('.',1)[-1] in CAMERAS}
   out=[];maps=[];safe={};offset=0
   for new,r in enumerate(group):
    tab=pq.read_table(r['parquet']);n=len(tab)
    for key,values in [('index',np.arange(offset,offset+n)),('episode_index',np.full(n,new)),('task_index',np.zeros(n,dtype=np.int64)),('subtask_index',np.zeros(n,dtype=np.int64))]:
     tab=tab.set_column(tab.schema.get_field_index(key),key,pa.array(values,type=pa.int64()))
    file=root/info['data_path'].format(episode_chunk=0,episode_index=new);file.parent.mkdir(parents=True,exist_ok=True);pq.write_table(tab,file)
    for c,v in r['videos'].items():
     p=root/info['video_path'].format(episode_chunk=0,episode_index=new,video_key='observation.images.rgb.'+c);p.parent.mkdir(parents=True,exist_ok=True);os.link(v['path'],p)
    out.append({'episode_index':new,'tasks':[TEXT],'length':n,'source_task':r['task'],'source_episode_index':r['source_episode'],'sub_tasks':[{'start':0,'end':n,'text':TEXT,'subtask_index':0}]})
    maps.append({k:v for k,v in r.items() if k not in ('parquet','videos','safe_starts')}|{'episode_index':new,'parquet_sha256':sha256(file),'video_sha256':{c:v['sha256'] for c,v in r['videos'].items()}})
    safe[str(new)]=r['safe_starts'];offset+=n
   info.update(total_episodes=len(group),total_frames=offset,total_tasks=1,total_videos=len(group)*3,total_chunks=1,splits={'train':f'0:{len(group)}'})
   write(meta/'info.json',info);write(meta/'modality.json',mapping)
   (meta/'episodes.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in out));(meta/'tasks.jsonl').write_text(json.dumps({'task_index':0,'task':TEXT})+'\n')
   pq.write_table(pa.table({'subtask_index':pa.array([0],type=pa.int64()),'subtask':pa.array([TEXT])}),meta/'subtasks.parquet')
   receipt['splits'][split]={'episodes':len(group),'frames':offset,'episode_map':maps,'source_counts':{t:sum(r['task']==t for r in group) for t in TASKS},'safe_starts':safe,'safe_windows':sum(b-a for ranges in safe.values() for a,b in ranges)}
  from gr00t.data.embodiment_tags import EmbodimentTag
  from gr00t.data.stats import generate_stats,generate_rel_stats
  generate_stats(stage/'train');generate_rel_stats(stage/'train',EmbodimentTag.NEW_EMBODIMENT)
  for name in ('stats.json','relative_stats.json'):shutil.copy2(stage/'train/meta'/name,stage/'validation/meta'/name)
  write(stage/'receipt.json',receipt);stage.rename(DATA)
 print('PREPARED',json.dumps({k:{a:b for a,b in v.items() if a not in ('episode_map','safe_starts')} for k,v in receipt['splits'].items()}),flush=True)
if __name__=='__main__':main()
