"""Prepare video-only renderer input; not a training LeRobot conversion."""
from pathlib import Path
import json,urllib.request,hashlib,subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'data/refilling_inference_20261113_attention_head';OUT.mkdir(parents=True,exist_ok=True)
repo='RobotisSW/refilling_bottles_inference_20261113_180354_MCAP'
with urllib.request.urlopen('https://huggingface.co/api/datasets/'+repo) as r:revision=json.load(r)['sha']
base=f'https://huggingface.co/datasets/{repo}/resolve/{revision}/'
sessions=['20261113_090354','20261113_090442','20261113_090535'];rows=[];sources=[]
def download(remote,path):
 path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():
  temp=path.with_suffix(path.suffix+'.part');urllib.request.urlretrieve(base+remote,temp);temp.rename(path)
 return path
for i,session in enumerate(sessions):
 prefix=f'Task_{session}_inference_MCAP/0/'
 meta=download(prefix+'episode_info.json',OUT/f'source_metadata/{session}/episode_info.json');info=json.loads(meta.read_text())
 video=download(prefix+'videos/0_0/cam_left_head.mp4',OUT/f'videos/recording_{i}.mp4')
 for tail in ['videos/0_0/cam_left_head_timestamps.parquet','videos/0_0/cam_left_head_recorder_stats.json','inference_model/processor_config.json','inference_model/config.json']:
  download(prefix+tail,OUT/f'source_metadata/{session}/{Path(tail).name}')
 probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,nb_read_frames,avg_frame_rate,duration','-of','json',str(video)]))['streams'][0]
 n=int(probe['nb_read_frames']);instruction=info['task_instruction'];rows.append({'episode_index':i,'length':n,'tasks':[instruction],'source_session':session})
 sources.append({'episode_index':i,'source_session':session,'source_episode_index':0,'source_video':prefix+'videos/0_0/cam_left_head.mp4','instruction':instruction,'probe':probe,'sha256':hashlib.sha256(video.read_bytes()).hexdigest(),'recorded_checkpoint':info['inference_provenance']['checkpoint_path']})
 print(i,session,n,instruction,flush=True)
(OUT/'meta').mkdir(exist_ok=True)
(OUT/'meta/info.json').write_text(json.dumps({'video_path':'videos/recording_{episode_index}.mp4','total_episodes':3,'total_frames':sum(x['length'] for x in rows),'purpose':'video-only attention visualization; not a training dataset'},indent=2))
(OUT/'meta/episodes.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
(OUT/'source_receipt.json').write_text(json.dumps({'repository':repo,'revision':revision,'prepared_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'camera':'cam_left_head','source_code_modified':False,'recordings':sources},indent=2))
from labeling_storage import Dataset
ds=Dataset(OUT)
for r in rows:
 for f in [0,r['length']//2,r['length']-1]:
  assert ds.instruction(r['episode_index'],f)==r['tasks'][0];assert ds.frame(r['episode_index'],f).size>0
print('All videos fully counted/decoded; Dataset instruction and start/middle/end frame checks passed.',flush=True)
