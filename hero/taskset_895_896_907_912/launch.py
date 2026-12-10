"""Detached training supervisor: account gate, bounded run, reliable upload retries."""
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from common import HERO,CODE,DATA,credentials,write
from resources import read
from checkpoint import STEPS
from publish import REPO

def main():
 stamp=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d_%H-%M-%S')
 pointer=CODE/'current_run.json'
 if pointer.exists():root=Path(json.loads(pointer.read_text())['root'])
 else:
  root=HERO/'groot_workspace/checkpoints/taskset_895_896_907_912'/f'{stamp}_fulltask_right8_150k'
  root.mkdir(parents=True);write(pointer,{'root':str(root),'repo':REPO,'tmux_socket':str(HERO/'.tmux/pick_895_912.sock'),'session':'hero_pick_895_912'})
 out=root/'training'
 write(root/'plan.json',{'sources':[895,896,907,912],'steps':150000,'save_and_upload_steps':list(STEPS),'repo':REPO,'public':True,'cameras':['cam_left_head','cam_left_wrist','cam_right_wrist'],'action_fps':15,'chunk':24,'action_dim':8,'state_dim':8,'fixed_left_arm_excluded':True,'head_lift_base_excluded':True,'subtask_conditioning':False,'wandb_email':'heroywkim@hanyang.ac.kr'})
 write(root/'status.json',{'phase':'waiting_for_data_and_preflight'})
 while not (CODE/'preflight/verified.json').is_file():time.sleep(15)
 chosen=json.loads((CODE/'preflight/benchmark/chosen_batch.json').read_text());micro=chosen['micro_batch']
 # Clear only this run's tested disposable payloads; retain their receipts/logs.
 if not (root/'preflight_cleanup.json').exists():
  removed=[]
  for step in (2,3):
   p=CODE/f'preflight/smoke/checkpoint-{step}'
   if p.is_dir() and not p.is_symlink():shutil.rmtree(p);removed.append(str(p))
  for task in ('895','896','907','912'):
   p=CODE/f'{task}_dataset.zip';r=json.loads((CODE/f'{task}_extraction_receipt.json').read_text())
   if p.exists() and p.stat().st_size==r['archive_bytes'] and (HERO/f'data/taskset_895_896_907_912/raw/{task}').is_dir():p.unlink();removed.append(str(p))
  write(root/'preflight_cleanup.json',{'removed':removed,'retained':'verified raw sources, final prepared dataset, logs, source hashes and save/resume/inference test receipts'})
 while True:
  try:
   credentials();break
  except Exception as error:
   write(root/'status.json',{'phase':'waiting_for_requested_wandb_login','email':'heroywkim@hanyang.ac.kr','message':str(error),'preflight':'passed','micro_batch':micro,'effective_batch':32})
   print('WAITING_FOR_REQUESTED_WANDB_LOGIN',str(error),flush=True);time.sleep(30)
 resource=read()
 if resource['gpu_free_gib']<65 or any(b['limit_gib']-b['committed_gib']<45 for b in resource['cgroups']):raise RuntimeError('Resources changed; inspect before starting training')
 if resource['disk_free_gib']<90:raise RuntimeError('Need 90GiB free for checkpoint reserve')
 write(root/'resources_at_launch.json',resource)
 env=os.environ.copy();env.update(WANDB_MODE='online',HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_XET='1',HF_XET_CHUNK_CACHE_SIZE_BYTES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',WANDB_DIR=str(root/'wandb'),TMPDIR=str(root/'tmp'))
 for name in ('WANDB_DIR','TMPDIR'):Path(env[name]).mkdir(exist_ok=True)
 env['TMP']=env['TEMP']=env['TMPDIR'];env.pop('WANDB_RUN_ID',None)
 train=[sys.executable,'-u','-B',str(CODE/'train.py'),'--output',str(out),'--micro-batch',str(micro),'--effective-batch','32','--max-steps','150000','--save-steps','30000','--workers','0']
 write(root/'launch_command.json',{'argv':train,'micro_batch':micro,'effective_batch':32,'accumulation':32//micro,'benchmark_receipt':str(CODE/'preflight/benchmark/chosen_batch.json'),'preflight_receipt':str(CODE/'preflight/verified.json')})
 with (root/'training.log').open('ab',buffering=0) as log, (root/'publication.log').open('ab',buffering=0) as publog:
  uploader=subprocess.Popen([sys.executable,'-u','-B',str(CODE/'publish.py'),'--output',str(out)],env=env,cwd=HERO,stdout=publog,stderr=subprocess.STDOUT)
  trainer=subprocess.Popen(train,env=env,cwd=HERO,stdout=log,stderr=subprocess.STDOUT)
  write(root/'status.json',{'phase':'training','trainer_pid':trainer.pid,'uploader_pid':uploader.pid,'micro_batch':micro,'effective_batch':32,'steps':150000})
  print('TRAINING_STARTED',trainer.pid,str(root),flush=True)
  code=trainer.wait();write(root/'training_exit.json',{'exit_code':code,'kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat()})
  if code:
   write(root/'status.json',{'phase':'training_failed','exit_code':code,'publication':'uploader remains active to finish existing complete checkpoints'})
   raise RuntimeError(f'Training exited {code}; complete checkpoints and all logs retained')
  write(root/'status.json',{'phase':'training_complete_waiting_for_publication'})
  while uploader.poll() is None:time.sleep(30)
  if uploader.returncode or not (out/'publication_complete.json').is_file():raise RuntimeError('Publication failed; all checkpoints retained')
  temp=root/'tmp'
  if temp.is_dir() and not temp.is_symlink():shutil.rmtree(temp)
  write(root/'status.json',{'phase':'complete','steps':150000,'repo':REPO,'public':True,'checkpoint_hashes_verified':True})
  print('TRAINING_AND_PUBLICATION_COMPLETE',REPO,flush=True)
if __name__=='__main__':main()
