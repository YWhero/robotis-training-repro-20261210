"""Replace upload supervision while leaving the established trainer untouched."""
import argparse,json,os,shutil,subprocess,sys,time
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from common import HERO,CODE,write

def identity(pid):
 try:
  fields=Path(f'/proc/{pid}/stat').read_text().split()
  return None if fields[2]=='Z' else fields[21]
 except FileNotFoundError:return None

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--trainer-pid',type=int,required=True);a=p.parse_args();root=a.root.resolve();out=root/'training'
 assert root.is_relative_to(HERO)
 cmd=Path(f'/proc/{a.trainer_pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
 assert str(CODE/'train.py') in cmd and str(out) in cmd
 birth=identity(a.trainer_pid)
 env=os.environ.copy();env.update(HF_HUB_OFFLINE='0',HF_HUB_DISABLE_XET='1',HF_XET_CHUNK_CACHE_SIZE_BYTES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 with (root/'publication_v2.log').open('ab',buffering=0) as log:
  def start():return subprocess.Popen([sys.executable,'-u','-B',str(CODE/'publish_v2.py'),'--output',str(out)],cwd=HERO,env=env,stdout=log,stderr=subprocess.STDOUT)
  uploader=start()
  write(root/'status.json',{'phase':'training','trainer_pid':a.trainer_pid,'uploader_pid':uploader.pid,'supervisor_pid':os.getpid(),'micro_batch':32,'effective_batch':32,'steps':150000,'uploader_version':2})
  while identity(a.trainer_pid)==birth:
   if uploader.poll() is not None and not (out/'publication_complete.json').exists():uploader=start()
   time.sleep(30)
  if not (out/'training_complete.json').exists():
   write(root/'status.json',{'phase':'training_failed','publication':'Complete checkpoints retained; uploader remains available'})
   raise RuntimeError('Trainer exited before completion; inspect training.log')
  write(root/'training_exit.json',{'completion_file_verified':True,'kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat()})
  write(root/'status.json',{'phase':'training_complete_waiting_for_publication'})
  while not (out/'publication_complete.json').is_file():
   if uploader.poll() is not None:uploader=start()
   time.sleep(30)
  temp=root/'tmp'
  if temp.is_dir() and not temp.is_symlink():shutil.rmtree(temp)
  write(root/'status.json',{'phase':'complete','steps':150000,'checkpoint_hashes_verified':True,'public':True,'repo':json.loads((out/'publication_complete.json').read_text())['repo']})
  print('TRAINING_AND_PUBLICATION_COMPLETE',flush=True)
if __name__=='__main__':main()
