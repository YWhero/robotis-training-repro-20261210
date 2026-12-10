"""Choose measured throughput within VRAM and cgroup memory margins."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
from common import HERO,CODE,DATA,write
from resources import read

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve()
 assert root.is_relative_to(HERO)
 root.mkdir(exist_ok=True,parents=True);results=[]
 for micro in (4,8,16,32):
  resource=read()
  if resource['gpu_free_gib']<65:raise RuntimeError('MIG no longer has 65GiB free')
  if any(b['limit_gib']-b['committed_gib']<45 for b in resource['cgroups']):raise RuntimeError('Insufficient cgroup working memory headroom')
  if results:
   previous=results[-1]
   # Doubling activation memory: conservative estimate from a 16-GiB fixed floor.
   predicted=16+2*max(0,previous['peak_reserved_gib']-16)
   if predicted>72:break
  out=root/f'batch_{micro}'
  cmd=[sys.executable,'-u','-B',str(CODE/'train.py'),'--output',str(out),'--micro-batch',str(micro),'--effective-batch','32','--benchmark','--smoke-steps','8','--workers','0']
  code=0
  if not (out/'benchmark_complete.json').exists():
   with (root/f'batch_{micro}.log').open('w') as log:
    code=subprocess.run(cmd,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT).returncode
  if code:
   text=(root/f'batch_{micro}.log').read_text(errors='replace')
   if 'CUDA out of memory' in text:
    write(root/f'batch_{micro}_oom.json',{'micro_batch':micro,'exit_code':code});break
   raise RuntimeError(f'Benchmark batch {micro} failed; inspect its log')
  result=json.loads((out/'throughput.json').read_text());result['resource_before']=resource;results.append(result)
  write(root/'results.json',results)
  for disposable in out.glob('checkpoint-*'):
   if disposable.is_dir() and not disposable.is_symlink():shutil.rmtree(disposable)
  print('BATCH_BENCHMARK',json.dumps(result),flush=True)
  if result['peak_reserved_gib']>70:break
 eligible=[r for r in results if r['peak_reserved_gib']<73]
 if not eligible:raise RuntimeError('No measured batch preserves GPU headroom')
 fastest=max(eligible,key=lambda x:x['samples_per_second'])
 # Prefer more headroom if it costs no more than 5% measured throughput.
 chosen=min((r for r in eligible if r['samples_per_second']>=fastest['samples_per_second']*.95),key=lambda x:x['micro_batch'])
 write(root/'chosen_batch.json',{'micro_batch':chosen['micro_batch'],'effective_batch':32,'benchmark':chosen,'all_results':results,'selection':'within 5% of best samples/s, smallest microbatch; reserved VRAM <73GiB','final_gradient_accumulation_steps':32//chosen['micro_batch']})
 print('CHOSEN_BATCH',chosen['micro_batch'],flush=True)
if __name__=='__main__':main()
