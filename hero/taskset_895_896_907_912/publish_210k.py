"""Publish complete 30k checkpoints, verify every remote payload, then prune safely."""
import argparse,hashlib,json,os,shutil,tarfile,time
from pathlib import Path
from huggingface_hub import HfApi,get_token
from common import HERO,CODE,DATA,write
from checkpoint import validate
STEPS=(30000,60000,90000,120000,150000,180000,210000)
REPO='Dongkkka/GR00T-N1.7-PaperTowelBasket-895-896-907-912-RightArm8-150k-20261105'

def api_for_user():
 candidates=[get_token()]
 for p in (Path.home()/'.cache/huggingface/token',Path.home()/'.huggingface/token'):
  if p.is_file():candidates.append(p.read_text().strip())
 for t in candidates:
  if not t:continue
  try:
   api=HfApi(token=t)
   if api.whoami().get('name')=='Dongkkka':return api
  except Exception:pass
 raise RuntimeError('Existing Dongkkka Hugging Face login required')

def digest(p,git=False):
 h=hashlib.sha1() if git else hashlib.sha256()
 if git:h.update(f'blob {p.stat().st_size}\0'.encode())
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()

def records(root,prefix):
 return [{'path':str(Path(prefix)/p.relative_to(root)),'size':p.stat().st_size,'sha256':digest(p),'git_blob_sha1':digest(p,True)}
  for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink() and not any(x.startswith('.') or x=='__pycache__' for x in p.relative_to(root).parts)]

def verify(api,repo,files):
 info=api.model_info(repo,revision='main',files_metadata=True)
 if info.private:raise RuntimeError('Checkpoint repository must be public')
 observed={p.rfilename:p for p in info.siblings}
 for f in files:
  p=observed.get(f['path'])
  if p is None or p.size!=f['size']:raise RuntimeError(f'Remote size mismatch: {f["path"]}')
  lfs=getattr(p,'lfs',None);got=getattr(lfs,'sha256',None) if lfs else getattr(p,'blob_id',None)
  if got!=(f['sha256'] if lfs else f['git_blob_sha1']):raise RuntimeError(f'Remote hash mismatch: {f["path"]}')
 return info.sha

def bundle(output):
 root=output/'reproducibility_210k';root.mkdir(exist_ok=True)
 tar=root/'source.tar.gz'
 if not tar.exists():
  with tarfile.open(tar,'w:gz') as ar:
   for p in sorted(CODE.iterdir()):
    if p.is_file() and p.suffix in ('.py','.sh'):
     ar.add(p,arcname=str(Path('hero/taskset_895_896_907_912')/p.name),recursive=False)
   for base,label in [(HERO/'Isaac-GR00T/gr00t','hero/Isaac-GR00T/gr00t'),
       (HERO.parent/'cyclo_intelligence/cyclo_data/cyclo_data/converter','cyclo_intelligence/cyclo_data/cyclo_data/converter'),
       (HERO.parent/'cyclo_intelligence/shared/shared','cyclo_intelligence/shared/shared')]:
    for p in sorted(base.rglob('*')):
     if p.is_file() and not p.is_symlink() and p.suffix in ('.py','.json','.yaml','.yml') and '__pycache__' not in p.parts:
      ar.add(p,arcname=str(Path(label)/p.relative_to(base)),recursive=False)
   for p in (HERO/'site.sh',HERO/'groot_workspace/hero_env.sh',HERO/'holder_adaptation/extensions.py',HERO/'Isaac-GR00T/pyproject.toml',HERO/'Isaac-GR00T/uv.lock',HERO/'Isaac-GR00T/LICENSE'):
    if p.is_file():ar.add(p,arcname=str(Path('hero')/p.relative_to(HERO)),recursive=False)
 for source,name in [(output/'recipe.json','recipe.json'),(output/'inference_contract.json','inference_contract.json'),(output/'runtime_packages.json','runtime_packages.json'),(DATA/'receipt.json','dataset_receipt.json'),(DATA/'validation.json','dataset_validation.json'),(CODE/'left_arm_analysis.json','left_arm_analysis.json')]:
  if source.exists():shutil.copy2(source,root/name)
 for split in ('train','validation'):
  for name in ('info.json','modality.json','stats.json','relative_stats.json','tasks.jsonl','episodes.jsonl'):
   dest=root/'dataset_metadata'/split/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(DATA/split/'meta'/name,dest)
 (root/'RESUME.txt').write_text('''Resume requirements and limits
1. Download checkpoint-N/ entirely, including optimizer.pt, scheduler.pt, rng_state.pth,
   trainer_state.json, model shards, processor/statistics and config. Check SHA256SUMS.
2. Download the historical best checkpoint alongside it when trainer_state.json points
   to an earlier best step. All 30k checkpoints remain available in this repository.
3. Extract source.tar.gz into a workspace. Recreate the pinned runtime from
   runtime_packages.json / pyproject.toml / uv.lock. Download the NVIDIA base assets
   nvidia/GR00T-N1.7-3B and nvidia/Cosmos-Reason2-2B into hero/models/ if absent.
4. Restore the dataset at the same path, or set HERO_TRAIN_DATASET to its new prepared
   root. Raw recordings are NOT published here. The dataset receipt supplies source
   archive hashes, exact episode split/order, numeric and video hashes and prompt.
   Use the original four authorized source archives; source preparation is included.
5. Source hero/site.sh, set HF_HUB_OFFLINE=0, and authenticate W&B as
   heroywkim@hanyang.ac.kr. Launch from the extracted workspace:
   "$PYTHON_BIN" hero/taskset_895_896_907_912/train_210k.py --output /new/run/training \\
       --resume /download/checkpoint-N --micro-batch B --effective-batch E \\
       --max-steps 210000 --save-steps 30000 --workers 0
   B and E must match checkpoint recipe.json. --output must be inside HERO_ROOT.
   Export WANDB_RUN_ID from wandb_run.json in root metadata to keep W&B history.
   continuation_schedule.py and continuation_schedule.json are required to restore the
   saved LambdaLR callable; resume uses the absolute global optimizer step.
   Set HERO_ROOT to the relocated hero directory before sourcing site.sh.
6. Optimizer, low-amplitude continuation schedule, global step and RNG resume. Native iterable sampler
   reseeds by global step; exact sample order / bitwise replay is not guaranteed.
7. To extend beyond 210k, choose a new schedule explicitly; the 210k continuation schedule
   ends at zero. No automatic schedule-extension claim is made.
Inference: three ordered cameras, right-arm+gripper state/action only, absolute
joint targets, 24 actions at 15Hz (1.6 seconds); inspect inference_contract.json.
Left arm/head/lift/base are held externally. No robot rollout has been validated.
''')
 fs=[f for f in records(root,'reproducibility_210k') if Path(f['path']).name!='SHA256SUMS']
 (root/'SHA256SUMS').write_text(''.join(f"{f['sha256']}  {Path(f['path']).relative_to('reproducibility_210k')}\n" for f in fs))
 return root

def card(output):
 status=json.loads((output/'checkpoint_status.json').read_text()) if (output/'checkpoint_status.json').exists() else {}
 done=(output/'training_complete.json').is_file() and json.loads((output/'training_complete.json').read_text())['steps']==210000
 p=output/'public_model_card.md'
 p.write_text(f'''---
library_name: transformers
license: other
license_name: nvidia-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
base_model: nvidia/GR00T-N1.7-3B
tags: [robotics, gr00t, lerobot, manipulation]
---
# GR00T N1.7: paper towel roll from basket

{'Training completed' if done else 'Training in progress'}; target 210,000 optimizer steps.
The original 0-150k run is preserved. At 150k full optimizer/momentum state resumes,
LR rises smoothly from zero over 1000 steps to action 1e-6 / vision 1e-7, then
decays smoothly to zero at 210k. SF remains disabled; all other settings unchanged.
Sources: Tasks 000895, 000896, 000907, 000912; one instruction per complete recording.
Three cameras: cam_left_head, cam_left_wrist, cam_right_wrist. Right-arm joints7 +
gripper only; fixed left arm, head, lift and base excluded. Absolute targets,
24-step model/output chunk at 15Hz. See inference_contract.json and dataset receipt.

Complete resumable checkpoints are published at steps 30k, 60k, 90k, 120k, 150k, 180k, 210k
when available. Each includes optimizer/scheduler/RNG, processor, normalization,
embodiment mapping and checksums. See reproducibility_210k/RESUME.txt and source.tar.gz.
Best fixed validation checkpoint step: {status.get('best', 'pending')}.
Raw demonstration data is not published. Held-out episodes are split before statistics.
No powered robot performance or deployment readiness has been established.
''')
 return p

def publish_one(api,output,step):
 p=validate(output/f'checkpoint-{step}',step=step)
 receipt=output/'uploads'/f'step_{step}.json'
 if receipt.exists():
  old=json.loads(receipt.read_text());verify(api,REPO,old['files']);return
 entries=[f for f in records(p,f'checkpoint-{step}') if Path(f['path']).name!='SHA256SUMS']
 sums=p/'SHA256SUMS'
 sums.write_text(''.join(f"{f['sha256']}  {Path(f['path']).relative_to(p.name)}\n" for f in entries))
 entries=records(p,p.name)
 api.upload_folder(repo_id=REPO,folder_path=p,path_in_repo=p.name,ignore_patterns=['.cache/**','**/__pycache__/**'],commit_message=f'Complete resumable checkpoint at optimizer step {step}')
 revision=verify(api,REPO,entries)
 write(receipt,{'repo':REPO,'public':True,'step':step,'revision':revision,'files':entries,'verification':'all sizes and remote LFS SHA256 / Git blob SHA1 match'})
 api.upload_file(repo_id=REPO,path_or_fileobj=receipt,path_in_repo=f'upload_receipts/step_{step}.json',commit_message=f'Verification receipt for step {step}')
 print('CHECKPOINT_UPLOADED_VERIFIED',step,revision,flush=True)

def prune(output):
 if not (output/'checkpoint_status.json').is_file():return
 status=json.loads((output/'checkpoint_status.json').read_text());keep={Path(status['latest']).resolve(),Path(status['best']).resolve()}
 for step in STEPS:
  p=output/f'checkpoint-{step}';receipt=output/'uploads'/f'step_{step}.json'
  if p.is_dir() and p.resolve() not in keep and receipt.exists():
   r=json.loads(receipt.read_text());assert r['repo']==REPO and r['step']==step and r['public']
   if p.is_symlink() or p.parent.resolve()!=output.resolve():raise ValueError('Unsafe pruning path')
   shutil.rmtree(p)
   with (output/'cleanup.jsonl').open('a') as f:f.write(json.dumps({'removed':str(p),'reason':'remote hash verified; newer complete local checkpoint and best retained'})+'\n')

def main():
 pa=argparse.ArgumentParser();pa.add_argument('--output',type=Path,required=True);pa.add_argument('--once',action='store_true');a=pa.parse_args();output=a.output.resolve()
 if not output.is_relative_to(HERO) or output==HERO:raise ValueError('Output outside hero')
 api=None
 while True:
  try:
   if not (output/'recipe.json').is_file() or not (output/'runtime_packages.json').is_file():
    if a.once:raise RuntimeError('Training metadata not ready')
    time.sleep(20);continue
   if api is None:
    api=api_for_user();api.create_repo(repo_id=REPO,private=False,exist_ok=True)
    if api.model_info(REPO).private:raise RuntimeError('Existing repo is private')
   root=bundle(output)
   if not (output/'source_upload_verified_210k.json').exists():
    api.upload_folder(repo_id=REPO,folder_path=root,path_in_repo='reproducibility_210k',commit_message='Pinned source, processors, dataset provenance and resume instructions')
    fs=records(root,'reproducibility_210k');revision=verify(api,REPO,fs);write(output/'source_upload_verified_210k.json',{'revision':revision,'files':fs})
   for step in STEPS:
    if (output/f'checkpoint-{step}/complete.json').is_file():publish_one(api,output,step)
   api.upload_file(repo_id=REPO,path_or_fileobj=card(output),path_in_repo='README.md',commit_message='Update training and checkpoint status')
   for name in ('checkpoint_status.json','training_complete.json','wandb_run.json','throughput.json'):
    if (output/name).is_file():api.upload_file(repo_id=REPO,path_or_fileobj=output/name,path_in_repo=name)
   prune(output)
   complete=(output/'training_complete.json').exists() and json.loads((output/'training_complete.json').read_text())['steps']==210000 and all((output/'uploads'/f'step_{step}.json').exists() for step in STEPS)
   if complete:
    for step in STEPS:verify(api,REPO,json.loads((output/'uploads'/f'step_{step}.json').read_text())['files'])
    write(output/'publication_complete.json',{'repo':REPO,'public':True,'steps':list(STEPS),'all_payload_hashes_verified':True,'retained_local':'latest complete and validation best; source data and resume recipe retained'})
    print('PUBLICATION_COMPLETE',REPO,flush=True);return
   if a.once:return
   # Lightweight polling; uploads/status commits only when something changed.
   before=(json.loads((output/'checkpoint_status.json').read_text())['step'] if (output/'checkpoint_status.json').exists() else 0,(json.loads((output/'training_complete.json').read_text())['steps'] if (output/'training_complete.json').exists() else 0))
   while True:
    time.sleep(30)
    after=(json.loads((output/'checkpoint_status.json').read_text())['step'] if (output/'checkpoint_status.json').exists() else 0,(json.loads((output/'training_complete.json').read_text())['steps'] if (output/'training_complete.json').exists() else 0))
    if before!=after:break
  except Exception as e:
   api=None;print('PUBLICATION_RETRY',type(e).__name__,str(e)[:250],flush=True)
   if a.once:raise
   time.sleep(30)
if __name__=='__main__':main()
