import os,json,hashlib,shutil,sys
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
from huggingface_hub.utils import get_stored_tokens
root=Path(__file__).resolve().parent
run=root.parent
sys.path.insert(0,str(run.parents[1]/'scripts'))
from checkpoint_integrity import verify_checkpoint
package=root/'package'
package.mkdir(exist_ok=True)
sources=[]
for step in (15000,20000):
 source=run/f'train/checkpoint-{step}'
 verify_checkpoint(source,step)
 target=package/source.name
 if not target.exists():shutil.copytree(source,target,copy_function=os.link)
 sources.append(source)
for name in ('source_snapshot.tar.gz','launch_manifest.json','launcher_exit.json'):
 shutil.copy2(run/name,package/name)
for name in ('best.json','latest_checkpoint.json','freeze.json','vlm_load.json','failure.json','progress.json'):
 shutil.copy2(run/'train'/name,package/name)
repo='Dongkkka/Task905-943-GR00T-WhitePad-LatentFlow-Best15k-Latest20k'
(package/'README.md').write_text("""---
library_name: transformers
pipeline_tag: robotics
---
# White sanitary pad GR00T latent flow + TTG

Best checkpoint: checkpoint-15000, validation composite 0.014518482834790592.
Latest complete checkpoint: checkpoint-20000, validation composite 0.015162898693233728.
Intended35000-step run stopped before saving25000 due to insufficient disk space. This is not a completed35000-step model.

Fresh white sanitary pad prompt mask-KL1000 VLM frozen, action expert/TTG/tactile encoder and latent mode modules trained. Batch128, LR2e-5, horizon40, same156/18 episode split. Composite: action FM +0.1 TTG Huber +0.01 latent recovery NLL. Full resumable checkpoints include optimizer/scheduler/RNG and saved processors/statistics. Use matching custom Isaac-GR00T source; launch source snapshot and manifest included. NVIDIA base model terms continue to apply. No robot evaluation claimed.

VLM export SHA256:2680af55116bdcb578c00f009c6ce107d5e2b3f0f63c74126e06e868b1e51218.
W&B: https://wandb.ai/donggunkim-kyung-hee-university/sh5-latent-flow-matching/runs/whitepad-latent-35k-20261201
""")
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
files={str(p.relative_to(package)):{'size':p.stat().st_size,'sha256':sha(p)} for p in sorted(package.rglob('*')) if p.is_file() and p.name!='SHA256_MANIFEST.json'}
(package/'SHA256_MANIFEST.json').write_text(json.dumps(files,indent=2)+'\n')
api=HfApi(token=get_stored_tokens()['ROBOTIS_Dongyun'])
assert api.whoami()['name']=='Dongkkka'
api.create_repo(repo,repo_type='model',private=False,exist_ok=True)
api.update_repo_settings(repo_id=repo,private=False)
print('Uploading',repo,len(files),'files',flush=True)
commit=api.upload_folder(repo_id=repo,folder_path=str(package),commit_message='Upload complete white-pad latent best15k and latest20k checkpoints')
revision=commit.oid
remote={f.path:f for f in api.list_repo_tree(repo,revision=revision,recursive=True) if hasattr(f,'size')}
for name,entry in files.items():
 f=remote[name]
 assert f.size==entry['size'],name
 if f.lfs:
  assert f.lfs.sha256==entry['sha256'],name
 else:
  downloaded=Path(hf_hub_download(repo,name,revision=revision,token=api.token))
  assert sha(downloaded)==entry['sha256'],name
manifest=Path(hf_hub_download(repo,'SHA256_MANIFEST.json',revision=revision,token=api.token))
assert sha(manifest)==sha(package/'SHA256_MANIFEST.json')
receipt={'repo_id':repo,'revision':revision,'best_step':15000,'latest_step':20000,'all_files_verified':True,'files':files,'private':api.repo_info(repo).private,'local_removed':False}
(root/'verified_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
for source in sources:
 shutil.rmtree(source)
 shutil.rmtree(package/source.name)
receipt['local_removed']=True
(root/'verified_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='files'}),flush=True)
