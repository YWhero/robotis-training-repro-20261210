import os,json,hashlib,shutil,sys
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
from huggingface_hub.utils import get_stored_tokens
root=Path(__file__).resolve().parent
run=root.parent
tuning=run.parents[1]
package=root/'package'
package.mkdir(exist_ok=True)
weights=tuning/'checkpoints/vision/task905_943_vision_kl_whitepad_20261201-vlm.safetensors'
metadata=weights.with_suffix('.json')
with weights.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
assert actual==json.loads(metadata.read_text())['sha256']
for source,name in [(weights,'vlm.safetensors'),(metadata,'vlm_metadata.json')]:
 target=package/name
 if not target.exists():os.link(source,target)
for name in ('source_snapshot.tar.gz','source_comparison.json','input_receipt.json','launch_plan.json','exit.json'):
 shutil.copy2(run/name,package/name)
checkpoint=tuning/'checkpoints/vision_runs/task905_943_vision_kl_whitepad_20261201/checkpoint-1000'
assert json.loads((checkpoint/'trainer_state.json').read_text())['global_step']==1000
for name in ('processor_config.json','statistics.json','embodiment_id.json','config.json'):
 if (checkpoint/name).exists():shutil.copy2(checkpoint/name,package/name)
repo='Dongkkka/Task905-943-GR00T-WhitePad-MaskKL-VLM-1000'
(package/'README.md').write_text("""---
library_name: transformers
pipeline_tag: robotics
---
# White sanitary pad mask-KL VLM, step1000

Standalone full VLM export from the completed December1 mask-KL fine-tuning in this session. `vlm.safetensors` contains493 backbone-prefixed tensors (vision + frozen language model); no action expert, TTG or tactile encoder weights. This is an inference/overlay export, not an optimizer-resumable training checkpoint.

Start from original nvidia/GR00T-N1.7-3B; whole vision tower trained with last-valid-prompt-query image attention KL at LLM layer15, LLM/action frozen. Task905+943:174episodes/77860frames, head camera, existing sanitary-pad + acting-hand union masks.1000 optimizer steps,batch8×accum8,LR1e-5,no letterbox. All episode prompts corrected from magenta dot to white sanitary pad:

- Use the right hand to pick up a white sanitary pad from the box and hold it.
- Use the left hand to pick up a white sanitary pad from the box and hold it.

Use the custom GR00T VLM overlay loader with the backbone-prefixed keys. This is not a standalone AutoModel or an action policy. `vlm_metadata.json` records export SHA256, original model config, processor config and training command. Supporting source snapshot and launch/input receipts are included. Configuration files reflect the original GR00T container model; only backbone weights are supplied here. NVIDIA base model licenses/terms apply. No robot rollout validation is claimed.

W&B: https://wandb.ai/donggunkim-kyung-hee-university/sw-tuning-sh5-905-943/runs/whitepad-kl-20261201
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
commit=api.upload_folder(repo_id=repo,folder_path=str(package),commit_message='Upload verified white-pad mask KL1000 standalone VLM')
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
receipt={'repo_id':repo,'revision':revision,'step':1000,'vlm_only':True,'all_files_verified':True,'files':files,'private':api.repo_info(repo).private,'local_source_preserved':True}
(root/'verified_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='files'}),flush=True)
