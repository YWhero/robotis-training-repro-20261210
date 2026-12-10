import hashlib,json,os,shutil
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
from huggingface_hub.utils import get_stored_tokens
from safetensors import safe_open
import torch
root=Path(__file__).resolve().parent
repo='RobotisSW/Task905-943-GR00T-VisionKL-Tactile'
rev='cef0653dbca86b05997cfb9f76e4f9308eb1425c'
prefix='task905_943_vision_kl/checkpoint-1000'
export=root.parents[2]/'hand_intern/sw_tuning/checkpoints/vision/task905_943_vision_kl-vlm.safetensors'
cache=root/'source_verification_download'
api=HfApi(token=get_stored_tokens()['sw'])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert sha(export)==json.loads(export.with_suffix('.json').read_text())['sha256']
idx=Path(hf_hub_download(repo,prefix+'/model.safetensors.index.json',revision=rev,local_dir=cache,token=api.token))
wm=json.loads(idx.read_text())['weight_map']; names={k:v for k,v in wm.items() if k.startswith('backbone.')}
assert len(names)==493
remote={i.path:i for i in api.list_repo_tree(repo,path_in_repo=prefix,revision=rev) if hasattr(i,'blob_id')}
shards={}
with safe_open(export,framework='pt') as local:
 assert set(local.keys())==set(names)
 for name in sorted(set(names.values())):
  print('Verifying source shard',name,flush=True)
  path=Path(hf_hub_download(repo,prefix+'/'+name,revision=rev,local_dir=cache,token=api.token))
  assert sha(path)==remote[prefix+'/'+name].lfs.sha256
  with safe_open(path,framework='pt') as source:
   for key in [k for k,v in names.items() if v==name]:
    assert torch.equal(local.get_tensor(key),source.get_tensor(key)),key
  shards[name]=remote[prefix+'/'+name].lfs.sha256
  path.unlink()
receipt=dict(verified=True,repo_id=repo,revision=rev,path_in_repo=prefix,export=str(export),export_sha256=sha(export),exact_tensor_count=len(names),source_shards_sha256=shards)
(root/'vlm_source_verified.json').write_text(json.dumps(receipt,indent=2)+'\n')
shutil.rmtree(cache)
print(json.dumps(receipt),flush=True)
