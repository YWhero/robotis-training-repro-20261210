from huggingface_hub import snapshot_download
from pathlib import Path
import json,hashlib,shutil
repo='RobotisSW/refilling_bottles_tuned_30k';rev='77246e52d0f978f60b852cc8348e784c0e06f4fb'
root=Path('checkpoints/groot/refilling_bottles_tuned_30k_recorded_processor').resolve()
snapshot_download(repo_id=repo,revision=rev,local_dir=root,allow_patterns=['*.safetensors','*.json'],max_workers=3)
src=Path('data/refilling_inference_20261113_attention_head/source_metadata/20261113_090354/processor_config.json')
dst=root/'processor_config.json'
record=json.loads(src.read_text());assert record['processor_kwargs']['letter_box_transform'] is True
shutil.copy2(src,dst)
receipt={'repo':repo,'revision':rev,'checkpoint':str(root),'processor_source':'recorded inference episode 20261113_090354','processor_sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'files':{p.name:p.stat().st_size for p in root.iterdir() if p.is_file()}}
Path('logs/refilling_inference_20261113_attention/model_download.json').write_text(json.dumps(receipt,indent=2))
print('MODEL_READY',root,flush=True)
