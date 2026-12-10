"""Validate complete, portable optimizer-capable checkpoints before publication."""
import json
from pathlib import Path
def validate(path,*,step):
 p=Path(path)
 if p.is_symlink() or not p.is_dir():raise ValueError('Unsafe checkpoint')
 required=('complete.json','config.json','model.safetensors.index.json','processor_config.json','statistics.json','embodiment_id.json','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','recipe.json','dataset_receipt.json','dataset_validation.json','inference_contract.json','validation_selector.json','runtime_packages.json','letterbox_off.patch')
 for name in required:
  if not (p/name).is_file() or not (p/name).stat().st_size:raise ValueError(f'Missing {name}')
 assert json.loads((p/'complete.json').read_text())['step']==step
 assert json.loads((p/'trainer_state.json').read_text())['global_step']==step
 assert json.loads((p/'config.json').read_text())['action_horizon']==24
 proc=json.loads((p/'processor_config.json').read_text());assert proc['processor_kwargs']['max_action_horizon']==24
 kw=proc['processor_kwargs'];assert kw['letter_box_transform'] is False
 m=kw['modality_configs']['new_embodiment']
 assert m['video']['modality_keys']==['cam_left_head','cam_left_wrist','cam_right_wrist']
 assert m['state']['modality_keys']==m['action']['modality_keys']==['arm_right']
 assert m['action']['delta_indices']==list(range(24))
 recipe=json.loads((p/'recipe.json').read_text());assert recipe['sources']==[784,786,789,875,876] and recipe['action_fps']==15 and recipe['action_dim']==recipe['state_dim']==8
 shards=set(json.loads((p/'model.safetensors.index.json').read_text())['weight_map'].values())
 assert shards
 for name in shards:
  if Path(name).name!=name or not (p/name).is_file() or not (p/name).stat().st_size:raise ValueError('Missing model shard')
 return p
