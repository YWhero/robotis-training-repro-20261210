"""Print concise local run status without importing ML packages or credentials."""
import json
from pathlib import Path
code=Path(__file__).resolve().parent
plan=json.loads((code/'current_run.json').read_text());root=Path(plan['root']);result={'root':str(root),'model_repository':'https://huggingface.co/'+plan['repo']}
for name in ('status.json','training/wandb_run.json','training/throughput.json','training/checkpoint_status.json','training/publication_complete.json','extension_plan.json','extension_status.json'):
 p=root/name
 if p.exists():
  value=json.loads(p.read_text())
  if name.endswith('throughput.json'):value.pop('step_seconds',None)
  result[name]=value
result['verified_upload_steps']=[int(p.stem.split('_')[-1]) for p in sorted((root/'training/uploads').glob('step_*.json'))]
print(json.dumps(result,indent=2,ensure_ascii=False))
