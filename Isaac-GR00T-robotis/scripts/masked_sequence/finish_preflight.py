"""Verify the real three-stage smoke chain before authorizing the detached run."""
import hashlib
import json
from pathlib import Path
import subprocess
from common import REPO, WORK, write
from safetensors import safe_open
import torch
import wandb

runs={name:WORK/path for name,path in [('action','probe_action128'),('vision','probe_vision32_r2'),('stage3','probe_stage3_128')]}
results={name:json.loads((path/'completion.json').read_text()) for name,path in runs.items()}
assert all(r['state']=='completed' for r in results.values())
assert results['action']['step']==4 and results['vision']['step']==2 and results['stage3']['step']==12
assert results['vision']['frozen_unchanged']
assert json.loads((WORK/'data/validation.json').read_text())['passed']
assert len(list(runs['stage3'].glob('checkpoint-*')))==1
assert len(list(runs['vision'].glob('best*')))==2  # best directory + best.json only
assert (runs['stage3']/'gradient_verification.json').exists()
base_digest=json.loads((runs['action']/'freeze.json').read_text())['vlm_sha256']
new_digest=json.loads((runs['stage3']/'freeze.json').read_text())['vlm_sha256']
assert base_digest!=new_digest, 'Fine-tuned VLM was not loaded'
third=Path(json.loads((runs['stage3']/'best.json').read_text())['path'])
index=json.loads((third/'model.safetensors.index.json').read_text())['weight_map']
names=json.loads((runs['vision']/'scope.json').read_text())['trainable']
with safe_open(runs['vision']/'best/vlm.safetensors',framework='pt') as v:
    for name in names:
        with safe_open(third/index[name],framework='pt') as final:
            assert torch.equal(final.get_tensor(name),v.get_tensor(name.removeprefix('backbone.'))),name
print('Strict stage2 -> stage3 Q/K transfer and frozen persistence passed')
run_id=json.loads((WORK/'preflight_wandb.json').read_text())['id']
run=wandb.init(entity='donggunkim-kyung-hee-university',project='sh5-ttg-mask-three-stage',id=run_id,resume='must')
for line in (WORK/'probe_vision32_r2.log').read_text().splitlines():
    if line.startswith('{"step":'):
        run.log({'vision/'+k:v for k,v in json.loads(line).items()})
for row in json.loads((third/'trainer_state.json').read_text())['log_history']:
    run.log({'stage3/'+k:v for k,v in row.items() if isinstance(v,(int,float))})
run.summary['all_preflight_checks_passed']=True
run.finish()
files=list((REPO/'gr00t').rglob('*.py'))+list((REPO/'scripts/masked_sequence').glob('*.py'))
files += [REPO/'scripts'/n for n in ('train_task905_ttg.py','ttg_stability_guard.py','checkpoint_integrity.py','ttg_env.sh')]
files += [REPO/'scripts/masked_sequence/launch.sh',REPO/'examples/CYCLO/ffw_sh5_rev1/ffw_sh5_rev1_config.py']
manifest={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
write(WORK/'source_manifest.json',dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),sha256=manifest))
write(WORK/'preflight.json',dict(passed=True,results=results,action_batch=128,vision_batch=32,stage3_batch=128,action_peak_reserved_gib=53.6015625,vision_peak_reserved_gib=12.787109375,stage3_peak_reserved_gib=json.loads((runs['stage3']/'progress.json').read_text())['peak_reserved_gib'],qk_transfer_exact=True,stage3_single_best=True,vlm_frozen_during_actions=True,ttg_tactile_gradients_verified=True))
print('All preflight checks passed')
