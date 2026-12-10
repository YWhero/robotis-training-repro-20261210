"""Record whether the first full-run 1,000-step validation/checkpoint is complete."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time

from common import HERO,write

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);args=p.parse_args()
    root=args.run_root.resolve()
    if not root.is_relative_to(HERO):raise ValueError('Run root must be within hero')
    training=root/'training';checkpoint=training/'checkpoint-1000';result=root/'first_checkpoint_verified.json'
    while True:
        if (checkpoint/'complete.json').is_file():
            marker=json.loads((checkpoint/'complete.json').read_text())
            state=json.loads((checkpoint/'trainer_state.json').read_text())
            status=json.loads((training/'checkpoint_status.json').read_text())
            history=[json.loads(x) for x in (training/'validation_history.jsonl').read_text().splitlines()]
            required=('config.json','model.safetensors.index.json','optimizer.pt','scheduler.pt',
                'rng_state.pth','trainer_state.json','sf_projector.pt','processor_config.json',
                'statistics.json','embodiment_id.json','recipe.json','dataset_receipt.json',
                'inference_contract.json','complete.json')
            if marker['step']!=1000 or state['global_step']!=1000 or status['step']<1000:
                raise RuntimeError('Checkpoint marker/state step mismatch')
            if any(not (checkpoint/name).is_file() or not (checkpoint/name).stat().st_size for name in required):
                raise RuntimeError('First checkpoint missing a resume component')
            shards=set(json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())
            if any(not (checkpoint/name).is_file() or not (checkpoint/name).stat().st_size for name in shards):
                raise RuntimeError('First checkpoint missing a model shard')
            validation=next((x for x in history if x['step']==1000),None)
            if validation is None or not isinstance(validation['eval_loss'],float):
                raise RuntimeError('First checkpoint missing held-out action validation')
            write(result,{'utc':datetime.now(timezone.utc).isoformat(),'checkpoint':str(checkpoint),
                'step':1000,'validation':validation,'required_components':list(required),
                'model_shards':sorted(shards),'status':'pass'})
            print('FIRST_CHECKPOINT_VERIFIED',str(result),flush=True)
            return
        if (training/'training_complete.json').is_file():
            raise RuntimeError('Training completed without checkpoint-1000')
        time.sleep(30)

if __name__=='__main__':main()
