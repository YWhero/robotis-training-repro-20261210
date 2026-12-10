"""Publish verified final/best GR00T+SF checkpoints and clean only redundant local files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from common import HERO,CODE,DATA,credentials,write

TASKS=('786','790','864','866')

def digest(path,algo):
    h=hashlib.new(algo)
    if algo=='sha1': h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as source:
        for chunk in iter(lambda:source.read(8*1024**2),b''): h.update(chunk)
    return h.hexdigest()

def verify_remote(api,repo,records):
    info=api.model_info(repo,revision='main',files_metadata=True)
    if info.private: raise RuntimeError('Target repository must be public')
    remote={x.rfilename:x for x in info.siblings}
    for record in records:
        item=remote.get(record['path'])
        if item is None or item.size!=record['size']:
            raise RuntimeError(f'Missing/wrong-size remote file: {record["path"]}')
        lfs=getattr(item,'lfs',None)
        observed=getattr(lfs,'sha256',None) if lfs else getattr(item,'blob_id',None)
        expected=record['sha256'] if lfs else record['git_blob_sha1']
        if observed!=expected:raise RuntimeError(f'Remote hash mismatch: {record["path"]}')
    return info.sha

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repo',required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(HERO) or not args.repo.startswith('Dongkkka/'):
        raise ValueError('Wrong output or owner')
    complete=json.loads((output/'training_complete.json').read_text())
    if complete['steps']!=50000 or complete['smoke']:raise RuntimeError('50k training not complete')
    stage=output/'public_package'
    stage.mkdir(exist_ok=True)
    for label,key in [('final','final'),('best_validation','best')]:
        source=Path(complete[key]).resolve()
        if source.parent!=output or not (source/'complete.json').is_file():
            raise RuntimeError(f'Incomplete source checkpoint: {source}')
        target=stage/label; target.mkdir(exist_ok=True)
        required=('config.json','model.safetensors.index.json','processor_config.json','statistics.json',
                  'embodiment_id.json','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json',
                  'recipe.json','dataset_receipt.json','inference_contract.json','sf_projector.pt','complete.json')
        if any(not (source/name).is_file() for name in required):raise RuntimeError('Resume bundle incomplete')
        for path in source.iterdir():
            if path.is_file() and path.suffix in ('.json','.safetensors','.pt','.pth','.bin','.txt','.model'):
                destination=target/path.name
                if not destination.exists():os.link(path,destination)
    reproduction=stage/'reproduction/taskset_786_790_864_866'
    reproduction.mkdir(parents=True,exist_ok=True)
    for name in ('train.py','sf.py','modality.py','prepare.py','common.py','convert_all.py'):
        shutil.copy2(CODE/name,reproduction/name)
    for group,source,names in [('holder_adaptation',HERO/'holder_adaptation',['extensions.py']),
                               ('groot_workspace',HERO/'groot_workspace',['hero_env.sh'])]:
        destination=stage/'reproduction'/group;destination.mkdir(parents=True,exist_ok=True)
        for name in names:shutil.copy2(source/name,destination/name)
    shutil.copy2(HERO/'site.sh',stage/'reproduction/site.sh')
    local=output.parent/'code'
    if (local/'gr00t_local_changes.patch').is_file():
        shutil.copy2(local/'gr00t_local_changes.patch',stage/'reproduction/gr00t_local_changes.patch')
    if (local/'requirements.txt').is_file():
        shutil.copy2(local/'requirements.txt',stage/'reproduction/requirements.txt')
    for name in ('recipe.json','inference_contract.json','validation_selector.json',
                 'validation_history.jsonl','training_complete.json','wandb_run.json'):
        path=output/name
        if path.is_file():shutil.copy2(path,stage/name)
    shutil.copy2(DATA/'receipt.json',stage/'dataset_receipt.json')
    recipe=json.loads((output/'recipe.json').read_text())
    readme=f'''---
library_name: transformers
pipeline_tag: robotics
base_model: nvidia/GR00T-N1.7-3B
tags: [gr00t, gr00t-n1.7, spatial-forcing, lerobot, robotics]
---
# GR00T N1.7 Paper Towel Roll on Holder with Spatial Forcing

Fine-tuned for 50,000 optimizer steps on Tasks 786, 790, 864 and 866.
The four source MCAP groups were converted to LeRobot v2.1 at 15 fps and composed
with whole-original-recording train/validation splits. Only 24-step windows wholly
inside an original subtask/segment are sampled. See dataset_receipt.json for counts,
exclusions, duplicate fingerprints, and the exact split.

Input cameras, in order: cam_left_head, cam_left_wrist, cam_right_wrist.
State and action: absolute right-arm 7 joints plus right gripper, 8D. The physically
fixed left arm is excluded from both state and action. Three phase instructions
condition the model; the deployment supervisor selects the current phase.

Spatial Forcing used a frozen facebook/VGGT-1B aggregator at 224px on the same
three augmented views, aligning Qwen decoder layer {recipe['sf_student_layer']} image tokens
with interpolated VGGT spatial patches through a trainable projection MLP and
cosine loss. The coefficient was {recipe['sf_alpha']} with a 2,000-step ramp. The teacher
and projector are training-only. The student checkpoint has no teacher dependency
at inference. The projector is saved separately for exact resume.

`final/` is step 50,000. `best_validation/` minimizes fixed held-out action loss,
excluding the SF auxiliary loss. Both include full model, processor, statistics,
optimizer, scheduler, RNG, trainer state, SF projector, and recipe. Validation loss
is an offline proxy, not evidence of powered-robot success.

## Resume

Restore a matching GR00T runtime and the exact dataset described by the receipt.
The official facebook/VGGT-1B model.pt must be restored under
`hero/models/VGGT-1B/model.pt`; its SHA-256 is in recipe.json. Restore the official
VGGT source under `hero/third_party/vggt` and the local GR00T patch in
`reproduction/` if supplied. Do not use VGGT or the projector for robot inference.
Restore official Cosmos-Reason2-2B tokenizer/image-processor assets under
`hero/models/Cosmos-Reason2-2B` to match the local training runtime.
Download both checkpoint directories so the historical best is preserved.

```bash
source /path/to/hero/site.sh
export HERO_TRAIN_DATASET=/path/to/hero/data/taskset_786_790_864_866/prepared
"$PYTHON_BIN" -B /path/to/hero/taskset_786_790_864_866/train.py \\
  --output /path/to/hero/groot_workspace/checkpoints/new_resumed_run/training \\
  --resume /path/to/downloaded/final --max-steps 100000 \\
  --micro-batch {recipe['micro_batch']} --effective-batch {recipe['effective_batch']} --workers 0
```

`max-steps` is a total-step target. Extending it changes the cosine schedule;
choose the continuation target deliberately. Native iterable sampling reseeds on
resume, so sample order is not bitwise replayed. No raw data, secret, signed URL,
or robot-actuation program is included.

Sources: https://arxiv.org/abs/2510.12276 and
https://github.com/OpenHelix-Team/Spatial-Forcing
'''
    (stage/'README.md').write_text(readme)
    records=[]
    for path in sorted(stage.rglob('*')):
        if path.is_file() and path.name!='SHA256SUMS.json' and not any(p.startswith('.') for p in path.relative_to(stage).parts):
            records.append({'path':str(path.relative_to(stage)),'size':path.stat().st_size,
                            'sha256':digest(path,'sha256'),'git_blob_sha1':digest(path,'sha1')})
    write(stage/'SHA256SUMS.json',records)
    path=stage/'SHA256SUMS.json'
    records.append({'path':path.name,'size':path.stat().st_size,
                    'sha256':digest(path,'sha256'),'git_blob_sha1':digest(path,'sha1')})
    from huggingface_hub import HfApi
    api=HfApi(token=credentials()[0])
    if not (output/'upload_verified.json').is_file():
        api.create_repo(repo_id=args.repo,repo_type='model',private=False,exist_ok=True)
        if api.model_info(args.repo).private:raise RuntimeError('Existing repository is private')
        api.upload_folder(repo_id=args.repo,repo_type='model',folder_path=stage,
            ignore_patterns=['.cache/**','**/__pycache__/**'],
            commit_message='Publish final and best resumable 50k GR00T+SF checkpoints')
        revision=verify_remote(api,args.repo,records)
        write(output/'upload_verified.json',{'repo':args.repo,'revision':revision,'public':True,
            'verified_files':len(records),'verification':'Remote sizes and LFS SHA256/Git blob IDs match'})
    # Clean only local copies owned by this experiment, after a verified public upload.
    removed=[]
    for task in TASKS:
        archive=HERO/'data/taskset_786_790_864_866/raw_download'/task/'dataset.zip'
        receipt=json.loads((HERO/'data/taskset_786_790_864_866/raw_download'/f'{task}_extraction_receipt.json').read_text())
        if archive.exists():
            if digest(archive,'sha256')!=receipt['archive_sha256']:
                raise RuntimeError(f'Archive checksum changed: {task}')
            if not (HERO/'data/taskset_786_790_864_866/raw'/task).is_dir():
                raise RuntimeError(f'Raw extraction absent: {task}')
            archive.unlink();removed.append(str(archive))
    retained={Path(complete[key]).resolve() for key in ('final','best')}
    for checkpoint in output.glob('checkpoint-*'):
        if checkpoint.is_dir() and checkpoint.name.split('-')[-1].isdigit() and checkpoint.resolve() not in retained:
            if checkpoint.is_symlink() or not (checkpoint/'complete.json').is_file():
                raise RuntimeError(f'Unsafe cleanup target: {checkpoint}')
            shutil.rmtree(checkpoint);removed.append(str(checkpoint))
    if stage.is_symlink() or stage.parent!=output:raise RuntimeError('Unsafe publication stage')
    shutil.rmtree(stage);removed.append(str(stage))
    write(output/'cleanup_complete.json',{'removed':removed,
        'preserved':'raw MCAP, converted/prepared dataset, final+best checkpoints, local models/runtime, logs and other runs'})
    print('UPLOAD_AND_CLEANUP_COMPLETE',args.repo,flush=True)

if __name__=='__main__':main()
