"""Publish verified 100k two-view GR00T milestones and clean redundant files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from common import HERO,CODE,DATA,credentials,write
from milestone import MILESTONES, validate as validate_milestone, validate_all as validate_milestones

TASKS=('787','788','799','803')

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

def cleanup_verified(output,complete,repo):
    stage=output/'public_package'
    # Clean only local copies owned by this experiment, after a verified public upload.
    removed=[]
    for task in TASKS:
        archive=CODE/'raw_download'/f'{task}_dataset.zip'
        receipt=json.loads((CODE/'raw_download'/f'{task}_extraction_receipt.json').read_text())
        if archive.exists():
            if digest(archive,'sha256')!=receipt['archive_sha256']:
                raise RuntimeError(f'Archive checksum changed: {task}')
            if not (HERO/'data/taskset_787_788_799_803/raw'/task).is_dir():
                raise RuntimeError(f'Raw extraction absent: {task}')
            archive.unlink();removed.append(str(archive))
    retained={Path(complete[key]).resolve() for key in ('final','best')}
    for checkpoint in output.glob('checkpoint-*'):
        if checkpoint.is_dir() and checkpoint.name.split('-')[-1].isdigit() and checkpoint.resolve() not in retained:
            if checkpoint.is_symlink() or checkpoint.parent!=output:
                raise RuntimeError(f'Unsafe cleanup target: {checkpoint}')
            shutil.rmtree(checkpoint);removed.append(str(checkpoint))
    smoke_summaries = {}
    for name, expected_steps in (('smoke', 2), ('smoke_resume', 3)):
        smoke = output.parent/name
        if smoke.exists():
            if smoke.is_symlink() or smoke.parent != output.parent:
                raise RuntimeError(f'Unsafe smoke cleanup target: {smoke}')
            summary_path=smoke/'training_complete.json'
            if summary_path.is_file():
                summary=json.loads(summary_path.read_text())
                if summary['steps'] != expected_steps or summary['smoke'] is not True:
                    raise RuntimeError(f'Unexpected smoke evidence: {smoke}')
                smoke_summaries[name]=summary
            else:
                smoke_summaries[name]={'status':'incomplete_previous_cleanup'}
            shutil.rmtree(smoke);removed.append(str(smoke))
    if stage.exists():
        if stage.is_symlink() or stage.parent!=output:raise RuntimeError('Unsafe publication stage')
        shutil.rmtree(stage);removed.append(str(stage))
    for step in MILESTONES:
        milestone=output/f'milestones/step_{step}'
        if not milestone.exists():continue
        if milestone.is_symlink() or milestone.parent != output/'milestones':
            raise RuntimeError(f'Unsafe milestone cleanup target: {milestone}')
        shutil.rmtree(milestone);removed.append(str(milestone))
    write(output/'cleanup_complete.json',{'removed':removed,'smoke_summaries':smoke_summaries,
        'uploaded_milestone_steps':list(MILESTONES),
        'preserved':'raw LeRobot and prepared dataset, final+best checkpoints, local models/runtime, logs and other runs'})
    print('UPLOAD_AND_CLEANUP_COMPLETE',repo,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repo',required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    target_repo='Dongkkka/GR00T-N1.7-EmptyPaperTowel-Core-787-788-799-803-TwoView-100k-20261029'
    if not output.is_relative_to(HERO) or args.repo != target_repo:
        raise ValueError('Wrong output or owner')
    receipt_path=output/'upload_verified.json'
    if receipt_path.is_file():
        receipt=json.loads(receipt_path.read_text())
        if (receipt.get('repo')==args.repo and receipt.get('public') is True
                and receipt.get('revision') and receipt.get('verified_files',0)>0
                and receipt.get('steps')==100000
                and receipt.get('milestone_steps')==list(MILESTONES)):
            complete=json.loads((output/'training_complete.json').read_text())
            if complete['steps']!=100000:raise RuntimeError('Upload receipt without 100k training')
            if not (output/'cleanup_complete.json').is_file():
                cleanup_verified(output,complete,args.repo)
            return
    complete=json.loads((output/'training_complete.json').read_text())
    if complete['steps']!=100000 or complete['smoke']:
        raise RuntimeError('100k two-view training not complete')
    milestones=validate_milestones(output)
    sys.path.insert(0,str(HERO))
    from milestone_uploader import upload_one
    from huggingface_hub import HfApi
    api=HfApi(token=credentials()[0])
    for step in MILESTONES:
        upload_one(api,args.repo,output,step,
            lambda path,*,step: validate_milestone(path,step=step,spatial_forcing=False))
    stage=output/'public_package'
    stage.mkdir(exist_ok=True)
    sources=[('final',Path(complete['final']).resolve()),
             ('best_validation',Path(complete['best']).resolve())]
    for label,source in sources:
        if label in ('final','best_validation') and source.parent!=output:
            raise RuntimeError(f'Unexpected final/best source: {source}')
        if not (source/'complete.json').is_file():
            raise RuntimeError(f'Incomplete source checkpoint: {source}')
        target=stage/label; target.mkdir(exist_ok=True)
        required=('config.json','model.safetensors.index.json','processor_config.json','statistics.json',
                  'embodiment_id.json','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json',
                  'recipe.json','dataset_receipt.json','inference_contract.json','complete.json')
        if any(not (source/name).is_file() for name in required):raise RuntimeError('Resume bundle incomplete')
        for path in source.iterdir():
            if path.is_file() and path.suffix in ('.json','.safetensors','.pt','.pth','.bin','.txt','.model'):
                destination=target/path.name
                if not destination.exists():os.link(path,destination)
    reproduction=stage/'reproduction/taskset_787_788_799_803'
    reproduction.mkdir(parents=True,exist_ok=True)
    for name in ('train.py','modality.py','prepare.py','validate_prepared.py','common.py','fetch.py','run_pipeline.sh','queued_run.py','run_queued.sh','recovery.py','milestone.py'):
        shutil.copy2(CODE/name,reproduction/name)
    for group,source,names in [('holder_adaptation',HERO/'holder_adaptation',['extensions.py']),
                               ('groot_workspace',HERO/'groot_workspace',['hero_env.sh'])]:
        destination=stage/'reproduction'/group;destination.mkdir(parents=True,exist_ok=True)
        for name in names:shutil.copy2(source/name,destination/name)
    shutil.copy2(HERO/'site.sh',stage/'reproduction/site.sh')
    shutil.copy2(HERO/'milestone_uploader.py',stage/'reproduction/milestone_uploader.py')
    local=output.parent/'code'
    if (local/'gr00t_local_changes.patch').is_file():
        shutil.copy2(local/'gr00t_local_changes.patch',stage/'reproduction/gr00t_local_changes.patch')
    if (local/'requirements.txt').is_file():
        shutil.copy2(local/'requirements.txt',stage/'reproduction/requirements.txt')
    for name in ('recipe.json','inference_contract.json','validation_selector.json',
                 'validation_history.jsonl','training_complete.json','wandb_run.json',
                 *(f'milestone_{step}.json' for step in MILESTONES)):
        path=output/name
        if path.is_file():shutil.copy2(path,stage/name)
    upload_receipts=stage/'milestone_upload_receipts'
    upload_receipts.mkdir(exist_ok=True)
    for step in MILESTONES:
        shutil.copy2(output/'milestone_uploads'/f'step_{step}.json',upload_receipts/f'step_{step}.json')
    shutil.copy2(DATA/'receipt.json',stage/'dataset_receipt.json')
    for name in ('smoke_verified.json', 'queue_plan.json'):
        source = output.parent/name
        if source.is_file(): shutil.copy2(source,stage/name)
    recipe=json.loads((output/'recipe.json').read_text())
    readme=f'''---
library_name: transformers
pipeline_tag: robotics
base_model: nvidia/GR00T-N1.7-3B
tags: [gr00t, gr00t-n1.7, lerobot, robotics]
---
# GR00T N1.7 empty paper towel core extraction, two-view full-task fine-tuning

Fine-tuned for 100,000 optimizer steps on LeRobot v2.1 Tasks 787, 788, 799 and 803
at 15 fps, with 24 absolute right-arm action targets per prediction. The same
instruction conditions every frame: "Remove the empty paper towel core from the
holder and keep holding it." Source subtask prompts were not used. The 24-step
training windows do not cross source segment joins because the converted v2.1
files do not retain original inter-segment timing. The full recording is kept as
one language task. See dataset_receipt.json for exact source/split lineage.

Observation images, in order: cam_left_head, cam_right_wrist. Observation state:
right arm joints 1-7 and right gripper only, 8D. Output: the same right-arm 8D
absolute joint/gripper action. Left wrist images and left arm state/actions are
not model inputs or outputs. The physical left arm must be managed separately.

The frozen base is GR00T N1.7; vision blocks 20-23 plus the merger, projector,
action head, and diffusion model are fine-tuned. The LLM is frozen. This run has
no Spatial Forcing teacher or auxiliary loss. Best validation minimizes fixed
held-out action loss; offline loss does not establish robot task success.

`step_20000/`, `step_40000/`, `step_60000/`, and `step_100000/`
are uploaded individually as soon as each complete checkpoint appears.
`milestone_upload_receipts/` records the verified remote file hashes.
`final/` is step 100,000;
`best_validation/` is the lowest-loss checkpoint. Every directory contains the
complete model, processor/statistics, optimizer, scheduler, RNG, trainer state,
data receipt and inference contract. `reproduction/` contains experiment code.

## Resume

Restore the matching GR00T runtime, dataset described by dataset_receipt.json,
Cosmos-Reason2-2B tokenizer/image assets, and any local patch under reproduction/.
Keep all milestone directories plus final/ and best_validation/ to preserve the requested snapshots.
The base model and tokenizer may be redownloaded from their official repositories.

```bash
source /path/to/hero/site.sh
"$PYTHON_BIN" -B /path/to/hero/taskset_787_788_799_803/train.py \\
  --output /path/to/hero/groot_workspace/checkpoints/new_continuation/training \\
  --resume /path/to/downloaded/final --max-steps 120000 \\
  --micro-batch {recipe['micro_batch']} --effective-batch {recipe['effective_batch']} --workers 0
```

`max-steps` is a total optimizer-step target. Extending it changes the cosine
schedule. The native iterable data sampler reseeds on resume, so sample order
is not bitwise replayed. No credentials, signed URLs, or robot command program
are included.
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
    prior_upload=output/'upload_verified.json'
    prior=json.loads(prior_upload.read_text()) if prior_upload.is_file() else {}
    if (prior.get('repo') != args.repo or prior.get('public') is not True
            or not prior.get('revision') or prior.get('verified_files',0)<=0
            or prior.get('steps') != 100000
            or prior.get('milestone_steps') != list(MILESTONES)):
        api.create_repo(repo_id=args.repo,repo_type='model',private=False,exist_ok=True)
        if api.model_info(args.repo).private:raise RuntimeError('Existing repository is private')
        api.upload_folder(repo_id=args.repo,repo_type='model',folder_path=stage,
            ignore_patterns=['.cache/**','**/__pycache__/**'],
            commit_message='Publish full 100k two-view GR00T milestone and final/best checkpoints')
        revision=verify_remote(api,args.repo,records)
        write(output/'upload_verified.json',{'repo':args.repo,'revision':revision,'public':True,
            'verified_files':len(records),'verification':'Remote sizes and LFS SHA256/Git blob IDs match',
            'steps':100000,'milestone_steps':list(MILESTONES)})
    cleanup_verified(output,complete,args.repo)

if __name__=='__main__':main()
