"""Publish verified 100k SF milestones and clean only redundant local files."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from common import HERO,CODE,DATA,credentials,write
from milestone import MILESTONES, validate as validate_milestone, validate_all as validate_milestones
from extend_100k import ensure as ensure_100k, valid_checkpoint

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

def cleanup_verified(output,complete,repo):
    stage=output/'public_package'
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
    continuation_resume=output/'continuation_resume'
    if continuation_resume.is_dir():
        if continuation_resume.is_symlink() or continuation_resume.parent!=output:
            raise RuntimeError(f'Unsafe continuation resume target: {continuation_resume}')
        shutil.rmtree(continuation_resume);removed.append(str(continuation_resume))
    safety_resume=output/'safety_resume'
    if safety_resume.exists() or safety_resume.is_symlink():
        if safety_resume.is_symlink() or not safety_resume.is_dir() or safety_resume.parent!=output:
            raise RuntimeError(f'Unsafe safety-resume cleanup target: {safety_resume}')
        final=output/'checkpoint-100000'
        if Path(complete['final'])!=final or not valid_checkpoint(final,expected_step=100000):
            raise RuntimeError('Complete 100k checkpoint required before safety-resume cleanup')
        from safety_snapshot import open_watcher_lock, validate_alias
        with open_watcher_lock(safety_resume) as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            for child in safety_resume.iterdir():
                if child.name=='.watcher.lock':
                    continue
                validate_alias(child,output)
            shutil.rmtree(safety_resume);removed.append(str(safety_resume))
    write(output/'cleanup_complete.json',{'removed':removed,'smoke_summaries':smoke_summaries,
        'uploaded_milestone_steps':list(MILESTONES),
        'preserved':'raw MCAP, converted/prepared dataset, final+best checkpoints, 44k/74k recovery_archive pending approval, local models/runtime, logs and other runs'})
    print('UPLOAD_AND_CLEANUP_COMPLETE',repo,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repo',required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    legacy_repo='Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-Unified-SF-50k-20261029'
    target_repo='Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-Unified-SF-100k-20261029'
    if args.repo == legacy_repo:
        args.repo = target_repo  # The already-running 50k shell passes its original name.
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
    ensure_100k(output)
    complete=json.loads((output/'training_complete.json').read_text())
    if complete['steps']!=100000 or complete['smoke']:
        raise RuntimeError('100k SF training not complete')
    milestones=validate_milestones(output, spatial_forcing=True)
    sys.path.insert(0,str(HERO))
    from milestone_uploader import upload_one
    from huggingface_hub import HfApi
    api=HfApi(token=credentials()[0])
    for step in MILESTONES:
        upload_one(api,args.repo,output,step,
            lambda path,*,step: validate_milestone(path,step=step,spatial_forcing=True))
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
                  'recipe.json','dataset_receipt.json','inference_contract.json','sf_projector.pt','complete.json')
        if any(not (source/name).is_file() for name in required):raise RuntimeError('Resume bundle incomplete')
        for path in source.iterdir():
            if path.is_file() and path.suffix in ('.json','.safetensors','.pt','.pth','.bin','.txt','.model'):
                destination=target/path.name
                if not destination.exists():os.link(path,destination)
    reproduction=stage/'reproduction/taskset_786_790_864_866_unified'
    reproduction.mkdir(parents=True,exist_ok=True)
    for name in ('train.py','sf.py','modality.py','prepare.py','validate_prepared.py','common.py','convert_all.py','run_pipeline.sh','milestone.py','watch_20k_40k.py','extend_100k.py','recover_44_to_100k.sh','batch_resume.py','safety_snapshot.py','tuning_hold_then_resume.sh'):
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
                 'continuation_status.json','continuation_alias_released.json','space_recovery.json','recovery_rewind.json',
                 'performance_tuning_decision.json','batch_runtime_verified.json',
                 'incomplete_checkpoint_recovery.json',
                 *(f'milestone_{step}.json' for step in MILESTONES)):
        path=output/name
        if path.is_file():shutil.copy2(path,stage/name)
    safety_resume=output/'safety_resume'
    if safety_resume.is_dir() and not safety_resume.is_symlink():
        from safety_snapshot import validate_alias
        snapshot_notes=[]
        for alias in safety_resume.glob('checkpoint-*'):
            validate_alias(alias,output)
            snapshot_notes.append(json.loads((alias/'safety_snapshot.json').read_text()))
        if snapshot_notes:
            write(stage/'safety_snapshot_receipt.json',{
                'mode':'independent_hardlink_checkpoint_rotation_guard',
                'snapshots_present_at_publication':sorted(snapshot_notes,key=lambda item:item['step'])})
    upload_receipts=stage/'milestone_upload_receipts'
    upload_receipts.mkdir(exist_ok=True)
    for step in MILESTONES:
        shutil.copy2(output/'milestone_uploads'/f'step_{step}.json',upload_receipts/f'step_{step}.json')
    shutil.copy2(DATA/'receipt.json',stage/'dataset_receipt.json')
    extension_plan=output.parent/'extension_plan.json'
    if extension_plan.is_file():shutil.copy2(extension_plan,stage/'extension_plan.json')
    recipe=json.loads((output/'recipe.json').read_text())
    transition=recipe.get('batch_transition')
    batch_note=(f"At step {transition['step']:,}, microbatch changed from "
                f"{transition['old_micro_batch']} to {transition['new_micro_batch']} "
                f"and gradient accumulation from {transition['old_gradient_accumulation_steps']} "
                f"to {transition['new_gradient_accumulation_steps']}; effective batch stayed "
                f"{transition['effective_batch']}. The original checkpoint was preserved.\n") if transition else ''
    readme=f'''---
library_name: transformers
pipeline_tag: robotics
base_model: nvidia/GR00T-N1.7-3B
tags: [gr00t, gr00t-n1.7, spatial-forcing, lerobot, robotics]
---
# GR00T N1.7 Paper Towel Roll on Holder, unified full-task instruction with Spatial Forcing

Fine-tuned for 100,000 optimizer steps on Tasks 786, 790, 864 and 866.
The live first phase completed at 50,000 steps; training resumed from its full
optimizer/model/RNG checkpoint for a second 50,000-step cosine phase with 2,500
warmup steps and half the original peak learning rates.
{batch_note}The four source MCAP groups were converted to LeRobot v2.1 at 15 fps and composed
with whole-original-recording train/validation splits. Every frame uses the same
full-task instruction. Former subtask boundaries are not separate training targets;
24-step action windows may cross them when the original recording is continuous.
Windows never cross source recording gaps over 0.2 seconds. See dataset_receipt.json
for counts, exclusions, fingerprints, and the exact split.

Input cameras, in order: cam_left_head, cam_left_wrist, cam_right_wrist.
State and action: absolute right-arm 7 joints plus right gripper, 8D. The physically
fixed left arm is excluded from both state and action. A single full-task instruction
conditions the entire trajectory; deployment supplies that same instruction throughout.

Spatial Forcing used a frozen facebook/VGGT-1B aggregator at 224px on the same
three augmented views, aligning Qwen decoder layer {recipe['sf_student_layer']} image tokens
with interpolated VGGT spatial patches through a trainable projection MLP and
cosine loss. The coefficient was {recipe['sf_alpha']} with a 2,000-step ramp. The teacher
and projector are training-only. The student checkpoint has no teacher dependency
at inference. The projector is saved separately for exact resume.

`step_20000/`, `step_40000/`, `step_60000/`, and `step_100000/`
are uploaded individually as soon as each complete checkpoint appears.
`milestone_upload_receipts/` records the verified remote file hashes.
`final/` is step 100,000;
`best_validation/` minimizes fixed held-out action loss, excluding the SF loss.
Every directory contains the full model, processor, statistics, optimizer,
scheduler, RNG, trainer state, SF projector, and recipe. Validation loss is an
offline proxy, not evidence of powered-robot success.
The training-side safety watcher preserved one verified hardlink checkpoint
across checkpoint rotation; its code and final receipt are in `reproduction/`
and `safety_snapshot_receipt.json` when a watcher was active.

## Resume

Restore a matching GR00T runtime and the exact dataset described by the receipt.
The official facebook/VGGT-1B model.pt must be restored under
`hero/models/VGGT-1B/model.pt`; its SHA-256 is in recipe.json. Restore the official
VGGT source under `hero/third_party/vggt` and the local GR00T patch in
`reproduction/` if supplied. Do not use VGGT or the projector for robot inference.
Restore official Cosmos-Reason2-2B tokenizer/image-processor assets under
`hero/models/Cosmos-Reason2-2B` to match the local training runtime.
Download the milestone directories plus final/ and best_validation/ to retain all requested snapshots.

```bash
source /path/to/hero/site.sh
export HERO_TRAIN_DATASET=/path/to/hero/data/taskset_786_790_864_866/prepared_unified
"$PYTHON_BIN" -B /path/to/hero/taskset_786_790_864_866_unified/train.py \\
  --output /path/to/hero/groot_workspace/checkpoints/new_resumed_run/training \\
  --resume /path/to/downloaded/final --max-steps 120000 \\
  --micro-batch {recipe['micro_batch']} --effective-batch {recipe['effective_batch']} --workers 0
```

`max-steps` is a total-step target. Further extension needs a deliberate
new learning-rate schedule. Native iterable sampling reseeds on resume, so sample
order is not bitwise replayed. No raw data, secret, signed URL, or robot-actuation
program is included.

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
            commit_message='Publish full 100k GR00T+SF milestone and final/best checkpoints')
        revision=verify_remote(api,args.repo,records)
        write(output/'upload_verified.json',{'repo':args.repo,'revision':revision,'public':True,
            'verified_files':len(records),'verification':'Remote sizes and LFS SHA256/Git blob IDs match',
            'steps':100000,'milestone_steps':list(MILESTONES)})
    cleanup_verified(output,complete,args.repo)

if __name__=='__main__':main()
