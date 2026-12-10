import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from common import HERO,CODE,DATA,credentials,write

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024**2),b""):
            h.update(block)
    return h.hexdigest()


def git_blob(path):
    size=path.stat().st_size
    h=hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024**2),b""):
            h.update(block)
    return h.hexdigest()


def verify_remote(api,repo,revision,records):
    info=api.model_info(repo,revision=revision,files_metadata=True)
    if info.private:
        raise RuntimeError("Requested public repository is private")
    remote={s.rfilename:s for s in info.siblings}
    for record in records:
        item=remote.get(record["path"])
        if item is None or item.size!=record["size"]:
            raise RuntimeError(f"Remote size/path differs: {record['path']}")
        lfs=getattr(item,"lfs",None)
        if lfs:
            if getattr(lfs,"sha256",None)!=record["sha256"]:
                raise RuntimeError(f"Remote LFS SHA256 differs: {record['path']}")
        elif getattr(item,"blob_id",None)!=record["git_blob_sha1"]:
            raise RuntimeError(f"Remote Git blob SHA1 differs: {record['path']}")
    return info.sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--repo',required=True);args=p.parse_args()
    output=args.output.resolve();assert output.is_relative_to(HERO) and args.repo.startswith('Dongkkka/')
    complete=json.loads((output/'training_complete.json').read_text());assert complete['steps']==50000 and not complete['smoke']
    from huggingface_hub import HfApi
    api=HfApi(token=credentials()[0]);stage=output/'public_package';stage.mkdir(exist_ok=True)
    for label,key in [('final','final'),('best_validation','best')]:
        source=Path(complete[key]).resolve();assert source.parent==output
        required=['config.json','model.safetensors.index.json','processor_config.json','statistics.json','embodiment_id.json',
            'optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','recipe.json','dataset_receipt.json','inference_contract.json','complete.json']
        assert all((source/n).is_file() for n in required)
        target=stage/label;target.mkdir(exist_ok=True)
        for path in source.iterdir():
            if path.is_file() and path.suffix in ('.json','.safetensors','.pt','.pth','.bin','.txt','.model'):
                dest=target/path.name
                if not dest.exists():os.link(path,dest)
    reproduction=stage/'reproduction/taskset_762_824';reproduction.mkdir(parents=True,exist_ok=True)
    for path in CODE.iterdir():
        if path.is_file() and path.suffix in ('.py','.sh','.txt','.patch'):shutil.copy2(path,reproduction/path.name)
    for group,source,names in [('holder_adaptation',CODE/'holder_adaptation',['extensions.py']),('groot_workspace',HERO/'groot_workspace',['hero_env.sh'])]:
        dst=stage/'reproduction'/group;dst.mkdir(exist_ok=True)
        for name in names:shutil.copy2(source/name,dst/name)
    shutil.copy2(HERO/'site.sh',stage/'reproduction/site.sh')
    for name in ('recipe.json','inference_contract.json','validation_selector.json','validation_history.jsonl','training_complete.json','wandb_run.json'):
        shutil.copy2(output/name,stage/name)
    for name in ('receipt.json','decode_validation.json','full_video_frame_inventory.json','input_manifest.json'):
        shutil.copy2(DATA/name,stage/('dataset_receipt.json' if name=='receipt.json' else name))
    shutil.copy2(output.parent/'source_files_sha256.json',stage/'source_files_sha256.json')
    recipe=json.loads((output/'recipe.json').read_text())
    readme='''---
library_name: transformers
pipeline_tag: robotics
base_model: nvidia/GR00T-N1.7-3B
tags: [gr00t, gr00t-n1.7, robotics, lerobot]
---
# Paper towel holder: align above, release, settle, retreat

Fine-tuned for50,000 optimizer steps on Tasks762,773,821,822,824 from the local pinned NVIDIA GR00T N1.7 base.
Goal: align the roll hole3-5cm above the spindle without contact, open the right gripper, let the roll settle naturally, and retreat.
LeRobotv2.1;15Hz absolute right-arm7 joints+gripper (8D);24 valid action steps per chunk (1.6s).
The pretrained network retains padded capacity40x132; the saved processor masks/selects24x8.
Ordered input cameras: cam_left_head,cam_left_wrist,cam_right_wrist. State: arm_right8D only.
The left arm state and action are excluded because it is physically fixed in these demonstrations and inference.
The robot controller must maintain the same left pose and enforce the15Hz publishing rate.

Source language is preserved:762/773 use one full-sequence span,821/822/824 use three annotated phases.
Native language.sub_task conditioning is used, including the official half-horizon boundary overlap.
Provide either the learned full-sequence instruction or the matching annotated phase instruction as appropriate.
Phase selection for the three-phase convention is supplied externally; no phase classifier is trained.
See inference_contract.json and the dataset receipt for exact text, dimensions and mappings.

`final/` is step50,000. `best_validation/` minimizes fixed held-out masked normalized flow-matching loss.
Whole episodes are split by source, duplicate recording fingerprints are checked, and normalization uses training data only.
Three fixed windows are evaluated per held-out episode; single-span episodes sample early/middle/late windows.
Validation loss is an offline proxy; powered robot success and holder-layout generalization need separate evaluation.
Both checkpoint folders include all weights, processor, normalization, optimizer,scheduler,RNG and trainer state.

## Resume

Use the exact native commit in recipe.json and the supplied gr00t_local_changes.patch and requirements.txt.
For the base tokenizer/image-processor assets, restore the official nvidia/Cosmos-Reason2-2B repository
under hero/models/Cosmos-Reason2-2B. Additional local Cosmos asset files are not included in this package.
Restore reproduction/taskset_762_824 and the private hero runtime helpers; restore the exact selected dataset matching dataset_receipt.json.
Download final/ and best_validation/ together so the historical best remains available after relocation.

```bash
source /path/to/hero/site.sh
export HERO_TRAIN_DATASET=/path/to/hero/data/taskset_762_824/prepared
export CUDA_VISIBLE_DEVICES=YOUR_ASSIGNED_MIG_UUID
"$PYTHON_BIN" -B /path/to/hero/taskset_762_824/train.py \\
  --output /path/to/hero/groot_workspace/checkpoints/resumed_run \\
  --resume /path/to/downloaded/final --max-steps 100000 \\
  --micro-batch 2 --effective-batch 32 --workers 0
```

max_steps is the total optimizer target, so this example requests50,000 additional updates after step50,000.
The trainer recreates the cosine scheduler for the new100,000-step total and restores its saved progress;
this extends and changes the learning-rate schedule. Choose that extension deliberately before resuming.
The queued run itself stops at50,000; it never starts this continuation automatically.
Native iterable sampling reseeds on resume; prefetched sample order is not bitwise replayed.
Disk rotation retains best+latest complete bundles and removes the previous nonbest before a new write.
If a write is interrupted, the preserved complete best is the fallback. Incomplete bundles are never resumed.
No dataset payload, credentials, signed download links or robot actuation are included.
'''
    (stage/'README.md').write_text(readme)
    records=[]
    for path in sorted(stage.rglob('*')):
        if path.is_file() and path.name!='SHA256SUMS.json' and not any(x.startswith('.') for x in path.relative_to(stage).parts):
            records.append(dict(path=str(path.relative_to(stage)),size=path.stat().st_size,sha256=sha256(path),git_blob_sha1=git_blob(path)))
    write(stage/'SHA256SUMS.json',records)
    sums=stage/'SHA256SUMS.json';records.append(dict(path=sums.name,size=sums.stat().st_size,sha256=sha256(sums),git_blob_sha1=git_blob(sums)))
    target=json.loads((output.parent/'publication_target.json').read_text());assert target['repo']==args.repo
    assert not api.model_info(args.repo).private
    api.upload_folder(repo_id=args.repo,repo_type='model',folder_path=stage,ignore_patterns=['.cache/**','**/__pycache__/**'],commit_message='Final and best resumable50k GR00T checkpoints')
    revision=verify_remote(api,args.repo,'main',records)
    write(output/'upload_verified.json',dict(repo=args.repo,revision=revision,public=True,verified_files=len(records),verification='Every remote file size and LFS SHA256 or Git blob SHA1 matches local contents'))
    # Only this request's redundant ZIP downloads and staging links are disposable.
    removed=[]
    for task in ('762','773','821','822','824'):
        raw=HERO/'data/taskset_762_824/raw'/task;archive=HERO/f'downloads/taskset_762_824/{task}_dataset.zip'
        receipt=json.loads((HERO/f'downloads/taskset_762_824/{task}_extraction_receipt.json').read_text())
        assert (raw/'meta/info.json').is_file()
        if archive.exists():
            assert sha256(archive)==receipt['archive_sha256'];archive.unlink();removed.append(str(archive))
    retained={Path(complete[k]).resolve() for k in ('final','best')}
    for checkpoint in output.glob('checkpoint-*'):
        if checkpoint.is_dir() and checkpoint.name.split('-')[-1].isdigit() and checkpoint.resolve() not in retained:
            assert not checkpoint.is_symlink() and (checkpoint/'complete.json').exists()
            shutil.rmtree(checkpoint);removed.append(str(checkpoint))
    assert stage.parent==output and not stage.is_symlink();shutil.rmtree(stage);removed.append(str(stage))
    write(output/'cleanup_complete.json',dict(removed=removed,preserved='raw data, prepared hardlink view, final+best local checkpoints, all runtime/model assets, code/logs and all other projects/runs'))

if __name__=='__main__':main()


