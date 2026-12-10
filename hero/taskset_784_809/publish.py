"""Publish verified final+best resumable checkpoints, then clean only owned scratch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from common import HERO, CODE, DATA, credentials, write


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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repo",required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(HERO) or not args.repo.startswith("Dongkkka/"):
        raise ValueError("Unexpected output/repository")
    complete=json.loads((output/"training_complete.json").read_text())
    if complete["smoke"] or complete["steps"]!=50000:
        raise RuntimeError("Only completed 50,000-step training can be published")
    token,_=credentials()
    from huggingface_hub import HfApi
    api=HfApi(token=token)
    stage=output/"public_package"
    stage.mkdir(exist_ok=True)
    allowed_suffixes={".json",".safetensors",".pt",".pth",".bin",".model",".txt",".npz"}
    for name,key in [("final","final"),("best_validation","best")]:
        source=Path(complete[key]).resolve()
        if not source.is_relative_to(HERO):raise ValueError("Checkpoint outside hero")
        required=["optimizer.pt","scheduler.pt","rng_state.pth","trainer_state.json","config.json",
            "processor_config.json","statistics.json","embodiment_id.json","recipe.json","inference_contract.json","dataset_receipt.json"]
        if any(not (source/f).is_file() for f in required):raise RuntimeError("Incomplete checkpoint package")
        destination=stage/name;destination.mkdir(exist_ok=True)
        for path in source.iterdir():
            if path.is_file() and path.suffix in allowed_suffixes:
                target=destination/path.name
                if not target.exists():os.link(path,target)
    reproduction=stage/"reproduction"
    for dirname,source,names in [
        ("taskset_784_809",CODE,[p.name for p in CODE.iterdir() if p.suffix in ['.py','.sh']]),
        ("holder_adaptation",CODE/"holder_adaptation" if (CODE/"holder_adaptation").exists() else HERO/"holder_adaptation",["extensions.py"]),
        ("groot_workspace",HERO/"groot_workspace",["hero_env.sh"])]:
        dst=reproduction/dirname;dst.mkdir(parents=True,exist_ok=True)
        for name in names:shutil.copy2(source/name,dst/name)
    shutil.copy2(HERO/"site.sh",reproduction/"site.sh")
    for name in ["recipe.json","validation_selector.json","validation_history.jsonl","training_complete.json","wandb_run.json"]:
        shutil.copy2(output/name,stage/name)
    shutil.copy2(DATA/"receipt.json",stage/"dataset_receipt.json")
    shutil.copy2(DATA/"decode_validation.json",stage/"decode_validation.json")
    shutil.copy2(DATA/'full_video_frame_inventory.json',stage/'full_video_frame_inventory.json')
    shutil.copy2(output.parent/'source_files_sha256.json',stage/'source_files_sha256.json')
    previous_sources=output.parent/'source_files_sha256_before_recovery.json'
    if previous_sources.exists():shutil.copy2(previous_sources,stage/previous_sources.name)
    quality=DATA/'data_quality_report.json'
    shutil.copy2(quality if quality.exists() else HERO/'taskset_784_809/data_quality_report.json',stage/'data_quality_report.json')
    transition=output/'dataset_transition.json'
    if transition.exists():
        for name in ('dataset_transition.json','recipe_before_recovery.json','validation_selector_before_recovery.json'):
            shutil.copy2(output/name,stage/name)
        for name in ('recovery_receipt.json','recovery/audit.json'):
            source=HERO/'data/taskset_784_809/recovered_809'/name
            dst=stage/'dataset_recovery'/name
            dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dst)
        original=output.parent/'code'
        if original.exists() and original!=CODE:
            previous=reproduction/'pre_recovery_code';previous.mkdir(exist_ok=True)
            for path in original.iterdir():
                if path.is_file() and path.suffix in ('.py','.sh','.patch','.txt'):
                    shutil.copy2(path,previous/path.name)
    frozen_patch=CODE/'gr00t_local_changes.patch'
    (reproduction/"gr00t_local_changes.patch").write_bytes(frozen_patch.read_bytes() if frozen_patch.exists() else subprocess.check_output(
        ["git","-C",str(HERO/"Isaac-GR00T"),"diff","--binary","HEAD"]))
    frozen_requirements=CODE/'requirements.txt'
    requirements=frozen_requirements.read_text() if frozen_requirements.exists() else subprocess.check_output([os.sys.executable,"-m","pip","freeze"],text=True)
    (reproduction/"requirements.txt").write_text(requirements)
    readme="""---
library_name: transformers
pipeline_tag: robotics
tags:
- gr00t
- gr00t-n1.7
- lerobot
- robotics
base_model: nvidia/GR00T-N1.7-3B
---
# GR00T N1.7 paper towel holder insertion

Trained for **50,000 optimizer steps** on Tasks 784, 789, 790, 808, 809.
Task809's post-deletion video/numeric mismatch is quarantined: only its raw episodes0-19
are used. The remaining four sources are included after validation. See dataset_receipt.json
for the exact selection and source identities; original source files are preserved locally.
LeRobot v2.1, 15Hz absolute right-arm joint7+gripper commands, **24 valid actions per chunk (1.6s)**.
The pretrained network retains padded capacity 40x132; saved processor/modality selects the24x8 contract.
Ordered cameras: left head, left wrist, right wrist. State: right arm7+gripper only (8D).
The left arm is physically fixed and excluded from both state and action. No head/lift/base actions.
Language: current subtask instruction (align+insert; release+settle; retreat), using native sub_task spans.
At inference, provide the matching current subtask instruction. A separate robot-side supervisor/operator
must decide when to switch subtasks; this training does not add a phase classifier or actuate a robot.
Training establishes15Hz target timing; robot-side publishing must separately enforce15Hz.

`final/` is the final step50,000 model. `best_validation/` minimizes deterministic held-out masked
normalized flow-matching loss over the fixed validation windows. This proxy is **not robot task success**.
Both folders contain complete model+processor, normalization, optimizer, scheduler, RNG, trainer state,
and recipe/data lineage. Held-out episodes are excluded from training and statistics. Exact recordings
are deduplicated before the split. Dataset payloads and credentials are not published here.

## Resume

Use the pinned GR00T commit in recipe.json and apply reproduction/gr00t_local_changes.patch.
Restore reproduction/taskset_784_809, holder_adaptation/extensions.py, site.sh and groot_workspace/hero_env.sh
under a private hero workspace. Restore the exact prepared train/validation data matching dataset_receipt.json,
and local Cosmos-Reason2-2B tokenizer/processor assets. Install the recorded requirements into a private environment.
Download the complete checkpoint folders, not just the weights. When resuming final/,
also download best_validation/ alongside it to retain the historical best checkpoint.

```bash
source /path/to/hero/site.sh
export HERO_TRAIN_DATASET=/path/to/hero/data/taskset_784_809/prepared_validated
"$PYTHON_BIN" /path/to/hero/taskset_784_809/train.py \\
  --output /path/to/hero/groot_workspace/checkpoints/resumed_run \\
  --resume /path/to/downloaded/best_validation \\
  --max-steps 50000 --micro-batch 4 --effective-batch 32
```

`max_steps` is the total target, not additional steps. To extend beyond50k, explicitly choose a new total
and review the changed cosine schedule; an original completed schedule has already decayed its LR.
Native iterable data loading reseeds on resume: optimizer/scheduler/RNG are restored, but the precise
prefetched sample order is not reproduced bit for bit. All new artifacts/caches stay under the private hero root.
Model execution on a robot was not performed or validated by this training job.
"""
    # Resolve portable default microbatch to the actual recorded run.
    micro=json.loads((output/"recipe.json").read_text())["micro_batch"]
    if transition.exists():
        changed=json.loads(transition.read_text())
        readme=readme.replace("Task809's post-deletion video/numeric mismatch is quarantined: only its raw episodes0-19\nare used. The remaining four sources are included after validation. See dataset_receipt.json\nfor the exact selection and source identities; original source files are preserved locally.",
            f"Training resumed at optimizer step{changed['checkpoint_step']} with repaired Task809. "
            "The expanded input contains all98 recoverable809 episodes: raw numeric0-19 and21-98; "
            "raw numeric20/original recording21 has no remaining video and is omitted. "
            "The four other sources are retained. Original377 train/42 validation members and normalization are preserved; "
            "70 newly recovered recordings enter training and8 enter secondary validation (447/50 total). "
            "See dataset_transition.json and dataset_recovery for mapping, full decode validation and source identities.")
        readme=readme.replace("normalized flow-matching loss over the fixed validation windows.",
            "normalized flow-matching loss over the original42 held-out episodes/126 fixed windows, "
            "unchanged across the transition. Expanded50-episode/150-window and recovered809 losses are logged separately. "
            "A best checkpoint may predate the transition; its own recipe.json and dataset_receipt.json identify its training input.")
        readme=readme.replace("/prepared_validated","/prepared_recovered")
        readme=readme.replace("## Resume\n", "## Resume\n\nThe root recipe/dataset receipt describes the final phase. Always match the selected checkpoint's own "
            "recipe and dataset receipt. A pre-transition best may require the original prepared_validated input instead of "
            "prepared_recovered. Changing dataset identities requires an explicit validated --dataset-transition receipt.\n\n")
        # The example resumes the final-phase dataset with its matching final checkpoint.
        readme=readme.replace("--resume /path/to/downloaded/best_validation", "--resume /path/to/downloaded/final")
    (stage/"README.md").write_text(readme.replace("--micro-batch 4",f"--micro-batch {micro}"))
    records=[]
    for path in sorted(stage.rglob("*")):
        if path.is_file() and path.name!="SHA256SUMS.json" and not any(part.startswith('.') for part in path.relative_to(stage).parts):
            records.append({"path":str(path.relative_to(stage)),"size":path.stat().st_size,
                "sha256":sha256(path),"git_blob_sha1":git_blob(path)})
    write(stage/"SHA256SUMS.json",records)
    sums=stage/"SHA256SUMS.json"
    records.append({"path":sums.name,"size":sums.stat().st_size,"sha256":sha256(sums),"git_blob_sha1":git_blob(sums)})
    # Never replace an unrelated existing repository; unique run names are used.
    publication=output/"publication_attempt.json"
    if not publication.exists():
        reservation=output.parent/'publication_target.json'
        if reservation.exists():
            if json.loads(reservation.read_text())['repo']!=args.repo:raise RuntimeError('Reserved repository differs')
            if api.model_info(args.repo).private:raise RuntimeError('Reserved repository is not public')
        else:
            api.create_repo(args.repo,repo_type="model",private=False,exist_ok=False)
        write(publication,{"repo":args.repo})
    elif json.loads(publication.read_text())["repo"]!=args.repo:
        raise RuntimeError("Publication retry repository differs")
    api.upload_folder(repo_id=args.repo,folder_path=stage,repo_type="model",ignore_patterns=['.cache/**','**/__pycache__/**'],commit_message="Final and best validation resumable GR00T checkpoints")
    revision=verify_remote(api,args.repo,"main",records)
    write(output/"upload_verified.json",{"repo":args.repo,"revision":revision,"public":True,
        "verified_files":len(records),"verification":"Every remote size and LFS SHA256 or Git blob SHA1 matches local contents"})
    # Cleanup is gated on complete remote verification and restricted to this request's scratch.
    cleaned=[]
    # Keep one verified original MCAP archive: a model upload is not a raw-data backup.
    mcap_archive=HERO/'downloads/taskset_784_809/808_dataset.zip'
    mcap_receipt=json.loads((HERO/'downloads/taskset_784_809/808_extraction_receipt.json').read_text())
    if not mcap_archive.is_file() or sha256(mcap_archive)!=mcap_receipt['archive_sha256']:
        raise RuntimeError('Preserve expanded MCAP: its original archive backup is absent or differs')
    paths=[p for p in (HERO/"downloads/taskset_784_809").glob('*_dataset.zip') if p.name!='808_dataset.zip']
    paths += [HERO/"data/taskset_784_809/raw/808",HERO/"data/taskset_784_809/converted_808_failed_encoder",stage]
    plan=output.parent/'pipeline_plan.json'
    if plan.exists():
        for name in json.loads(plan.read_text()).get('smoke_outputs',[]):
            p=Path(name)
            if p.parent!=HERO/'groot_workspace/checkpoints/taskset_784_809' or not p.name.startswith('smoke_'):
                raise RuntimeError('Unexpected smoke cleanup path')
            if p.is_dir() and json.loads((p/'training_complete.json').read_text())['smoke']:
                paths.append(p)
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(HERO):raise RuntimeError("Unexpected cleanup path")
        if path.is_file():path.unlink();cleaned.append(str(path))
        elif path.is_dir():shutil.rmtree(path);cleaned.append(str(path))
    write(output/"cleanup_complete.json",{"removed":cleaned,"preserved":"verified original808 MCAP ZIP backup, prepared training data, converted808, other raw LeRobot sources, final+best local checkpoints, all code and logs"})
    print("UPLOAD_VERIFIED",args.repo,revision,flush=True)


if __name__=="__main__":main()
