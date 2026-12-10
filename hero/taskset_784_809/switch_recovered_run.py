"""Switch only this tmux-owned training tree after a complete periodic checkpoint.

Requires an explicit local plan and --execute. Other jobs, process groups and GPUs
are never signaled. PID identity is checked against /proc start time and ancestry.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from common import HERO,write


def read(path):return json.loads(Path(path).read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(pid):
    p=Path(f'/proc/{pid}')
    try:
        stat=p.joinpath('stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,ppid=int(stat[1]),state=stat[0],start=stat[19],
                    uid=p.stat().st_uid,comm=p.joinpath('comm').read_text().strip(),
                    cmd=p.joinpath('cmdline').read_bytes().split(b'\0'))
    except (FileNotFoundError,ProcessLookupError):return None


def descendants(root):
    pairs=[tuple(map(int,x.split())) for x in subprocess.check_output(['ps','-e','-o','pid=,ppid='],text=True).splitlines()]
    found={root}
    while True:
        new=found|{pid for pid,ppid in pairs if ppid in found}
        if new==found:return found
        found=new


def preflight(plan):
    root=Path(plan['run_root']);training=root/'training';data=Path(plan['new_dataset'])
    assert root.is_relative_to(HERO) and data.is_relative_to(HERO)
    assert digest(data/'receipt.json')==plan['new_dataset_receipt_sha256']
    assert digest(training/'recipe.json')==plan['old_recipe_sha256']
    assert read(training/'recipe.json')['dataset_receipt_sha256']==plan['old_dataset_receipt_sha256']
    assert read(data/'receipt.json')['previous_dataset_receipt_sha256']==plan['old_dataset_receipt_sha256']
    who=identity(plan['trainer_pid'])
    assert who and who['start']==plan['trainer_start'] and who['uid']==os.getuid()
    assert str(root/'code/train.py').encode() in who['cmd']
    assert str(training).encode() in who['cmd']
    assert plan['trainer_pid'] in descendants(plan['pane_pid'])
    assert who['ppid']==plan['pane_pid']
    assert not (training/'training_complete.json').exists()
    assert (Path(plan['code_snapshot'])/'run_pipeline.sh').is_file()
    for name,d in plan['frozen_normalization_sha256'].items():assert digest(data/'train/meta'/name)==d
    assert read(data/'receipt.json')['splits']['train']['episodes']==447
    assert read(data/'receipt.json')['splits']['validation']['episodes']==50
    return root,training,data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check',action='store_true');action.add_argument('--execute',action='store_true')
    args=parser.parse_args();plan=read(args.plan);root,training,data=preflight(plan)
    if args.check:
        print(json.dumps({'preflight':'passed','target_step':plan['target_checkpoint_step'],'trainer_pid':plan['trainer_pid'],'new_dataset':str(data)}));return
    status_path=root/'dataset_transition_status.json'
    write(status_path,dict(phase='waiting_for_complete_checkpoint',target_step=plan['target_checkpoint_step']))
    print('Waiting for complete checkpoint',plan['target_checkpoint_step'],flush=True)
    deadline=time.monotonic()+3600
    while True:
        live=identity(plan['trainer_pid'])
        assert live and live['start']==plan['trainer_start']
        status=read(training/'checkpoint_status.json')
        if status['step']>=plan['target_checkpoint_step']:break
        if time.monotonic()>deadline:raise TimeoutError('Original training kept running: checkpoint wait exceeded one hour')
        time.sleep(2)
    preflight(plan)
    checkpoint=Path(status['latest']);state=read(checkpoint/'trainer_state.json')
    assert checkpoint.parent==training and state['global_step']==status['step']
    for name in ['optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','config.json',
                 'processor_config.json','statistics.json','embodiment_id.json','recipe.json','dataset_receipt.json']:
        assert (checkpoint/name).is_file(),name
    for shard in set(read(checkpoint/'model.safetensors.index.json')['weight_map'].values()):
        assert (checkpoint/shard).stat().st_size>0
    assert (checkpoint/'optimizer.pt').stat().st_size>2**30
    assert (Path(status['best'])/'optimizer.pt').is_file()
    assert read(checkpoint/'recipe.json')['dataset_receipt_sha256']==plan['old_dataset_receipt_sha256']
    transition=dict(old_dataset=plan['old_dataset'],new_dataset=str(data),
        old_dataset_receipt_sha256=plan['old_dataset_receipt_sha256'],new_dataset_receipt_sha256=plan['new_dataset_receipt_sha256'],
        checkpoint_step=state['global_step'],checkpoint=str(checkpoint),
        old_split_membership_preserved=True,frozen_normalization_sha256=plan['frozen_normalization_sha256'],
        previous_train_episodes=377,train_episodes=447,previous_validation_episodes=42,validation_episodes=50,
        primary_validation_episodes=42,secondary_validation_episodes=8,
        primary_metric='Original42 held-out episodes/126 windows, fixed transforms/noise; best remains comparable',
        training_target_total_steps=50000,
        normalization='Original377 train-only statistics retained; all377 remain in expanded447 train split',
        switched_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat())
    for source,target in [('recipe.json','recipe_before_recovery.json'),('validation_selector.json','validation_selector_before_recovery.json')]:
        target=training/target
        if target.exists():raise RuntimeError('Transition backup already exists; inspect before retrying')
        target.write_bytes((training/source).read_bytes())
    write(training/'dataset_transition.json',transition)
    # Capture exact descendants while the verified trainer still owns them. Exclude
    # W&B service descendants; those close naturally on client disconnect.
    owned=descendants(plan['trainer_pid']);snapshots={p:identity(p) for p in owned}
    telemetry={p for p,s in snapshots.items() if s and s['comm']=='wandb-core'}
    for p in list(telemetry):telemetry|=descendants(p)
    print('Completed checkpoint',state['global_step'],'stopping only trainer tree rooted at',plan['trainer_pid'],flush=True)
    write(status_path,dict(phase='switching_complete_checkpoint',checkpoint_step=state['global_step'],trainer_pid=plan['trainer_pid']))
    before=identity(plan['trainer_pid'])
    assert before and before['start']==plan['trainer_start']
    os.kill(plan['trainer_pid'],signal.SIGTERM)
    time.sleep(2)
    for pid,saved in snapshots.items():
        if pid==plan['trainer_pid'] or pid in telemetry or not saved:continue
        live=identity(pid)
        if live and live['start']==saved['start'] and live['uid']==os.getuid() and live['state']!='Z':
            try:os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:pass  # A worker may already exit when its trainer disconnects.
    end=time.monotonic()+30
    while True:
        live=identity(plan['trainer_pid'])
        if live is None or live['state']=='Z':break
        if time.monotonic()>end:raise RuntimeError('Trainer did not exit; complete checkpoint preserved, no other process touched')
        time.sleep(1)
    end=time.monotonic()+30
    while True:
        dead=subprocess.check_output(['tmux','-S',plan['socket'],'display-message','-p','-t',plan['session']+':0','#{pane_dead}'],text=True).strip()
        if dead=='1':break
        if time.monotonic()>end:raise RuntimeError('Original pipeline pane has not exited; new GPU training not started')
        time.sleep(1)
    current_path=HERO/'taskset_784_809/current_run.json';old=read(current_path)
    write(root/'current_run_before_recovery.json',old)
    updated=old|dict(dataset_path=str(data),code_snapshot=plan['code_snapshot'],
        train_episodes=447,validation_episodes=50,primary_validation_episodes=42,
        quality_selection='Task809 repaired98 episodes; only numeric20/original21 missing; old splits/normalization retained',
        dataset_transition=str(training/'dataset_transition.json'),resumed_from_step=state['global_step'],
        tmux_window='recovered_809')
    write(current_path,updated);write(root/'pipeline_plan.json',updated)
    command=['env','HERO_ROOT='+str(HERO),'HERO_TRAIN_DATASET='+str(data),
        'HERO_RESUME_CHECKPOINT='+str(checkpoint),'HERO_DATASET_TRANSITION='+str(training/'dataset_transition.json'),
        'bash',str(Path(plan['code_snapshot'])/'run_pipeline.sh'),str(root),str(plan['micro_batch']),plan['repo']]
    subprocess.run(['tmux','-S',plan['socket'],'new-window','-t',plan['session'],'-n','recovered_809',shlex.join(command)],check=True)
    subprocess.run(['tmux','-S',plan['socket'],'set-option','-w','-t',plan['session']+':recovered_809','remain-on-exit','on'],check=True)
    write(status_path,dict(phase='recovered_pipeline_started',checkpoint_step=state['global_step'],dataset=str(data),tmux_window='recovered_809'))
    print('RECOVERED_PIPELINE_STARTED',state['global_step'],flush=True)


if __name__=='__main__':main()
