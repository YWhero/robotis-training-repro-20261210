"""Durable-on-disk queue state; waits for normal predecessor completion and idle MIG.

The tmux process survives SSH disconnects. A container restart requires rerunning
the same CLI; completed checkpoints and upload state are discovered automatically.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from common import HERO,write
from resources import GIB,pid_identity,ready_resources

def read(path):return json.loads(Path(path).read_text())

def verify_inputs(plan):
    root=Path(plan['dataset']).resolve();manifest=root/'input_manifest.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==plan['input_manifest_sha256']
    for item in read(manifest):
        path=(root/item['path']).resolve()
        assert path.is_relative_to(root) and path.is_file()
        assert path.stat().st_size==item['size']
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
        if h.hexdigest()!=item['sha256']:raise RuntimeError('Prepared input payload changed: '+item['path'])

def predecessor_completed(plan):
    live=pid_identity(plan['predecessor_pid'])
    if live and live['start_ticks']==plan['predecessor_start_ticks'] and live['state']!='Z':return False,'predecessor_running'
    root=Path(plan['predecessor_output']);checkpoint=root/'checkpoint-100000'
    try:
        state=read(checkpoint/'trainer_state.json')
        if state['global_step']!=100000 or state['max_steps']!=100000:return False,'predecessor_target_not_reached'
        required=['optimizer.pt','scheduler.pt','rng_state.pth','config.json','processor_config.json','statistics.json','embodiment_id.json','model.safetensors.index.json']
        for name in required:
            if not (checkpoint/name).is_file() or not (checkpoint/name).stat().st_size:return False,'predecessor_checkpoint_incomplete'
        for shard in set(read(checkpoint/'model.safetensors.index.json')['weight_map'].values()):
            if not (checkpoint/shard).is_file() or not (checkpoint/shard).stat().st_size:return False,'predecessor_shard_incomplete'
        if 'train_runtime' not in Path(plan['predecessor_log']).read_text(errors='replace')[-160000:]:return False,'predecessor_final_training_summary_absent'
        return True,'predecessor100000_complete'
    except (FileNotFoundError,KeyError,json.JSONDecodeError):return False,'predecessor_stopped_before_verified_completion'

def complete_checkpoints(output):
    found=[]
    for p in output.glob('checkpoint-*'):
        if not p.is_dir() or not (p/'complete.json').is_file():continue
        try:
            state=read(p/'trainer_state.json')
            if state['global_step']!=read(p/'complete.json')['step']:continue
            if not all((p/n).is_file() for n in ('optimizer.pt','scheduler.pt','rng_state.pth','recipe.json','processor_config.json','statistics.json','embodiment_id.json','model.safetensors.index.json')):continue
            shards=set(read(p/'model.safetensors.index.json')['weight_map'].values())
            if not all((p/n).is_file() and (p/n).stat().st_size for n in shards):continue
            found.append(p)
        except (OSError,KeyError,json.JSONDecodeError):continue
    return sorted(found,key=lambda p:int(p.name.split('-')[-1]))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--once',action='store_true');args=parser.parse_args()
    plan=read(args.plan);root=Path(plan['run_root']);output=root/'training'
    assert root.is_relative_to(HERO) and Path(plan['dataset']).is_relative_to(HERO)
    lock=(root/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,HERO_TRAIN_DATASET=plan['dataset'],CUDA_VISIBLE_DEVICES=plan['gpu_uuid'],
        HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='1',WANDB_MODE='online',PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
        HF_HUB_DISABLE_XET='1',HF_XET_CHUNK_CACHE_SIZE_BYTES='0')
    stable=0;failures=0
    def status(phase,**kw):
        record=dict(phase=phase,updated_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),**kw);write(root/'queue_status.json',record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
    while True:
        if (output/'training_complete.json').exists():break
        done,why=predecessor_completed(plan)
        checkpoints=complete_checkpoints(output)
        minimum=56*GIB if not checkpoints else (30 if len(checkpoints)==1 else 8)*GIB
        try:ready,resources=ready_resources(plan['gpu_uuid'],minimum)
        except Exception as error:
            status('waiting_allocation_query',error=type(error).__name__);ready=False;resources={}
        if args.once:
            status('preflight_observation',predecessor_done=done,predecessor_reason=why,resources_ready=ready,resources=resources);return
        if not done:
            stable=0;status('waiting_predecessor',reason=why,resources=resources);time.sleep(30);continue
        if not ready:
            stable=0;status('waiting_resources',resources=resources);time.sleep(30);continue
        stable+=1
        if stable<3:
            status('confirming_idle_allocation',stable_observations=stable,resources=resources);time.sleep(10);continue
        stable=0
        if hashlib.sha256((Path(plan['dataset'])/'receipt.json').read_bytes()).hexdigest()!=plan['dataset_receipt_sha256']:
            raise RuntimeError('Prepared input changed after reservation')
        status('verifying_prepared_payload_before_GPU_start')
        verify_inputs(plan)
        ready,resources=ready_resources(plan['gpu_uuid'],minimum)
        if not ready:
            status('waiting_resources_after_input_verification',resources=resources);time.sleep(30);continue
        # Only discard incomplete writes owned by this run, after the writer has exited.
        for p in output.glob('checkpoint-*'):
            if p.is_dir() and p.name.split('-')[-1].isdigit() and not (p/'complete.json').exists():
                assert p.parent==output and not p.is_symlink();shutil.rmtree(p)
        command=[sys.executable,'-B',str(Path(plan['code'])/'train.py'),'--output',str(output),
            '--micro-batch','2','--effective-batch','32','--max-steps','50000','--save-steps','1000','--workers','0']
        if checkpoints:command+=['--resume',str(checkpoints[-1])]
        elif output.exists():
            # Retain failed initialization evidence, then start a clean base-model attempt.
            archived=root/f'initialization_attempt_{int(time.time())}';output.rename(archived)
        status('training',resume_step=int(checkpoints[-1].name.split('-')[-1]) if checkpoints else 0,resources=resources)
        with (root/'training.log').open('ab',buffering=0) as log:result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode==0 and (output/'training_complete.json').exists():break
        if result.returncode==75:
            status('paused_for_resources',pause=read(output/'paused.json'));time.sleep(60);continue
        failures+=1;status('training_failed_preserving_checkpoints',returncode=result.returncode,failures=failures)
        if failures>=2:raise SystemExit(1)
        time.sleep(120)
    complete=read(output/'training_complete.json');assert complete['steps']==50000 and not complete['smoke']
    status('publishing')
    for attempt in range(1,25):
        with (root/'publication.log').open('ab',buffering=0) as log:
            result=subprocess.run([sys.executable,'-B',str(Path(plan['code'])/'publish.py'),'--output',str(output),'--repo',plan['repo']],env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode==0:
            status('complete_uploaded_and_cleaned',upload=read(output/'upload_verified.json'));return
        status('publication_retry_preserving_artifacts',attempt=attempt);time.sleep(60)
    status('upload_failed_preserving_artifacts')
    raise SystemExit(1)

if __name__=='__main__':main()
