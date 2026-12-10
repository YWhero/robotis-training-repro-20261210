"""Queue exact 150k -> 210k continuation after the existing pipeline exits naturally."""
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from common import HERO,CODE,DATA,credentials,write
from checkpoint import validate
from continuation_schedule import settings


def read(path,default=None):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default


def same_process(pid,script):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().split()
        command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
        return fields[2]!='Z' and str(CODE/script) in command
    except (FileNotFoundError,PermissionError):return False


def predecessor_ready(root,plan):
    out=root/'training'
    done=read(out/'training_complete.json',{})
    uploaded=read(out/'publication_complete.json',{})
    if done.get('steps')!=150000 or done.get('smoke'):
        return False,'waiting_for_150k_complete_checkpoint'
    if uploaded.get('steps')!=[30000,60000,90000,120000,150000] or not uploaded.get('all_payload_hashes_verified'):
        return False,'waiting_for_verified_150k_publication'
    if same_process(plan['predecessor_supervisor_pid'],'launch.py'):
        return False,'waiting_for_original_supervisor_to_finish_cleanup'
    if same_process(plan['predecessor_trainer_pid'],'train.py') or same_process(plan['predecessor_uploader_pid'],'publish.py'):
        return False,'waiting_for_original_pipeline_to_exit_naturally'
    return True,'original_150k_complete_published_and_closed'


def snapshot_phase(root):
    out=root/'training';dest=root/'phases/initial_150k';dest.mkdir(parents=True,exist_ok=True)
    for name in ('recipe.json','checkpoint_status.json','training_complete.json','publication_complete.json',
                 'validation_history.jsonl','wandb_run.json','source_upload_verified.json','first_step_gradient_audit.json'):
        source=out/name;target=dest/name
        if source.is_file():
            if target.exists():
                if target.read_bytes()!=source.read_bytes():raise RuntimeError(f'Conflicting phase snapshot {target}')
            else:shutil.copy2(source,target)


def main():
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');args=p.parse_args()
    pointer=read(CODE/'current_run.json');root=Path(pointer['root']).resolve();plan=read(root/'extension_plan.json')
    if not root.is_relative_to(HERO) or plan['target_steps']!=210000:raise ValueError('Unexpected extension plan')
    ready,reason=predecessor_ready(root,plan)
    if args.check:
        print(json.dumps({'ready':ready,'reason':reason,'root':str(root),'plan':plan},indent=2));return
    lock=root/'extension_210k.lock'
    import fcntl
    with lock.open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            ready,reason=predecessor_ready(root,plan)
            if ready:break
            write(root/'extension_status.json',{'phase':'queued','target_steps':210000,'reason':reason,'supervisor_pid':os.getpid()})
            time.sleep(15)
        out=root/'training';checkpoint=validate(out/'checkpoint-150000',step=150000)
        expected=read(checkpoint/'recipe.json')
        if hashlib.sha256((DATA/'receipt.json').read_bytes()).hexdigest()!=expected['dataset_receipt_sha256']:
            raise RuntimeError('Dataset receipt changed')
        for name,sha in plan['code_sha256'].items():
            if hashlib.sha256((CODE/name).read_bytes()).hexdigest()!=sha:raise RuntimeError(f'Continuation source changed: {name}')
        from publish_210k import api_for_user,verify,REPO
        api=api_for_user()
        for step in (30000,60000,90000,120000,150000):
            receipt=read(out/'uploads'/f'step_{step}.json')
            if receipt['repo']!=REPO or not receipt['public']:raise RuntimeError('Unexpected published identity')
            verify(api,REPO,receipt['files'])
        snapshot_phase(root)
        from resources import read as resources
        while True:
            budget=resources()
            sufficient=budget['gpu_free_gib']>=65 and budget['disk_free_gib']>=32 and all(b['limit_gib']-b['committed_gib']>=45 for b in budget['cgroups'])
            if sufficient:break
            write(root/'extension_status.json',{'phase':'waiting_resources','target_steps':210000,'resources':budget});time.sleep(30)
        while True:
            try:
                credentials();break
            except Exception as error:
                write(root/'extension_status.json',{'phase':'waiting_requested_wandb_login','reason':str(error),'target_steps':210000})
                time.sleep(30)
        env=os.environ.copy();env.update(WANDB_MODE='online',HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='1',
            HF_HUB_DISABLE_XET='1',HF_XET_CHUNK_CACHE_SIZE_BYTES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0',
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',WANDB_DIR=str(root/'wandb'),
            WANDB_RUN_ID=read(out/'wandb_run.json')['id'],TMPDIR=str(root/'continuation_tmp'))
        env['TMP']=env['TEMP']=env['TMPDIR'];Path(env['TMPDIR']).mkdir(exist_ok=True)
        command=[sys.executable,'-u','-B',str(CODE/'train_210k.py'),'--output',str(out),
            '--resume',str(checkpoint),'--micro-batch','32','--effective-batch','32',
            '--max-steps','210000','--save-steps','30000','--workers','0']
        write(root/'extension_launch_command.json',{'argv':command,'schedule':settings(),'resources':budget})
        with (root/'training.log').open('ab',buffering=0) as log,(root/'publication_210k.log').open('ab',buffering=0) as publog:
            log.write(b'\n=== BEGIN 150000 -> 210000 CONTINUATION ===\n')
            trainer=subprocess.Popen(command,cwd=HERO,env=env,stdout=log,stderr=subprocess.STDOUT)
            write(root/'status.json',{'phase':'continuation_loading','trainer_pid':trainer.pid,'supervisor_pid':os.getpid(),
                'micro_batch':32,'effective_batch':32,'steps':210000})
            write(root/'extension_status.json',{'phase':'loading_checkpoint_150k','trainer_pid':trainer.pid,'target_steps':210000})
            while trainer.poll() is None and not (out/'continuation_resume_audit.json').is_file():time.sleep(5)
            audit=read(out/'continuation_resume_audit.json',{})
            if trainer.poll() is not None or audit.get('resume_step')!=150000:
                write(root/'extension_status.json',{'phase':'failed_before_optimizer_resume','exit_code':trainer.poll()})
                raise RuntimeError('Continuation failed before verified optimizer resume')
            uploader_command=[sys.executable,'-u','-B',str(CODE/'publish_210k.py'),'--output',str(out)]
            uploader=subprocess.Popen(uploader_command,cwd=HERO,env=env,stdout=publog,stderr=subprocess.STDOUT)
            write(root/'status.json',{'phase':'training','trainer_pid':trainer.pid,'uploader_pid':uploader.pid,'supervisor_pid':os.getpid(),
                'micro_batch':32,'effective_batch':32,'steps':210000,'continuation':True})
            write(root/'extension_status.json',{'phase':'training','trainer_pid':trainer.pid,'uploader_pid':uploader.pid,'target_steps':210000})
            code=trainer.wait()
            write(root/'extension_training_exit.json',{'exit_code':code,'kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat()})
            if code or read(out/'training_complete.json',{}).get('steps')!=210000:
                write(root/'extension_status.json',{'phase':'training_failed','exit_code':code})
                raise RuntimeError('Continuation exited before 210k; complete checkpoints retained')
            write(root/'status.json',{'phase':'training_complete_waiting_for_publication','steps':210000})
            while read(out/'publication_complete.json',{}).get('steps')!=[30000,60000,90000,120000,150000,180000,210000]:
                if uploader.poll() is not None:uploader=subprocess.Popen(uploader_command,cwd=HERO,env=env,stdout=publog,stderr=subprocess.STDOUT)
                time.sleep(30)
            temp=root/'continuation_tmp'
            if temp.is_dir() and not temp.is_symlink():shutil.rmtree(temp)
            write(root/'status.json',{'phase':'complete','steps':210000,'repo':REPO,'public':True,'checkpoint_hashes_verified':True})
            write(root/'extension_status.json',{'phase':'complete','steps':210000,'repo':REPO,'public':True})
            print('CONTINUATION_210K_AND_PUBLICATION_COMPLETE',flush=True)

if __name__=='__main__':main()
