"""Detached sequential job runner; advance only after verified successful completion."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import REPO, WORK, ENTITY, PROJECT, write

CHILD=None

def stop(signum,frame):
    if CHILD is not None and CHILD.poll() is None:
        os.killpg(CHILD.pid,signal.SIGTERM)
    write(WORK/'status.json',dict(state='interrupted',signal=signum,time=time.time()))
    raise SystemExit(128+signum)


def main():
    global CHILD
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'sequence.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight=json.loads((WORK/'preflight.json').read_text())
        assert preflight['passed'], 'All three real-data probes must pass first'
        for s in (signal.SIGTERM,signal.SIGINT): signal.signal(s,stop)
        env={**os.environ,'WANDB_ENTITY':ENTITY,'WANDB_MODE':'online','WANDB_PROJECT':PROJECT}
        stage1=WORK/'stage1_action'; stage2=WORK/'stage2_vlm'; stage3=WORK/'stage3_action'
        scripts=REPO/'scripts/masked_sequence'
        for name,run in [('stage1',stage1),('stage2',stage2),('stage3',stage3)]:
            manifest=json.loads((WORK/'source_manifest.json').read_text())
            for filename,expected in manifest['sha256'].items():
                assert hashlib.sha256((REPO/filename).read_bytes()).hexdigest()==expected, f'Source changed: {filename}'
            if (run/'completion.json').exists():
                assert json.loads((run/'completion.json').read_text())['state']=='completed'
                continue
            if run.exists(): raise RuntimeError(f'Incomplete prior stage requires explicit inspection: {run}')
            if name=='stage1':
                cmd=[sys.executable,str(scripts/'action.py'),'--run',str(run),'--batch','128','--steps','200000']
            else:
                best=Path(json.loads((stage1/'best.json').read_text())['path']).resolve()
                assert (best/'complete.json').is_file()
                if name=='stage2':
                    cmd=[sys.executable,str(scripts/'vision.py'),'--run',str(run),'--base',str(best),'--batch','32','--seconds','43200']
                else:
                    vlm=stage2/'best/vlm.safetensors'
                    assert vlm.is_file() and (stage2/'best/complete.json').is_file()
                    cmd=[sys.executable,str(scripts/'action.py'),'--run',str(run),'--base',str(best),'--vlm',str(vlm),'--batch','128','--steps','200000']
            with (WORK/f'{name}.log').open('a',buffering=1) as log:
                CHILD=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                write(WORK/'status.json',dict(state='running',stage=name,pid=CHILD.pid,supervisor_pid=os.getpid(),command=cmd,time=time.time()))
                rc=CHILD.wait()
            if rc!=0 or not (run/'completion.json').is_file():
                write(WORK/'status.json',dict(state='failed',stage=name,exit_code=rc,time=time.time()))
                raise SystemExit(rc or 1)
            result=json.loads((run/'completion.json').read_text())
            assert result['state']=='completed'
            if name!='stage2': assert result['step']==200000
            else: assert result['elapsed_seconds']>=43200
        write(WORK/'status.json',dict(state='completed',time=time.time()))

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        write(WORK/'status.json',dict(state='failed',error=type(exc).__name__,message=str(exc),time=time.time()))
        raise
