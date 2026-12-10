import os,json,subprocess,sys
from pathlib import Path
r=Path(__file__).resolve().parents[2]
p=Path(__file__).resolve().parent
plan=json.loads((p/'launch_plan.json').read_text())
env=dict(os.environ)
for k in plan['clear_environment']: env.pop(k,None)
env.update(plan['environment'])
result=subprocess.run(['bash','vision-kl.sh','--foreground'],cwd=r,env=env)
(p/'exit.json').write_text(json.dumps({'exit_code':result.returncode}))
sys.exit(result.returncode)
