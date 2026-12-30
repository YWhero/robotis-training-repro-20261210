"""Retain only complete local latest and best checkpoints after verification."""
import json
import shutil
from pathlib import Path

def retain_latest_best(run, target, receipt):
    run, target = Path(run), Path(target)
    assert target.parent == run and (target / 'complete.json').is_file()
    best_path = run / 'best.json'
    best = json.loads(best_path.read_text()) if best_path.exists() else None
    if best is None or receipt['validation_loss'] < best['validation_loss']:
        best = receipt
    for name, data in [('best.json', best), ('latest_checkpoint.json', receipt)]:
        temp = run / (name + '.tmp')
        temp.write_text(json.dumps(data, indent=2))
        temp.replace(run / name)
    best_target = run / ('checkpoint-' + str(best['step']))
    assert (best_target / 'complete.json').is_file()
    for old in run.glob('checkpoint-*'):
        if old not in (target, best_target) and (old / 'complete.json').is_file():
            shutil.rmtree(old)
