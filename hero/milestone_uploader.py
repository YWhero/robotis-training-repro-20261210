"""Upload each complete, resumable milestone to a public HF repo as it appears.

The source checkpoint remains local until the experiment's final publication
verifies all remote files and performs its normal cleanup.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# This process exists to publish checkpoints; site.sh defaults to offline HF.
os.environ['HF_HUB_OFFLINE'] = '0'
from huggingface_hub import HfApi

HERO = Path(__file__).resolve().parent
CGROUP = 'docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope'
STEPS = (20000, 40000, 60000, 100000)
RUNS = {
    'sf': (
        HERO/'groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k/training',
        HERO/'taskset_786_790_864_866_unified',
        'Dongkkka/GR00T-N1.7-PaperTowel-786-790-864-866-Unified-SF-100k-20261029', True),
    'core': (
        HERO/'groot_workspace/checkpoints/taskset_787_788_799_803/2026-10-29_16-41-28_two_view_no_sf50k/training',
        HERO/'taskset_787_788_799_803',
        'Dongkkka/GR00T-N1.7-EmptyPaperTowel-Core-787-788-799-803-TwoView-100k-20261029', False),
}


def digest(path, kind):
    value = hashlib.new(kind)
    if kind == 'sha1':
        value.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.writing')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


@contextmanager
def repo_lock(output):
    path = output/'milestone_upload.lock'
    with path.open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def records_for(path, step):
    records = []
    for file in sorted(path.rglob('*')):
        if not file.is_file() or file.is_symlink() or any(part.startswith('.') for part in file.relative_to(path).parts):
            continue
        records.append({'path':str(Path(f'step_{step}')/file.relative_to(path)),
                        'size':file.stat().st_size,
                        'sha256':digest(file,'sha256'),
                        'git_blob_sha1':digest(file,'sha1')})
    if not records:
        raise RuntimeError(f'Empty checkpoint: {path}')
    return records


def verify_remote(api, repo, records):
    info = api.model_info(repo, revision='main', files_metadata=True)
    if info.private:
        raise RuntimeError('Milestone repository is not public')
    remote = {item.rfilename:item for item in info.siblings}
    for record in records:
        item = remote.get(record['path'])
        if item is None or item.size != record['size']:
            raise RuntimeError(f'Missing/wrong-size remote file: {record["path"]}')
        lfs = getattr(item, 'lfs', None)
        observed = getattr(lfs, 'sha256', None) if lfs else getattr(item, 'blob_id', None)
        expected = record['sha256'] if lfs else record['git_blob_sha1']
        if observed != expected:
            raise RuntimeError(f'Remote hash mismatch: {record["path"]}')
    return info.sha


def receipt_path(output, step):
    return output/'milestone_uploads'/f'step_{step}.json'


def upload_one(api, repo, output, step, validate):
    output = Path(output)
    if step not in STEPS or not output.is_relative_to(HERO):
        raise ValueError('Unplanned milestone or output outside hero')
    source = validate(output/f'milestones/step_{step}',step=step)
    with repo_lock(output):
        receipt = receipt_path(output,step)
        if receipt.is_file():
            old = json.loads(receipt.read_text())
            if old.get('repo') != repo or old.get('step') != step or not old.get('public'):
                raise RuntimeError('Conflicting milestone upload receipt')
            verify_remote(api,repo,old['files'])
            return old
        records = records_for(source,step)
        api.create_repo(repo_id=repo,repo_type='model',private=False,exist_ok=True)
        if api.model_info(repo).private:
            raise RuntimeError('Existing milestone repository is private')
        api.upload_folder(repo_id=repo,repo_type='model',folder_path=source,
                          path_in_repo=f'step_{step}',
                          ignore_patterns=['.cache/**','**/__pycache__/**'],
                          commit_message=f'Publish resumable GR00T checkpoint at optimizer step {step}')
        for attempt in range(5):
            try:
                revision = verify_remote(api,repo,records)
                break
            except RuntimeError:
                if attempt == 4:
                    raise
                time.sleep(5)
        result = {'repo':repo,'step':step,'public':True,'revision':revision,
                  'files':records,'verification':'Remote sizes and LFS SHA256/Git blob IDs match',
                  'source':str(source)}
        write(receipt,result)
        print('MILESTONE_UPLOADED_VERIFIED',step,repo,revision,flush=True)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment',choices=RUNS,required=True)
    parser.add_argument('--interval',type=int,default=30)
    args = parser.parse_args()
    if Path('/etc/hostname').read_text().strip() != 'Robotis' or CGROUP not in Path('/proc/1/cgroup').read_text():
        raise RuntimeError('Wrong container')
    output,code,repo,spatial = RUNS[args.experiment]
    sys.path.insert(0,str(code))
    from common import credentials
    from milestone import validate as validate_milestone
    api = None
    def validate(path,*,step):
        return validate_milestone(path,step=step,spatial_forcing=spatial)
    completed = set()
    delay = max(10,args.interval)
    while len(completed) != len(STEPS):
        if output.is_dir():
            for step in STEPS:
                if step in completed or not (output/f'milestones/step_{step}/complete.json').is_file():
                    continue
                try:
                    if api is None:
                        api = HfApi(token=credentials()[0])
                    upload_one(api,repo,output,step,validate)
                    completed.add(step)
                except Exception as error:
                    api = None  # Refresh credentials after an upload or connection failure.
                    print('MILESTONE_UPLOAD_RETRY',step,type(error).__name__,str(error)[:300],flush=True)
        if len(completed) != len(STEPS):
            time.sleep(delay)
    print('ALL_MILESTONES_UPLOADED',args.experiment,repo,flush=True)


if __name__ == '__main__':
    main()
