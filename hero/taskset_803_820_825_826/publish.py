"""Publish and offload verified GR00T checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi, get_token, snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError

from checkpoint import validate
from common import write

MILESTONES = (10000, 20000)
REPO = 'Dongkkka/GR00T-N1.7-PaperTowelCore-803-820-825-826-35k-20261208'


def hub_api():
    candidates = [get_token()]
    for path in (Path.home()/'.cache/huggingface/token', Path.home()/'.huggingface/token'):
        if path.is_file():
            candidates.append(path.read_text().strip())
    for token in dict.fromkeys(candidates):
        if token:
            api = HfApi(token=token)
            try:
                if api.whoami().get('name') == REPO.split('/')[0]:
                    return api
            except Exception:
                continue
    raise RuntimeError('The requested Dongkkka Hub account is unavailable')


def inventory(folder):
    files = {}
    for file in sorted(folder.rglob('*')):
        if file.is_symlink():
            raise ValueError(f'Unexpected checkpoint symlink: {file}')
        if not file.is_file() or file.name == 'SHA256SUMS':
            continue
        size = file.stat().st_size
        sha = hashlib.sha256()
        blob = hashlib.sha1(f'blob {size}\0'.encode())
        with file.open('rb') as stream:
            for block in iter(lambda: stream.read(8*2**20), b''):
                sha.update(block)
                blob.update(block)
        files[file.relative_to(folder).as_posix()] = (size, sha.hexdigest(), blob.hexdigest())
    return files


def remote_matches(info, folder, files):
    observed = {item.rfilename: item for item in info.siblings}
    for relative, (size, sha, blob) in files.items():
        item = observed.get(f'{folder}/{relative}')
        if item is None or item.size != size:
            return False
        if (item.lfs.sha256 if item.lfs else item.blob_id) != (sha if item.lfs else blob):
            return False
    return True


@contextmanager
def publication_lock(output):
    with (output/'publication.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def ensure_repo(api, output):
    publication = output/'publication_target.json'
    if publication.exists():
        if json.loads(publication.read_text()) != {'repo': REPO, 'private': False}:
            raise ValueError('Publication target changed')
    else:
        try:
            api.model_info(REPO)
        except RepositoryNotFoundError:
            api.create_repo(REPO, repo_type='model', private=False)
        else:
            raise FileExistsError('The requested new repository already exists')
        write(publication, {'repo': REPO, 'private': False})
    if api.model_info(REPO).private:
        raise ValueError('The repository visibility differs from the user choice')



def receipt_path(output, step):
    return output/'publication_receipts'/f'checkpoint-{step}.json'


def stage_checkpoint(output, step):
    source = output/f'checkpoint-{step}'
    storage = output/'publication_staging'
    storage.mkdir(exist_ok=True)
    staged = storage/source.name
    if not staged.exists():
        validate(source, step=step)
        with tempfile.TemporaryDirectory(prefix='link-', dir=storage) as temporary:
            target = Path(temporary)/source.name
            shutil.copytree(source, target, copy_function=os.link, symlinks=True)
            validate(target, step=step)
            target.rename(staged)
    return validate(staged, step=step)


def file_hashes(content):
    return (len(content), hashlib.sha256(content).hexdigest(),
            hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest())


def publish_checkpoint(api, output, step):
    receipt_file = receipt_path(output, step)
    if receipt_file.exists():
        receipt = json.loads(receipt_file.read_text())
        info = api.model_info(REPO, revision=receipt['revision'], files_metadata=True)
        if info.private or not remote_matches(info, f'checkpoint-{step}', receipt['manifest']):
            raise RuntimeError(f'Remote verification failed for recorded checkpoint-{step}')
        return receipt

    staged = stage_checkpoint(output, step)
    manifest = inventory(staged)
    checksums = ''.join(f'{sha}  {name}\n' for name, (_, sha, _) in manifest.items()).encode()
    (staged/'SHA256SUMS').write_bytes(checksums)
    manifest['SHA256SUMS'] = file_hashes(checksums)
    info = api.model_info(REPO, files_metadata=True)
    if not remote_matches(info, staged.name, manifest):
        commit = api.upload_folder(repo_id=REPO, folder_path=staged, path_in_repo=staged.name,
                                   commit_message=f'Upload {staged.name}')
        info = api.model_info(REPO, revision=commit.oid, files_metadata=True)
    if info.private or not remote_matches(info, staged.name, manifest):
        raise RuntimeError(f'Remote checksum verification failed: {staged.name}')
    receipt = {'repo': REPO, 'step': step, 'revision': info.sha, 'manifest': manifest,
               'files': len(manifest), 'bytes': sum(entry[0] for entry in manifest.values())}
    receipt_file.parent.mkdir(exist_ok=True)
    write(receipt_file, receipt)
    print(f'REMOTE_CHECKSUMS_VERIFIED {staged.name} {info.sha}', flush=True)
    return receipt


def offload_verified(output, receipt):
    step = receipt['step']
    checkpoint = output/f'checkpoint-{step}'
    staged = output/'publication_staging'/checkpoint.name
    if checkpoint.is_symlink() or staged.is_symlink():
        raise ValueError('Unexpected checkpoint symlink')
    # The live trainer still refers to its best directory and complete marker.
    # Leave the small metadata there and remove the large verified payloads.
    removed = 0
    if checkpoint.is_dir():
        for name, (size, _, _) in receipt['manifest'].items():
            if size < 16*2**20:
                continue
            path = checkpoint/name
            if not path.is_relative_to(checkpoint) or '..' in Path(name).parts:
                raise ValueError(f'Unsafe checkpoint entry: {name}')
            if path.is_file():
                if path.is_symlink() or path.stat().st_size != size:
                    raise ValueError(f'Local checkpoint payload changed: {name}')
                backup = staged/name
                if backup.exists() and not path.samefile(backup):
                    raise ValueError(f'Local checkpoint inode changed: {name}')
                path.unlink(missing_ok=True)
                removed += size
        write(checkpoint/'hub_offload.json', {'repo': REPO, 'step': step, 'revision': receipt['revision']})
    if staged.is_dir():
        shutil.rmtree(staged)
    write(receipt_path(output, step).with_suffix('.offloaded.json'),
          {'repo': REPO, 'step': step, 'revision': receipt['revision'], 'local_payload_bytes_removed': removed})
    print(f'LOCAL_OFFLOAD_COMPLETE checkpoint-{step}', flush=True)


def wait_until_clear_of_save(output):
    while not (output/'training_complete.json').exists():
        progress = output/'throughput.json'
        if progress.exists():
            step = json.loads(progress.read_text())['step']
            # Do not unlink files while the independent trainer can be rotating
            # directories. The throughput receipt updates every ten steps.
            if 10 <= step % 2000 <= 1980 and step < 34980:
                return
        time.sleep(10)


def watch_milestone(output, step):
    source = output/f'checkpoint-{step}'
    stage = output/'publication_staging'/source.name
    offloaded = receipt_path(output, step).with_suffix('.offloaded.json')
    while not offloaded.exists():
        try:
            status = output/'checkpoint_status.json'
            if (not stage.exists() and not receipt_path(output, step).exists()
                    and (source/'complete.json').exists() and status.exists()
                    and json.loads(status.read_text())['step'] >= step):
                stage_checkpoint(output, step)
                print(f'STAGED checkpoint-{step}', flush=True)
            if stage.exists() or receipt_path(output, step).exists():
                with publication_lock(output):
                    if offloaded.exists():
                        return
                    api = hub_api()
                    ensure_repo(api, output)
                    receipt = publish_checkpoint(api, output, step)
                wait_until_clear_of_save(output)
                with publication_lock(output):
                    if not offloaded.exists():
                        offload_verified(output, receipt)
                return
        except Exception as error:
            print(f'CHECKPOINT_{step}_RETRY {type(error).__name__}: {error}', flush=True)
            time.sleep(60)
            continue
        time.sleep(15)


def watch_milestones(output):
    print('MILESTONE_WATCHING', *MILESTONES, flush=True)
    with ThreadPoolExecutor(max_workers=len(MILESTONES)) as pool:
        jobs = [pool.submit(watch_milestone, output, step) for step in MILESTONES]
        for job in jobs:
            job.result()


def restore_latest(output):
    state = json.loads((output/'checkpoint_status.json').read_text())
    step = state['step']
    checkpoint = output/f'checkpoint-{step}'
    if Path(state['latest']) != checkpoint or checkpoint.is_symlink():
        raise ValueError('Unexpected latest checkpoint path')
    try:
        return validate(checkpoint, step=step)
    except ValueError:
        if not receipt_path(output, step).exists():
            raise
    if receipt_path(output, step).exists():
        receipt = json.loads(receipt_path(output, step).read_text())
        with tempfile.TemporaryDirectory(prefix='restore-', dir=output) as temp:
            snapshot = Path(snapshot_download(REPO, revision=receipt['revision'],
                allow_patterns=[f'{checkpoint.name}/*'], local_dir=temp, token=hub_api().token))
            restored = snapshot/checkpoint.name
            manifest = inventory(restored)
            manifest['SHA256SUMS'] = file_hashes((restored/'SHA256SUMS').read_bytes())
            if manifest != {name: tuple(value) for name, value in receipt['manifest'].items()}:
                raise RuntimeError('Restored checkpoint failed checksum verification')
            validate(restored, step=step)
            checkpoint.mkdir(exist_ok=True)
            for name in manifest:
                dest = checkpoint/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(restored/name, dest)
    validate(checkpoint, step=step)
    return checkpoint


def publish(output):
    status = json.loads((output/'training_complete.json').read_text())
    if status['steps'] != 35000 or status['smoke']:
        raise ValueError('Checkpoint publication requires a completed 35,000-step production run')
    history = [json.loads(line) for line in (output/'validation_history.jsonl').read_text().splitlines()]
    if [row['step'] for row in history] != [*range(2000,35000,2000),35000]:
        raise ValueError('Expected validation at 2,000-step intervals and at the final step')
    best = min(history, key=lambda row: row['eval_loss'])
    steps = {'final': 35000, 'best': best['step']}
    for role, step in steps.items():
        if Path(status[role]) != output/f'checkpoint-{step}':
            raise ValueError(f'Unexpected checkpoint path: {role}')

    api = hub_api()
    with publication_lock(output):
        ensure_repo(api, output)
        packages = {}
        for step in dict.fromkeys((*MILESTONES, *steps.values())):
            receipt = publish_checkpoint(api, output, step)
            packages[f'checkpoint-{step}'] = {key: receipt[key] for key in ('files','bytes','revision')}
            if not receipt_path(output, step).with_suffix('.offloaded.json').exists():
                offload_verified(output, receipt)
        selection = {'final': f'checkpoint-{steps["final"]}', 'best': f'checkpoint-{steps["best"]}',
            'milestones': [f'checkpoint-{step}' for step in MILESTONES],
            'final_validation_loss': history[-1]['eval_loss'], 'best_validation_loss': best['eval_loss']}
        content = (json.dumps(selection, indent=2) + '\n').encode()
        commit = api.upload_file(repo_id=REPO, path_or_fileobj=content, path_in_repo='checkpoints.json',
                                 commit_message='Record milestone, final and validation-best checkpoints')
        info = api.model_info(REPO, revision=commit.oid, files_metadata=True)
        pointer = next((item for item in info.siblings if item.rfilename == 'checkpoints.json'), None)
        size, _, blob = file_hashes(content)
        if pointer is None or pointer.size != size or pointer.blob_id != blob:
            raise RuntimeError('Remote checkpoint selection verification failed')
        write(output/'publication_complete.json',
              {'repo': REPO, 'revision': info.sha, 'selection': selection, 'packages': packages})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-account', action='store_true')
    mode.add_argument('--watch-milestones', action='store_true')
    mode.add_argument('--restore-latest', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.check_account:
        hub_api()
        print('HUB_ACCOUNT_VERIFIED', REPO, flush=True)
    elif args.watch_milestones:
        watch_milestones(output)
    elif args.restore_latest:
        with publication_lock(output):
            print(restore_latest(output))
    else:
        publish(output)
