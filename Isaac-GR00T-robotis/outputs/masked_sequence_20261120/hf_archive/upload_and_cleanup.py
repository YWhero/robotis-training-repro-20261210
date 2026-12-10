"""One authorized archive: stopped TTG masked_sequence_20261120 checkpoints only."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_XET_CHUNK_CACHE_SIZE_BYTES'] = '0'
os.environ['HF_CHECKPOINT_REPO'] = 'RobotisSW/Task905-943-GR00T-TTG-Masked-20261120'
os.environ['HF_CHECKPOINT_TOKEN_NAME'] = 'sw'
cache = tempfile.TemporaryDirectory(prefix='ttg_checkpoint_archive_')
os.environ['HF_XET_CACHE'] = cache.name

from huggingface_hub import HfApi, CommitOperationAdd
from huggingface_hub.utils import get_stored_tokens
from safetensors import safe_open
from gr00t.experiment.checkpoint_archive import fingerprint, inventory, write_json

WORK = Path(__file__).resolve().parents[1]
ARCHIVE = WORK / 'hf_archive'
REPO = os.environ['HF_CHECKPOINT_REPO']
ROOTS = ('stage1_action/checkpoint-8000', 'stage2_vlm/best')
assert WORK == Path('/NHNHOME/WORKSPACE/26motir001_D/intern_team/Isaac-GR00T-ttg/outputs/masked_sequence_20261120')


def now():
    return datetime.now(timezone.utc).isoformat()


def report(phase, **fields):
    value = dict(phase=phase, repo_id=REPO, at_utc=now(), **fields)
    write_json(ARCHIVE / 'transfer_status.json', value)
    print(json.dumps(value), flush=True)


def assert_stopped():
    state = json.loads((WORK / 'status.json').read_text())
    assert state['state'] == 'interrupted' and state['stop_reason'] == 'user_requested'
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            args = [x.decode(errors='replace') for x in (process / 'cmdline').read_bytes().split(b'\0') if x]
            if args and 'python' in Path(args[0]).name and any(
                x.endswith(('scripts/masked_sequence/supervise.py', 'scripts/masked_sequence/action.py',
                            'scripts/masked_sequence/vision.py')) for x in args[1:]
            ):
                raise RuntimeError('TTG stage runner is active; refusing archival/cleanup')
        except (FileNotFoundError, PermissionError):
            continue


def verify_remote(api, revision, expected):
    remote = {x.path: x for x in api.list_repo_tree(REPO, repo_type='model', revision=revision, recursive=True)
              if hasattr(x, 'blob_id') and x.path != '.gitattributes'}
    if set(remote) != set(expected):
        raise RuntimeError('Remote file inventory differs from the complete archive')
    for name, item in expected.items():
        remote_file = remote[name]
        digest = remote_file.lfs.sha256 if remote_file.lfs else remote_file.blob_id
        wanted = item['sha256'] if remote_file.lfs else item['git_blob']
        if remote_file.size != item['size'] or digest != wanted:
            raise RuntimeError(f'Remote size/hash mismatch: {name}')


def main():
    assert_stopped()
    if (ARCHIVE / 'cleanup_receipt.json').exists():
        print('This archive was already verified and cleaned; see cleanup_receipt.json', flush=True)
        return
    api = HfApi(endpoint='https://huggingface.co', token=get_stored_tokens()['sw'])
    assert api.whoami()['name'] == 'RobotisSW'
    sources = {}
    expected = {}
    report('hashing_checkpoints')
    checkpoint_bytes = 0
    checkpoint_allocated = 0
    for relative in ROOTS:
        folder = WORK / relative
        assert folder.is_dir() and not folder.is_symlink()
        complete = json.loads((folder / 'complete.json').read_text())
        assert complete['step'] == (8000 if relative.startswith('stage1') else 700)
        tensors = set()
        for weight in sorted(folder.glob('*.safetensors')):
            with safe_open(weight, framework='pt') as handle:
                keys = set(handle.keys())
                assert not (keys & tensors)
                tensors.update(keys)
        assert len(tensors) == (complete.get('weight_tensors') or complete['weight_tensors'])
        for path in sorted(folder.rglob('*')):
            if path.is_symlink():
                raise ValueError(f'Symlink in checkpoint: {path}')
            if not path.is_file():
                continue
            name = path.relative_to(WORK).as_posix()
            if path.stat().st_size > 1024**3:
                print(f'Hashing {name} ({path.stat().st_size / 2**30:.2f} GiB)', flush=True)
            expected[name] = fingerprint(path)
            sources[name] = path
            checkpoint_bytes += path.stat().st_size
            checkpoint_allocated += path.stat().st_blocks * 512
    metadata = [WORK / name for name in ['status.json', 'source_manifest.json', 'preflight.json',
                'data/receipt.json', 'data/mask_records.json', 'data/validation.json']]
    for stage in ['stage1_action', 'stage2_vlm']:
        metadata.extend(sorted((WORK / stage).glob('*.json')))
    for path in metadata:
        assert path.is_file() and not path.is_symlink()
        name = path.relative_to(WORK).as_posix()
        sources[name] = path
        expected[name] = fingerprint(path)
    for name in ['training_source.tar.gz', 'README.md']:
        path = ARCHIVE / name
        sources[name] = path
        expected[name] = fingerprint(path)
    manifest = ARCHIVE / 'archive_manifest.json'
    if not manifest.exists():
        write_json(manifest, dict(repo_id=REPO, created_at_utc=now(), source_run=str(WORK),
                   checkpoint_roots=list(ROOTS), checkpoint_bytes=checkpoint_bytes,
                   checkpoint_allocated_bytes=checkpoint_allocated, files=expected))
    else:
        assert json.loads(manifest.read_text())['files'] == expected, 'Source changed since previous attempt'
    sources['archive_manifest.json'] = manifest
    expected['archive_manifest.json'] = fingerprint(manifest)
    report('uploading', checkpoint_gib=checkpoint_bytes / 2**30, files=len(sources))
    api.create_repo(REPO, repo_type='model', private=False, exist_ok=True)
    info = api.repo_info(REPO, repo_type='model')
    assert info.private is False
    existing = [x for x in api.list_repo_tree(REPO, revision=info.sha, recursive=True)
                if hasattr(x, 'blob_id') and x.path != '.gitattributes']
    if existing:
        verify_remote(api, info.sha, expected)  # Recover a successful commit with a lost local receipt.
        revision = info.sha
    else:
        commit = api.create_commit(
            repo_id=REPO, repo_type='model', parent_commit=info.sha, num_threads=2,
            commit_message='Archive interrupted TTG masked run: action best 8000 and VLM best 700',
            operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=path)
                        for name, path in sources.items()],
        )
        revision = commit.oid
    report('verifying_remote', revision=revision)
    verify_remote(api, revision, expected)
    write_json(ARCHIVE / 'upload_verified.json', dict(repo_id=REPO, revision=revision, files=expected,
               verified_at_utc=now(), verification='Exact paths/sizes; remote LFS SHA-256 or Git blob SHA-1'))
    report('verifying_local_before_cleanup', revision=revision)
    assert_stopped()
    # Verify BOTH complete local trees before deleting the first one.
    for relative in ROOTS:
        folder = WORK / relative
        assert not folder.is_symlink() and folder.resolve() == WORK / relative
        wanted = {name[len(relative) + 1:]: digest for name, digest in expected.items()
                  if name.startswith(relative + '/')}
        if inventory(folder) != wanted:
            raise RuntimeError(f'Local checkpoint changed before cleanup: {relative}')
    verify_remote(api, revision, expected)
    before = os.statvfs(WORK)
    report('cleaning_verified_local_checkpoints', revision=revision)
    for relative in ROOTS:
        shutil.rmtree(WORK / relative)
    after = os.statvfs(WORK)
    receipt = dict(repo_id=REPO, url='https://huggingface.co/' + REPO, revision=revision,
        removed_checkpoint_roots=list(ROOTS), removed_bytes=checkpoint_bytes,
        removed_allocated_bytes=checkpoint_allocated, completed_at_utc=now(),
        available_before_bytes=before.f_bavail * before.f_frsize,
        available_after_bytes=after.f_bavail * after.f_frsize,
        retained='Source data, logs, stage metadata, archive manifest, verified receipt and source snapshot')
    write_json(ARCHIVE / 'cleanup_receipt.json', receipt)
    state = json.loads((WORK / 'status.json').read_text())
    state['checkpoint_archive'] = {k: receipt[k] for k in ['repo_id', 'url', 'revision', 'completed_at_utc']}
    state['local_checkpoint_copies_removed'] = True
    write_json(WORK / 'status.json', state)
    report('complete', revision=revision, freed_gib=checkpoint_allocated / 2**30,
           available_gib=after.f_bavail * after.f_frsize / 2**30)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        report('failed', error_type=type(error).__name__, error=str(error),
               verification_receipt_present=(ARCHIVE / 'upload_verified.json').exists())
        raise
    finally:
        cache.cleanup()
