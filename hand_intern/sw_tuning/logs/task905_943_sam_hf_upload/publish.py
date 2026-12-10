from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import zipfile

import numpy as np
from huggingface_hub import HfApi, CommitOperationAdd

repo = 'RobotisSW/Task905-943-SH5-SAM-Masks'
work = Path(__file__).resolve().parent
data = Path('data/task905_943')
receipt = json.loads((data / 'input_receipt.json').read_text())
assert receipt['mask_scope'] == 'target-and-hand' and not receipt['visual_approval']
rows, payload = [], {}
for source in receipt['datasets']:
    task = Path(source['input']).name
    root = data / task
    entries = sorted(source['masks'], key=lambda entry: entry['episode_index'])
    assert [e['episode_index'] for e in entries] == list(range(87))
    for entry in entries:
        idx = entry['episode_index']
        relative = Path(f'masks/chunk-000/observation.images.rgb.cam_left_head/episode_{idx:06d}_masks.npz')
        file = root / relative
        assert file.samefile(Path(entry['source_mask']))
        with zipfile.ZipFile(file) as archive, archive.open('arr_0.npy') as array:
            version = np.lib.format.read_magic(array)
            assert version == (1, 0)
            shape, _, dtype = np.lib.format.read_array_header_1_0(array)
        assert len(shape) == 3 and shape[0] == entry['frames']
        with file.open('rb') as input_file:
            sha = hashlib.file_digest(input_file, 'sha256').hexdigest()
        remote = f'{task}/{relative}'
        payload[remote] = file
        rows.append({'task_dataset': task, 'episode_index': idx, 'camera': 'observation.images.rgb.cam_left_head',
                     'frames': shape[0], 'height': shape[1], 'width': shape[2], 'dtype': str(dtype),
                     'labels_in_union': entry['labels'], 'source_sam_job_id': entry['job_id'],
                     'array_key': entry['array_key'], 'path': remote, 'bytes': file.stat().st_size, 'sha256': sha})
assert len(rows) == 174 and sum(r['frames'] for r in rows) == 77860
manifest = work / 'masks_manifest.jsonl'
manifest.write_text(''.join(json.dumps(r) + '\n' for r in rows))
readme = work / 'README.md'
readme.write_text("""---
tags:
- robotics
- segmentation
---
# SH5 Task 905 and Task 943 SAM masks

This repository contains the frame-aligned SAM mask snapshot used for the 905/943 vision KL training run. Task 905 uses the right hand and Task 943 uses the left hand. Each task has 87 episodes from the left head camera, for 77,860 frames total.

Each NPZ has a union array named `arr_0` with axes `[frame, height, width]`. The union covers the target sanitary pad package and the working gripper/arm. These were completed SAM generations used as training inputs. They did not receive full manual mask approval.

`masks_manifest.jsonl` maps each mask to its source dataset, episode index, camera, SAM generation job, shape, and SHA-256. Align by task, camera, episode index, and frame index. The videos and robot state/action are stored separately.
""")
payload['README.md'] = readme
payload['masks_manifest.jsonl'] = manifest

api = HfApi()
assert api.whoami()['name'] == 'RobotisSW'
api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
initial = api.repo_info(repo, repo_type='dataset')
assert initial.private, 'Destination must be private'
existing = set(api.list_repo_files(repo, repo_type='dataset', revision=initial.sha))
assert existing <= {'.gitattributes', *payload}, 'Unexpected files already exist'
print(f'Uploading {len(rows)} mask files...', flush=True)
commit = api.create_commit(repo, repo_type='dataset', parent_commit=initial.sha,
    operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=path) for name, path in payload.items()],
    commit_message='Upload Task 905 and Task 943 vision-training SAM masks')
remote = {item.path: item for item in api.list_repo_tree(repo, repo_type='dataset', revision=commit.oid, recursive=True)}
assert all(name in remote for name in payload)
for row in rows:
    file = remote[row['path']]
    assert file.size == row['bytes']
    if file.lfs:
        assert file.lfs.sha256 == row['sha256']
    else:
        blob = hashlib.sha1(b'blob ' + str(row['bytes']).encode() + b'\0')
        with payload[row['path']].open('rb') as source:
            blob.update(source.read())
        assert file.blob_id == blob.hexdigest()
record = {'repo': repo, 'revision': commit.oid, 'private': initial.private,
          'masks': len(rows), 'frames': sum(r['frames'] for r in rows),
          'bytes': sum(r['bytes'] for r in rows), 'remote_verified': True,
          'verified_at_kst': datetime.now(ZoneInfo('Asia/Seoul')).isoformat()}
(work / 'upload_receipt.json').write_text(json.dumps(record, indent=2) + '\n')
print(record, flush=True)
